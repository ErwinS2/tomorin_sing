"""Use the separator only to weight bins of the original stereo backing.

Each bin has one shared pair of channel phases. We keep drum/noise transients,
shift bass and credible background vocals separately, and put the complete
sample-domain residual through the polyphonic engine.
"""
import numpy as np
from scipy import fft
from cover import beat_mask as beat

SR=44100
N,H,K=beat._FFT,beat._HOP,beat._OVERLAP
WIN=beat._WINDOW
F=fft.rfftfreq(N,1/SR).astype("f")
LOW=1.-beat._ramp(F,340.,810.)
VOX=beat._ramp(F,90.,180.)
HIGH=beat._ramp(F,700.,2350.)


def power(x):
    return float(np.mean(x*x,dtype=np.float64))


def _frames(data,first,count):
    end=first+(count-1)*H+N
    region=data[max(first,0):min(end,len(data))]
    left,right=max(0,-first),max(0,end-len(data))
    if left or right:
        region=np.pad(region,((left,right),(0,0)),mode="reflect" if len(region)>1 else "edge")
    block=np.lib.stride_tricks.sliding_window_view(region,N,axis=0)[::H]
    return fft.rfft(block*WIN,axis=-1,workers=1)


def _synth(z,count):
    pieces=fft.irfft(z,axis=-1,workers=1)*WIN
    blocks=np.zeros((count,2,H),"f")
    for j in range(K):
        blocks+=pieces[K-1-j:K-1-j+count,:,j*H:(j+1)*H]
    return (blocks*beat._NORM).transpose(0,2,1).reshape(-1,2)


def _power_spectrum(x,first,frames):
    z=_frames(x,first,frames)
    return (z.real**2+z.imag**2).sum(axis=1)


def partition(x,sources,*,body=.37,noise=.89,taps=.66):
    """Bounded memory WOLA with analysis halo. Ignore sources below evidence floors."""
    if sources.shape!=(4,len(x),2) or not np.isfinite(sources).all():
        raise ValueError("四路伴奏分析格式不符")
    energy=max(power(x),1e-14)
    levels=[power(v)/energy for v in sources]
    active=[levels[0]>.00045,levels[1]>.004,True,levels[3]>.0025]
    protected,bass,vox=(np.zeros_like(x) for _ in range(3))
    halo=beat._HALO
    hops=(len(x)+H-1)//H
    for begin in range(0,hops,beat._BLOCK):
        count=min(beat._BLOCK,hops-begin)
        first=(begin-(K-1)-halo)*H
        frames=count+K-1+2*halo
        z=_frames(x,first,frames)
        masks=[_power_spectrum(v,first,frames) if active[k] else np.float32(0.) for k,v in enumerate(sources)]
        d,b,o,v=masks
        denom=d+b+o+v+np.float32(1.e-15)
        # Keep coherent kick/snare energy, and especially the unpitched onset.
        # On other instruments protect only short, broadband or diffuse content.
        transient=beat._mask(z,first//H,len(x))
        drum=d/denom
        guard=drum*(body+(1-body)*np.minimum(1.,transient*1.55))
        guard+=transient*(1.-drum)*(taps*HIGH+(noise-taps)*beat._BRIGHT)
        guard=np.clip(guard,0.,1.)
        residual=1.-guard
        non_drum=b+o+v+np.float32(1.e-15)
        lo=residual*(b/non_drum)*LOW
        vocal=residual*(v/non_drum)*VOX
        if not active[1]:
            lo=None
        if not active[3]:
            vocal=None
        here=slice(begin*H,min((begin+count)*H,len(x)))
        scope=slice(halo,halo+count+K-1)
        for target,mask in ((protected,guard),(bass,lo),(vox,vocal)):
            if mask is not None:
                y=_synth(z[scope]*mask[scope,None,:],count)
                target[here]=y[:here.stop-here.start]
    # Discard spurious estimates that have no support in the actual mixture.
    if power(bass)<.003*energy:
        bass.fill(0.)
    if power(vox)<.0015*energy:
        vox.fill(0.)
    music=x-protected-bass-vox
    return protected,bass,vox,music
