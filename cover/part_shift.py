"""Phase-linked time scaling and band-limited resampling. No model inference."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy import signal
import soxr

from cover import part_mask as pm

SR=44100


def warp(x,steps,block,hop):
    """One stretch and one resampling operation, with explicit latency guard."""
    if not steps or not np.any(x):
        return x.copy()
    import python_stretch as ps
    mono=np.array_equal(x[:,0],x[:,1])
    pre=max(12288,block+2*hop)
    data=np.ascontiguousarray(np.pad(x[:,:1] if mono else x,((pre,pre),(0,0)),
                                   mode="reflect" if len(x)>1 else "edge").T,dtype="f")
    ratio=2.**(steps/12.)
    s=ps.Signalsmith.Stretch(5)
    s.preset(data.shape[0],SR)
    s.configure(data.shape[0],block,hop)
    s.setTimeFactor(1./ratio)
    y=s.process(data)
    if y.shape[0]!=data.shape[0] or abs(y.shape[1]-data.shape[1]*ratio)>8:
        raise RuntimeError("乐器时间伸缩长度异常")
    del data
    out=soxr.resample(y.T,SR*ratio,SR,quality="VHQ")[pre:pre+len(x)].copy()
    if len(out)!=len(x) or not np.isfinite(out).all() or not np.any(out):
        raise RuntimeError("乐器移调输出异常")
    return out.repeat(2,1) if mono else out


def keep_envelope(vocal,music,shifted,steps):
    """Reapply broad formants only where the shifted harmonies dominate.

    Music and backing vocals use one phase clock, including ambiguous bins.
    Only the spectral envelope ratio comes from the background-vocal estimate.
    """
    if not steps or not np.any(vocal):
        return shifted
    out=np.empty_like(shifted)
    limit=min(4.5,abs(steps)*1.15)
    bins=np.arange(len(pm.F))/(2**(steps/12.))
    indexes=np.minimum(bins.astype(int),len(pm.F)-2)
    frac=np.clip(bins-indexes,0.,1.).astype("f")
    def warp_bins(a):
        return (1.-frac)*a[:,indexes]+frac*a[:,indexes+1]
    # Ignore narrow harmonics; share the envelope correction across channels.
    def smooth_power(z):
        p=(z.real**2+z.imag**2).sum(axis=1)
        p=gaussian_filter1d(p,13,axis=1,truncate=2.8)
        return gaussian_filter1d(p,1.6,axis=0,truncate=3.)
    halo=6
    hops=(len(shifted)+pm.H-1)//pm.H
    mask=pm.beat._ramp(pm.F,180.,540.)*(1.-pm.beat._ramp(pm.F,8000.,12600.))
    for begin in range(0,hops,pm.beat._BLOCK):
        n=min(pm.beat._BLOCK,hops-begin)
        first=(begin-pm.K+1-halo)*pm.H
        count=n+pm.K-1+2*halo
        z=pm._frames(shifted,first,count)
        other=smooth_power(pm._frames(music,first,count))
        target=smooth_power(pm._frames(vocal,first,count))
        actual=warp_bins(target)
        confidence=actual/(actual+warp_bins(other)+1.e-12)
        floor=.00015*np.maximum(actual.max(1),target.max(1))[:,None]+1.e-12
        gain=np.clip(6.5*np.log10((target+floor)/(actual+floor)),-limit,limit)
        z*=(10**(mask*gain*confidence/20))[:,None,:]
        y=pm._synth(z[halo:-halo],n)
        sl=slice(begin*pm.H,min((begin+n)*pm.H,len(shifted)))
        out[sl]=y[:sl.stop-sl.start]
    return out


def _shape(x):
    hop=88
    p=np.mean(x*x,axis=1)
    p=np.pad(p,(0,-len(p)%hop)).reshape(-1,hop).mean(1)
    floor=max(1.e-13,float(np.mean(p))*1.e-5)
    # Compare energy over about 4 ms to the surrounding ~70 ms, in dB.
    short=gaussian_filter1d(p,1.,mode="nearest")
    bed=gaussian_filter1d(p,16.,mode="nearest")
    return 10.*np.log10((short+floor)/(bed+floor))


def attacks(x,y,strength=.60):
    """Restore the short-term contrast of attacks without adding unpitched notes."""
    if not strength or not np.any(x):
        return y
    sos=signal.butter(2,1700.,btype="highpass",fs=SR,output="sos").astype("f")
    a,b=(_shape(signal.sosfilt(sos,z,axis=0)) for z in (x,y))
    # The same gain on both channels. Truncate correction at exposed note edges.
    activation=np.clip((gaussian_filter1d(np.maximum(a-1.,0.),3.)-.12)*1.1,0,1)
    diff=(.70*(a-b)+.30*(_shape(x)-_shape(y)))
    db=gaussian_filter1d(np.clip(diff*strength,-2.,2.)*activation,.85)
    gain=10.**(db/20)
    out=np.empty_like(y)
    clock=(np.arange(len(gain))+.5)*88
    for i in range(0,len(y),SR*12):
        stop=min(len(y),i+SR*12)
        out[i:stop]=y[i:stop]*np.interp(np.arange(i,stop),clock,gain).astype("f")[:,None]
    return out
