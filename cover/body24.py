"""Track sustained voicing and reuse the generated fundamental at its own phase."""
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d as blur, maximum_filter1d, minimum_filter1d


def ramp(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def power_db(power):
    return 10*np.log10(np.maximum(power,1.e-14))


def bands(x,hz,sr,extract=False):
    """40 ms sqrt-power analysis at 10 ms intervals. No oscillator and no phase reset."""
    hop=sr//100
    n=hop*4
    if sr not in (40000,44100) or x.ndim!=1 or hz.ndim!=1 or abs(len(x)-len(hz)*hop)>hop*2:
        raise ValueError("人声和 F0 长度不符")
    win=np.hanning(n).astype("f")
    freq=np.arange(n//2+1,dtype="f")[None,:]*25.
    pad=np.pad(x,(hop+hop//2,hop*6))
    available=np.lib.stride_tricks.sliding_window_view(pad,n)[::hop][:len(hz)]
    parts=[]
    if extract:
        h1=np.zeros_like(pad)
        norm=np.zeros_like(pad)
    for start in range(0,len(hz),384):
        frames=available[start:start+384]
        f=hz[start:start+len(frames),None]
        z=fft.rfft(frames*win,axis=1)
        p=z.real**2+z.imag**2
        # This support ends strictly below H2, even at the lowest permitted F0.
        width=np.minimum(np.clip(f*.19,48.,82.),f*.32)
        window=ramp((width*1.42-np.abs(freq-f))/np.maximum(width*.62,1.))*(f>85.)
        total=p.sum(1).clip(1.e-12)
        first=(p*window).sum(1)
        rough=p[:,160:480].sum(1)
        parts.append(np.stack([total,first,rough]))
        if extract:
            y=fft.irfft(z*window,axis=1)*win
            for j,frame in enumerate(y):
                i=(start+j)*hop
                h1[i:i+n]+=frame
                norm[i:i+n]+=win**2
    data=np.concatenate(parts,axis=1)
    if not extract:return data
    sl=slice(hop+hop//2,hop+hop//2+len(x))
    return data,h1[sl]/np.maximum(norm[sl],.01)


def relative(p,valid):
    level=power_db(blur(p,3.))
    return (level-np.percentile(level[valid],90)).clip(-30.,6.).astype("f")


def features(p,hz):
    valid=(hz>85.)&(hz<1400.)
    total,first,rough=p
    full=relative(total,valid)
    low=relative(first,valid)
    body=power_db(first/total).clip(-35,0)
    hiss=power_db(rough/total).clip(-45,0)
    tone=np.log2(hz.clip(100,1400)/400.)
    x=np.stack([full/15,low/15,body/20,hiss/32,tone,valid,
                (full-blur(full,11))/12,(low-blur(low,11))/12])
    return x.astype("f")


def plan(x,guide,hz,steps):
    n=(len(x)+440)//441
    hz=np.pad(hz[:n],(0,max(0,n-len(hz)))).astype("f")
    target=hz*(2.**(steps/12))
    p,first=bands(x,target,44100,True)
    feat=features(p,target)
    predicted=feat[1]*15
    # Preserve section dynamics from the guide, without importing its spectral colour.
    ref=guide.mean(1) if guide.ndim==2 else guide
    frames=np.pad(ref,(0,n*441-len(ref))).reshape(n,441)
    raw=relative((frames**2).mean(1),hz>85.)
    source=blur(raw,7.)
    # Enforce gradual transitions at voiced boundaries. Avoid adding periodicity
    # to consonants, thin/noisy breaks and octave errors.
    stable=np.log2(target.clip(100.,1800.))
    jump=maximum_filter1d(stable,5)-minimum_filter1d(stable,5)
    voice=(target>105.)&(target<1350.)
    valid=minimum_filter1d(voice.astype("f"),5)
    reliable=ramp((feat[2]*20+25)/13)*ramp((-feat[3]*32-5)/13)
    gate=ramp((feat[0]*15+25.)/12.)*valid*(1.-.9*ramp((jump-.046)/.19))*reliable
    gate=blur(gate,1.6)*minimum_filter1d(voice.astype("f"),3)
    return first,target,gate,source,predicted


def apply_env(x,first,gate,drive,amount,base):
    # A single positive contour plus in-phase H1 support. No redistribution,
    # EQ shelf, wideband envelope normalization or added high harmonics.
    slow=blur(drive,5.)
    pressure=gate*slow*amount
    root=gate*base
    n=len(gate)
    grid=(np.arange(n)+.5)*441
    out=x.copy()
    for i in range(0,len(x),44100*12):
        j=min(len(x),i+44100*12)
        t=np.arange(i,j)
        voiced=np.interp(t,grid,10.**(pressure/20)).astype("f")
        gain=np.interp(t,grid,10.**(root/20)-1.).astype("f")
        out[i:j]=(x[i:j]+first[i:j]*gain)*voiced
    if not np.isfinite(out).all():raise ValueError("无效的基频补偿")
    return out
