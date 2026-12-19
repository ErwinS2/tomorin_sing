"""Evaluate stable low passages independently from listening and clip-level quality."""
import numpy as np
from scipy.ndimage import binary_closing
from training.low_scan import runs


def interval(data, minimum=50, *, limit=261.63):
    """Return longest 10 ms frame window under limit with a narrow central pitch spread."""
    pitch,alt,conf,corr,db=[data[k] for k in ("f0","alt","conf","corr","db")]
    valid=(pitch>=85)&(pitch<limit)&(alt<limit)&(db>-23)&(conf>=.7)&(corr>=.82)&(abs(alt-pitch)<.04*pitch)
    # Do not join a long unvoiced gap or count a hole as voiced time.
    closed=binary_closing(np.pad(valid,3),structure=np.ones(3))[3:-3]
    best=None
    for a,b in runs(closed):
        n=int(b-a)
        if n<minimum:continue
        for size in range(n,minimum-1,-1):
            if best and best["frames"]>size:break
            windows=np.lib.stride_tricks.sliding_window_view(valid[a:b],size)
            possible=np.where((windows.mean(axis=1)>=.85)&windows[:,0]&windows[:,-1])[0]
            if not len(possible): continue
            x=np.lib.stride_tricks.sliding_window_view(np.where(valid[a:b],pitch[a:b],np.nan),size)[possible]
            lo,hi=np.nanpercentile(x,[10,90],axis=1)
            cents=1200*np.log2(hi/lo)
            for k in np.flatnonzero(cents<=120):
                i=int(a+possible[k]);j=i+size
                m=valid[i:j]
                level=float(np.median(db[i:j][m]))
                if best and (best["frames"],best["level_db"])>=(size,level):continue
                best=dict(start=i/100,end=j/100,frames=size,voiced_s=round(int(m.sum())/100,2),
                          hz=round(float(np.median(pitch[i:j][m])),2),span_cents=round(float(cents[k]),2),
                          periodicity=round(float(np.median(corr[i:j][m])),4),level_db=round(level,2))
            if best and best["frames"]==size: break
    return best


def characterize(x,sr,spot):
    """Simple checks on the sustained part only. These are not a score for resonance."""
    y=x[round(sr*spot["start"]):round(sr*spot["end"])]
    n=round(sr*.06)
    frames=np.lib.stride_tricks.sliding_window_view(y,n)[::round(sr*.01)]
    spectrum=abs(np.fft.rfft(frames*np.hanning(n),axis=1))**2
    bins=np.fft.rfftfreq(n,1/sr)
    level=np.sqrt((frames**2).mean(axis=1))
    p10,p90=np.percentile(level,[10,90])
    ratio=20*np.log10((p90+1e-10)/(p10+1e-10))
    low=spectrum[:,(bins>=120)&(bins<=1100)].sum()
    all_power=spectrum[:,(bins>=100)&(bins<=8000)].sum()
    return dict(dynamic_db=round(float(ratio),2),low_band_pct=round(float(100*low/max(1.e-10,all_power)),1))
