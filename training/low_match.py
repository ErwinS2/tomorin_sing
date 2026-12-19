"""Cross-check exact sources, full waveform alignment and overlapping subsegments."""
from pathlib import Path
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import correlate
from training.low_scan import BASE, ROOT, read,save
from assets import digest


def mono(path):
    x,sr=sf.read(path,always_2d=True,dtype="float32")
    y=soxr.resample(x.mean(axis=1),sr,8000)
    return y/max(np.linalg.norm(y),1.e-12)


def overlap(s,t,n=7200):
    """Correlate subwindows, normalizing energy at each lag, ignoring silent windows."""
    if min(len(s),len(t))<n:raise ValueError("片段过短")
    a=np.cumsum(np.r_[0.,t.astype(float)**2])
    energy=np.maximum(0,a[n:]-a[:-n])
    norm=np.sqrt(np.maximum(energy,1.e-12))
    peak=0.
    for i in range(0,len(s)-n+1,n//2):
        clip=s[i:i+n]
        e=np.linalg.norm(clip)
        if e<.05:continue
        r=np.abs(correlate(t,clip,mode="valid",method="fft"))/norm/e
        val=r[energy>.0025].max(initial=0)
        peak=max(float(val),peak)
    return peak


def compare(s,bank):
    full=(0.,None)
    for key,t in bank.items():
        c=float(abs(correlate(s,t,method="fft")).max(initial=0))
        if c>full[0]:full=(c,key)
    return full


def match(rows,old):
    assert len(old)==429 and len(set(r["sha256"] for r in old))==len(old)
    id_map={r["id"]:r for r in old}
    bank={r["id"]:mono(ROOT/r["listen"]) for r in old}
    # Precompute the old pool at 4 kHz for efficient 900 ms subwindow search.
    short={key:y[::2] for key,y in bank.items()}
    result={}
    for r in rows:
        ident=r["id"]
        p=ROOT/r["listen"]
        assert digest(p)==r["sha256"]
        if ident in bank:raise ValueError("重复编号")
        for other in id_map.values():
            if r["sha256"]==other["sha256"]:raise ValueError("重复音频")
            if (r["song_source"]==other["song_source"] or r["source_sha256"]==other.get("source_sha256")):
                if max(r["start"],other["start"])<min(r["end"],other["end"]):raise ValueError("切点交叠")
        y=mono(p)
        (whole,closest)=compare(y,bank)
        x=y[::2]
        # A single convolution per old clip also suffices for one focused window.
        s=r["low"]
        center=(s["start"]+s["end"])/2 if s else r["duration"]/2
        i=max(0,min(len(x)-3600,round(4000*center)-1800))
        best=max((overlap(x[i:i+3600],z,3600),k) for k,z in short.items())
        # Use all windows against close neighbours, including the rest of the song.
        for k,o in id_map.items():
            if k==closest or k.startswith("L") or any(
                name in r["title"] and name in o["title"] for name in ("春日影","処救生","少女レイ","静降想","端程山")):
                best=max(best,(overlap(x,short[k],3600),k))
        result[ident]={"sha256":r["sha256"],"nearest":closest,"peak":round(whole,4),
                       "part_nearest":best[1],"part_peak":round(best[0],4)}
        bank[ident]=y
        short[ident]=x
        id_map[ident]=r
        print(ident,closest,round(whole,3),best[1],round(best[0],3),flush=True)
    return result
