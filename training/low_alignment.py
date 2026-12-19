"""Estimate whether a putative different upload reuses an already indexed performance."""
from collections import Counter
import subprocess
import numpy as np
from scipy.signal import correlate
from assets import digest
from training.low_scan import SOURCES,BASE,ROOT,read,save


def signal(p):
    if digest(p)!=read(p.with_suffix(".json"))["sha256"]:raise ValueError(p)
    audio=subprocess.check_output(["ffmpeg","-v","error","-protocol_whitelist","file","-i",str(p),
                                  "-map","0:a:0","-ar","8000","-ac","1","-f","f32le","-"])
    return np.frombuffer(audio,dtype=np.float32).astype(float)


def inspect(a,b,seconds):
    """Peak normalized correlation for an old phrase anywhere in the new audio."""
    pos=round(seconds*8000)
    x=a[pos:pos+11600]
    if len(x)!=11600 or np.std(x)<1.e-4: return None
    corr=correlate(b,x,mode="valid",method="fft")
    acc=np.cumsum(np.r_[0.,b*b])
    sq=acc[len(x):]-acc[:-len(x)]
    valid=sq>len(x)*.00001
    coeff=np.zeros_like(sq)
    coeff[valid]=abs(corr[valid])/np.sqrt(sq[valid]*np.dot(x,x))
    i=int(coeff.argmax())
    return dict(old_time=seconds,new_time=round(i/8000,4),
                offset=round((i-pos)/8000,3),score=round(float(coeff[i]),4))


def audit(a,b,seconds):
    checks=[r for r in (inspect(a,b,t) for t in seconds) if r is not None]
    groups=Counter(round(r["offset"],2) for r in checks if r["score"]>=.22)
    key,count=groups.most_common(1)[0] if groups else (None,0)
    offset=None
    if count>=3:
        offsets=[r["offset"] for r in checks if r["score"]>=.22 and round(r["offset"],2)==key]
        offset=round(float(np.median(offsets)),3)
    return dict(offset=offset,n=count,checks=checks)


if __name__=="__main__":
    VOC=ROOT/"训练素材"/"候选"
    W=ROOT/"训练素材"/"发声分类"/"网上来源"
    pairs=[
        (VOC,"BV1sF4m1K7rQ","BV1Vi4y1z7vu"),
        (VOC,"BV1URUhBdEg4","BV1S84y1U7qe"),
        (VOC,"BV1ArmcBcEZR-P5","BV1qfS4BhENx"),
        (VOC,"BV1oXv9efE5T","BV1bBAozeErf"),
        (SOURCES,"BV11Q4y1x76g","BV15r421G7Px-P9"),
        (W,"BV1LmCsBzEis","BV1Yih1z5EFi"),
        (VOC,"BV1A1QbY4EtP","BV1Yih1z5EFi"),
        (VOC,"BV1A1QbY4EtP","BV11Q4y1x76g"),
        (VOC,"BV1A1QbY4EtP","BV15r421G7Px-P9")]
    rows=[]
    for parent,one,two in pairs:
        times=[13.4,17,29,51.6,93,110.3,183.7]
        if one.startswith("BV11Q4"):times=[31,36,53.4,59,112.7,131.5,137.2,242.6]
        if one.startswith("BV1Lm"):times=[17,35,54,84,113.7,136,192,243]
        if one.startswith("BV1A1Q"):times=[47.55,51.10,57.68,60.94,127.17,210.43,214.58,250.54]
        result=audit(signal(parent/(one+".m4a")),signal(SOURCES/(two+".m4a")),times)
        rows.append(dict(old=one,new=two,**result))
        print(one,two,result["n"],result["offset"],flush=True)
    save(BASE/"跨来源对齐.json",rows)
