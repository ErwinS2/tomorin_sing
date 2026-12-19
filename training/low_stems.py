"""Keep public voice-only tracks separate from our own full mix separations."""
import argparse
import os
import numpy as np
import soundfile as sf
import torch
from assets import digest
from cover import audio,full_separation
from training.low_scan import SOURCES,STEMS,read,save
from training.sep_post import run_post

def isolate(rows):
    jobs=[]
    for sid,a,b,kind in rows:
        assert kind in {"mix","voice"}
        file=SOURCES/(sid+".m4a")
        meta=read(file.with_suffix(".json"))
        if digest(file)!=meta["sha256"]:raise ValueError(sid)
        stem=STEMS/f"{sid}_{a}_{b}"
        raw=stem.with_suffix(".wav")
        out=STEMS/(stem.name+"_dry.wav")
        if out.exists():
            old=read(out.with_suffix(".json"))
            if digest(out)!=old["sha256"] or old["source"]!=meta["sha256"] or old["kind"]!=kind:
                raise ValueError(out)
            continue
        # 6s original context on both sides for mix separation, then retain 2s for post.
        pad=6 if kind=="mix" else 2
        assert a>=pad and b+pad<=float(meta["stream"]["duration"]) and b>a
        info=dict(source=meta["sha256"],url=meta["url"],kind=kind,start=a,end=b,padding=pad)
        samples=(b-a+2*pad)*44100
        x=audio.decode(file,a-pad,b-a+2*pad+.03)[:samples]
        assert len(x)==samples
        jobs.append([info,x,raw,out])
    if not jobs:return
    def report(frac,step):
        tick=int(frac*8)
        if tick not in seen:
            seen.add(tick)
            print(round(frac*100),step,flush=True)
    seen=set()
    mixes=[row for row in jobs if row[0]["kind"]=="mix"]
    if mixes:
        signal=np.concatenate([j[1] for j in mixes])
        print(len(mixes),"个混音切段，含上下文",len(signal)/44100,flush=True)
        y=full_separation._seven(signal,"cuda",report)
        i=0
        for row in mixes:
            n=len(row[1])
            row[1]=y[i+4*44100:i+n-4*44100].copy()
            i+=n
        assert i==len(y)
    STEMS.mkdir(exist_ok=True,parents=True)
    def store(p,track,info):
        assert np.isfinite(track).all() and len(track)==(info["end"]-info["start"])*44100
        sf.write(p,track,44100,subtype="FLOAT")
        save(p.with_suffix(".json"),dict(info,sha256=digest(p)))
        print(p.name,flush=True)
    for info,x,raw,out in jobs:
        store(raw,x[88200:-88200],info)
    _,dry=run_post(np.concatenate([j[1] for j in jobs]))
    i=0
    for info,x,raw,out in jobs:
        n=len(x)
        store(out,dry[i+88200:i+n-88200],dict(info,raw_sha256=digest(raw)))
        i+=n
    assert i==len(dry)

if __name__=="__main__":
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument("batch")
    args=p.parse_args()
    isolate(read(SOURCES.parent/"分轨范围.json")[args.batch])
