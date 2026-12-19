"""Render and measure local candidates. Keep both versions for separation comparisons."""
import argparse
from pathlib import Path

import torch
import soxr
import numpy as np
import soundfile as sf
from assets import ROOT,digest
from cover import voice
from training.solo_audit import measure,models,periodicity
from training.low_scan import BASE,STEMS,SOURCES,OUT,read,save
from training.low_measure import interval,characterize

SCORES=BASE/"检测"


def check_audio(p,sid):
    y,sr=sf.read(p,dtype="float32",always_2d=True)
    assert sr==44100 and len(y)%441==0 and y.shape[1]==2
    n=len(y)//441
    fn,_=measure(y,sid)
    qc=fn(0,n)
    model,_,tools=models()
    x,f0,*_=voice.analyze(y,"cpu",0,pitch_model=model)
    x=x[:n*160]
    f0=f0[:n]
    alt,conf=tools["pitch_fast"](x)
    level=np.sqrt((x.reshape(-1,160)**2).mean(1))
    db=20*np.log10(np.maximum(level,1e-9)/np.maximum(np.percentile(level,97),1e-8))
    data=dict(f0=f0,alt=alt,conf=conf,db=db,corr=np.clip(periodicity(x,f0),-1,1))
    spot=interval(data)
    if spot is None:
        spot=interval(data,minimum=18)
    if spot:
        spot.update(characterize(y.mean(1),sr,spot))
    return dict(measurements=qc,low=spot)


def render():
    index=0
    for base,pairs in read(BASE/"切点.json").items():
        sid=base.split("_")[0]
        source=SOURCES/(sid+".m4a")
        info=read(source.with_suffix(".json"))
        if digest(source)!=info["sha256"]:raise ValueError(source)
        for a,b in pairs:
            index+=1
            key=f"L{index:03d}"
            for suffix in ("","_dry"):
                path=STEMS/(base+suffix+".wav")
                if not path.exists():continue
                meta=read(path.with_suffix(".json"))
                if (digest(path)!=meta["sha256"] or meta["source"]!=info["sha256"]
                    or meta["url"]!=info["url"] or not meta["start"]<=a<b<=meta["end"]):
                    raise ValueError((path,a,b))
                target=OUT/(key+suffix+".wav")
                report=SCORES/(key+suffix+".json")
                if report.exists():
                    prev=read(report)
                    if (prev["sha256"]!=digest(target) or prev["stem_sha256"]!=meta["sha256"]
                        or prev["start"]!=a or prev["end"]!=b):raise ValueError(target)
                    continue
                y,sr=sf.read(path,start=round((a-meta["start"])*100)*441,
                             frames=round((b-a)*100)*441,dtype="float32")
                peak=float(np.max(abs(y)))
                assert sr==44100 and len(y)==round((b-a)*100)*441 and 1.e-4<peak<4
                # Some floating point stems exceed 0 dBFS. Preserve shape on PCM export.
                gain=.98/peak if peak>=1 else 1.
                y*=gain
                taper=np.linspace(0,1,220)[:,None]
                y[:220]*=taper
                y[-220:]*=taper[::-1]
                target.parent.mkdir(exist_ok=True)
                sf.write(target,y,44100,subtype="PCM_24")
                entry=dict(id=key,source_sha256=meta["source"],song_source=meta["url"],start=a,end=b,pcm_gain=gain,
                          stem=path.name,stem_sha256=meta["sha256"],sha256=digest(target),
                          kind=meta["kind"],duration=round(b-a,2),listen=target.relative_to(ROOT).as_posix())
                try:
                    entry.update(check_audio(target,sid.split("-")[0]))
                except ValueError as e:
                    if "人声不足" not in str(e):raise
                    entry.update(low=None,measurements=dict(reject=["有音高人声不足"]))
                save(report,entry)
                s=entry["low"] or {}
                print(target.stem,s.get("frames",0),s.get("hz",0),entry["measurements"]["reject"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    render()
