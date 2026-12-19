"""Coarse pitch search on new public mixes. Results are only cues for audition."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, binary_closing
import torch
from assets import ROOT, digest
from cover import voice, audio
from training.vocal_features import read, save, pitch_model

BASE=ROOT/"训练素材"/"低音寻声"
SOURCES=BASE/"来源"
STEMS=BASE/"分轨"
CUES=BASE/"找音"
OUT=BASE/"切片"


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def shortlist(p):
    # The RMVPE pitch of a mix can follow a bass or backing part. Verify after separation.
    smoothed=median_filter(p,7)
    hits=[]
    for j in range(39,62):
        hz=440*2**((j-69)/12)
        if not 134<hz<280:continue
        gap=np.abs(1200*np.log2(np.maximum(smoothed,1)/hz))
        ok=(gap<90)&(smoothed<=277)
        for a,b in runs(binary_closing(ok,structure=np.ones(6))):
            if b-a<36 or ok[a:b].mean()<.78:continue
            actual=np.median(p[a:b])
            score=(b-a)*ok[a:b].mean()/(1+np.median(gap[a:b])/100)
            hits.append((score,int(a),int(b),round(float(actual))))
    final=[]
    for score,a,b,hz in sorted(hits,reverse=True):
        if not any(q["start"]*100<b and q["end"]*100>a for q in final):
            final.append(dict(start=a/100,end=b/100,hz=hz))
    return sorted(final,key=lambda x:x["start"])


def trace(path):
    name=path.stem
    m=read(path.with_suffix(".json"))
    if digest(path)!=m["sha256"]:raise ValueError(path)
    d=float(m["stream"]["duration"])
    target=CUES/(name+".json")
    if not target.exists():
        p=[]
        for a in range(0,int(d),100):
            n=min(d-a,100)
            if n<1:continue
            try:
                y=audio.decode(path,a,n)
                part=voice.analyze(y,"cpu",0,pitch_model=pitch_model())[1]
            except ValueError as err:
                if "人声不足" not in str(err) and "全段静音" not in str(err): raise
                part=np.array([])
            size=round(n*100)
            p.extend(np.pad(part,(0,max(0,size-len(part))))[:size])
        p=np.array(p)
        save(target,dict(source=m["sha256"],hits=shortlist(p)))
        np.save(CUES/(name+".npy"),p)
    r=read(target)
    if r["source"]!=m["sha256"]:raise ValueError(name)
    print(name," ".join("%.2f/%.2f/%d"%(el["start"],el["end"]-el["start"],el["hz"]) for el in r["hits"] if el["end"]-el["start"]>=.44 and el["hz"]<262),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    for path in sorted(SOURCES.glob("*.m4a")):trace(path)
