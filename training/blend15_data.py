"""Pair real recordings with the frozen 40 kHz W decoder, on the same timeline."""
import os,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import soundfile as sf
from scipy import signal
from cover import audio,air14_dual as dual,infer11
from training import air14_train as w,register10,train11,thermal,selected11
from training.blend15_base import BASE,CACHE,W,SEAL,freeze,read,write,digest,require,ROOT

MORE=set("S116 S210 S213 S309 S310 S312 W017 W020 W021 W022 W023 W024 W027 W028 S113 S209 S302 W030 W031".split())
LIVE=set("P08 P10 P12 P14 P15 Z03 Z04 Z05 Z06".split())
KINDS=("带音高气声","假声倾向","气实转换")
PAIRS=CACHE/"pairs"


def extra():
    for r in read(w.POOL/"原有候选/有效片段.json"):
        if r["id"] not in MORE:continue
        p=ROOT/r["path"]
        require(digest(p)==r["sha256"],"候选波形变化")
        f=ROOT/"训练素材/发声分类/帧数据"/(r["sha256"]+".npz")
        labels=[dict(label=t["label"],start=a,end=b) for t in r["片内时间"] for a,b in t["有效区间"]]
        yield r["id"],r["title"],r["source"].split("/")[-2],p,f,labels
    mapping={"气转实":KINDS[2],"实转气":KINDS[2],"轻":"轻声"}
    for r in read(w.POOL/"有效区间.json")["片段"]:
        if r["编号"] not in LIVE:continue
        p=next((w.POOL/r["批次"]).glob(r["编号"]+"-*.wav"))
        f=p.parent/"帧数据"/(digest(p)+".npz")
        labels=[dict(label=mapping[t["标记"]],start=a,end=b)
             for t in r["标签"] if t["标记"] in mapping for a,b in t["有效区间"]]
        yield r["编号"],r["曲名"],r["链接"].split("/")[-2],p,f,labels


def clips():
    yield from w.corpus()
    for key,title,bv,path,f,labels in extra():
        y,sr=sf.read(path,dtype="float32",always_2d=True)
        with np.load(f) as z: hz=z["f0"].astype("f")
        wav=audio.fit(audio.resample(y.mean(1),sr,40000),400*len(hz))
        yield key,title,bv,path,wav,hz,labels,"train"


def catalog():
    plan={r["id"]:r for r in read(w.PLAN) if r["kind"]=="real"}
    sources=read(W/"素材.json")
    prev={r["id"]:r for r in sources}
    PAIRS.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key,title,bv,path,y,hz,labels,split in clips():
        sha=digest(path)
        if key in prev:require(sha==prev[key]["sha"] and split==prev[key]["split"],"W 素材变化")
        h=np.nan_to_num(hz).astype("f")
        if key in plan:
            spans=plan[key]["light_spans"]
        else:
            spans=register10.analyze(y,40000)["falsetto_spans"]
        tags=np.zeros((4,len(h)),dtype="f")
        for t in labels:
            name=t["label"]
            z=KINDS.index(name) if name in KINDS else 3 if name in ("轻声","轻声转强","实声转轻") else -1
            if z>=0:tags[z,round(t["start"]*100):round(t["end"]*100)]=1.
        for t in spans:tags[1,round(t["start_s"]*100):round(t["end_s"]*100)]=1.
        row=dict(id=key,title=title,source=bv,path=path.relative_to(ROOT).as_posix(),sha=sha,
              seconds=len(h)/100,split=split,added=key not in prev,
              seconds_by_label={l:float(tags[j].sum()/100) for j,l in enumerate((*KINDS,"轻重变化"))},
              c5_light=float(tags[1,h>=523.25].sum()/100))
        rows.append(row)
        np.savez(PAIRS/(key+"-real.npz"),wave=y,hz=h,labels=tags)
    require(len(rows)==211 and len({r["sha"] for r in rows})==211,"重复波形或片段数错误")
    sets=[{r["source"] for r in rows if r["split"]==s} for s in ("train","dev","test")]
    require(len(set.union(*sets))==sum(map(len,sets)),"来源分组重合")
    write(BASE/"真人数据.json",rows)
    for split in ("train","dev","test"):
        part=[r for r in rows if r["split"]==split]
        print(split,len(part),sum(r["seconds"] for r in part),
              [sum(r["seconds_by_label"][l] for r in part) for l in KINDS],sum(r["c5_light"] for r in part),flush=True)


class Reached(Exception):pass


@torch.inference_mode()
def capture(loaded,air,data):
    y,hz=data["wave"],data["hz"]
    x=audio.resample(y,40000,16000)
    x=signal.sosfiltfilt(signal.butter(5,48,"high",fs=16000,output="sos"),x).astype("f")
    x*=.88/max(float(np.max(abs(x))),1.e-6)
    guide=audio.resample(y,40000,44100)
    stereo=np.repeat(guide[:,None],2,axis=1)
    refined,_=infer11.refine_pitch(x,hz)
    field=dual.Air(air,stereo,refined,"cuda")
    plan=dict(rvc_semitones=0,voice_semitones=0,phrasing=False,synthesis_seed=2026,noise_scale=.66666)
    model=loaded[1]
    phones=model.phones.forward
    result={}
    def save(*args):
        raw,curve=phones(*args)
        result["raw"]=raw
        return raw,curve
    def intercept(wave,pitch,amount):
        raw=result.pop("raw")
        state,white=field.span(0,pitch.size(1))
        mix=dual.fuse(raw,pitch,state,white)
        result["base"]=mix[0,0,60000:60000+len(y)].cpu().numpy()
        result["pitch"]=pitch[0,150:150+len(hz)].cpu().numpy()
        raise Reached()
    from cover import stage11 as g
    try:
        with patch.object(model.phones,"forward",save),patch.object(g.silk_ab,"soften_gaps",intercept):
            train11.synthesize(x,hz,[0,len(hz)],plan,"cuda",.52,stereo,lambda *_:None,loaded=loaded)
    except Reached:pass
    require(result["base"].shape==y.shape and result["pitch"].shape==hz.shape,"时间轴变化")
    return result


def pairs():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    loaded=train11.bundle(selected11.resolve()[0],"cuda")
    air=w.load("cuda")
    for j,row in enumerate(read(BASE/"真人数据.json")):
        key=row["id"]
        path=PAIRS/(key+".npz")
        src=PAIRS/(key+"-real.npz")
        if path.exists():
            with np.load(path) as prev:
                if str(prev["input"])==digest(src) and str(prev["version"])==digest(Path(__file__)):continue
        with np.load(src) as d:result=capture(loaded,air,d)
        np.savez(path,**result,input=digest(src),version=digest(Path(__file__)))
        if j%16==0:
            print(j,key,flush=True)
            thermal.pause_if_hot(block=True)
    print("pairs complete",flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    freeze()
    if "catalog" in sys.argv:catalog()
    if "pairs" in sys.argv:pairs()
