"""Read-only acoustic feature extraction for the listening collection, independent of training."""
import json
from functools import lru_cache
import runpy
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from assets import ROOT, digest, verified
from cover import voice
from training.prepare import periodicity
from training.silk_metrics import _periodic

M = ROOT / "训练素材"
HOME = M/"发声分类"
RAW = HOME/"帧数据"
TRAIN = ROOT/"训练记录/新训163/特征/train"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(p)


@lru_cache(maxsize=1)
def pitch_model():
    from vendor.rvc.rmvpe import RMVPE
    return RMVPE(str(verified("rmvpe.pt")),False,device="cpu")


@lru_cache(maxsize=1)
def helpers():
    return runpy.run_path(str(M/"新声真人/核验.py"))


def read_audio(p):
    if p.suffix==".npz":
        with np.load(p,allow_pickle=False) as z:
            y = z["audio"].astype("f")
            return y,40000,z["f0"].astype("f")
    y,sr=sf.read(p,dtype="float32",always_2d=True)
    return y.mean(1),sr,None


def extract(p):
    sha=digest(p)
    dest=RAW/(sha+".npz")
    if dest.exists():
        return dest
    y,sr,f0=read_audio(p)
    if not np.isfinite(y).all() or len(y)<sr*.3 or np.max(np.abs(y))<1e-5:
        raise ValueError(p)
    n=round(len(y)*100/sr)
    def resample(rate):
        x=soxr.resample(y,sr,rate)
        count=n*(rate//100)
        return np.pad(x,(0,max(0,count-len(x))))[:count]
    signal = resample(44100)
    if f0 is None:
        stereo=np.column_stack((signal,signal))
        f0=voice.analyze(stereo,"cpu",0,pitch_model=pitch_model())[1][:n]
    assert len(f0)==n
    x=resample(16000)
    alt,conf=helpers()["pitch_fast"](x)
    corr=np.clip(periodicity(x,f0),-1,1)
    rms=np.sqrt(np.mean(x.reshape(-1,160)**2,axis=1))
    db=20*np.log10(np.maximum(rms,1e-9)/max(np.percentile(rms,97),1e-8))
    ok=(db>-27)&(f0>=85)&(f0<=1000)
    _,noise,share=_periodic(signal,f0,ok)
    RAW.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,f0=f0,alt=alt,conf=conf,corr=corr,db=db,
                        noise=noise.astype("f"),share=share.astype("f"),duration=len(y)/sr)
    return dest


def inventory():
    yield from sorted(TRAIN.glob("*.npz"))
    for folder in ("首轮精选","旧源新段","第二轮精选","第二轮待核","第三轮精选","第三轮待核"):
        yield from sorted((M/"持续寻声"/folder).glob("*.wav"))
    in_use={q["file"] for q in read(TRAIN.parent/"plan.json")}
    for f in ("高音真人","新声真人"):
        for path in sorted((M/f/"精选").glob("*.wav")):
            if path.relative_to(M).as_posix() not in in_use:
                yield path


if __name__=="__main__":
    torch.set_num_threads(2)
    paths=list(inventory())
    for i,p in enumerate(paths,1):
        extract(p)
        if i%50==0 or i==len(paths):
            print(i,"/",len(paths),flush=True)
