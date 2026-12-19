"""Cache one set of estimates for all J candidates. Use only the original H input."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT,digest,stage06_preset
from cover import backing,part_sources
from training import fusion_render as h
from training.body_inputs import read,record,pcm
from training.verify_ballads import require

CACHE=ROOT/".cache"/"parts03"
SONGS=range(8)


def inputs(i,voice):
    row,source,sig,dry,old,hz,identity=h.checked_inputs(i,voice)
    report=read(h.BASE/"work"/str(i)/"metrics.json")
    require(report["identity"]==identity and report["code"]==h.signatures(),"H 版来源变化")
    x=sig["song"]-sig["lead"]
    config=dict(original=pcm(x),model=backing.SHA,source=digest(ROOT/"cover/part_sources.py"),
                h_band=pcm(old),h_report=digest(h.BASE/"work"/str(i)/"metrics.json"))
    return row,sig,dry,old,hz,config


def cached(i,config):
    proof=read(CACHE/f"{i}.json")
    fp=CACHE/f"{i}.npy"
    require(proof["config"]==config and digest(fp)==proof["sha256"],"伴奏分析或输入变化")
    return np.load(fp,allow_pickle=False,mmap_mode="r"),proof


def prepare():
    os.environ["RVC_THERMAL_GUARD"]="1"
    import torch
    torch.set_num_threads(3)
    voice=stage06_preset()["weights"]
    net=backing.drum_model("cuda")
    CACHE.mkdir(parents=True,exist_ok=True)
    for i in SONGS:
        row,sig,_,_,_,cfg=inputs(i,voice)
        path=CACHE/f"{i}.json"
        if path.exists():
            cached(i,cfg)
            continue
        orig=sig["song"]-sig["lead"]
        calls=[]
        estimates=part_sources.estimates(orig,"cuda",model=net,progress=lambda j,k:calls.append(j))
        with TemporaryDirectory(dir=CACHE) as tmp:
            f=Path(tmp)/f"{i}.npy"
            np.save(f,estimates,allow_pickle=False)
            sha=digest(f)
            f.replace(CACHE/f.name)
        levels=10*np.log10((np.mean(estimates**2,axis=(1,2),dtype=np.float64)+1.e-15)/np.mean(orig**2))
        record(path,config=cfg,sha256=sha,windows=len(calls),relative_db=levels.tolist())
        print(i,row["title"],len(calls),np.round(levels,2),flush=True)


if __name__=="__main__":
    prepare()
