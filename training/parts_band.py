"""Build J directly from the verified source mixture and the single set of analyses."""
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from assets import ROOT,digest,stage06_preset
from cover import parts
from training import parts_prepare as prep, mix_evaluate, parts_metrics
from training.body_inputs import read,record,pcm
from training.body_render import CORE
from training.verify_ballads import require

CACHE=prep.CACHE


def recipe():
    return {key:digest(ROOT/key) for key in (
        "cover/parts.py","cover/part_sources.py","cover/part_mask.py","cover/part_shift.py",
        "training/parts_prepare.py","training/parts_band.py","training/parts_metrics.py")}


def checked(i,cfg):
    estimates,proof=prep.cached(i,cfg)
    log=read(CACHE/f"J{i}.json")
    require(log["input"]==proof and log["recipe"]==recipe(),"升调处理来源不符")
    result=np.load(CACHE/f"J{i}.npy",mmap_mode="r",allow_pickle=False)
    require(log["pcm"]==pcm(result),"J 版伴奏校验失败")
    return result,log


def build(i,voice):
    row,sig,_,old,_,cfg=prep.inputs(i,voice)
    dest=CACHE/f"J{i}.json"
    if dest.exists():
        checked(i,cfg)
        return
    estimates,proof=prep.cached(i,cfg)
    info={}
    x=sig["song"]-sig["lead"]
    x.setflags(write=False)
    y=parts.transpose(x,row["pitch"],sources=estimates,report=info)
    require(not info["fallbacks"] and info["analysis_cache"] and info["analysis_passes"]==0,
            "重复推理或底轨回退")
    scores=mix_evaluate.analyze(x[CORE],old[CORE],y[CORE],row["pitch"])
    low=parts_metrics.analyze(x[CORE],old[CORE],y[CORE],row["pitch"],bass=estimates[1,CORE])
    require(pcm(x)==cfg["original"] and pcm(old)==cfg["h_band"],"输入变化")
    with TemporaryDirectory(dir=CACHE) as tmp:
        f=Path(tmp)/f"J{i}.npy"
        np.save(f,y,allow_pickle=False)
        f.replace(CACHE/f.name)
    record(dest,input=proof,pcm=pcm(y),recipe=recipe(),backing=info,scores=scores,bass=low)
    z=scores["new"]
    print(i,row["title"],info["reconstruction_peak"],z["transients"]["matched"],
          z["pitch"]["median_abs_cents"],low["new"]["median_abs_cents"],flush=True)


if __name__=="__main__":
    voice=stage06_preset()["weights"]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda i:build(i,voice),prep.SONGS))
