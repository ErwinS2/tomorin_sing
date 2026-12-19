"""Use supplemental pitch tracks only for a diagnostic. No training imports or speaker index."""
import json
import numpy as np
import torch
from assets import ROOT,verified,digest
from cover import audio,voice,phrase_plan
from cover.performance import register_mix
from training.longrun import atomic

BASE=ROOT/"训练记录"/"架构05-声源与乐句"
DATA=ROOT/"训练素材"


def evaluate(key,hz):
    hz=np.asarray(hz,dtype=np.float32)
    modified,cues=phrase_plan.plan(hz)
    uv=hz<=0
    diff=1200*np.log2(modified[~uv].astype(float)/hz[~uv])
    peak=float(abs(diff).max(initial=0))
    registers=register_mix(torch.from_numpy(modified)[None])[0].numpy()
    if (not np.isfinite(cues).all() or not np.isfinite(modified).all() or
            not np.array_equal(modified<=0,uv) or np.any(cues[uv]) or
            np.any(registers[:,uv]) or not np.allclose(registers[:,~uv].sum(0),1) or peak>18.01):
        raise ValueError(f"基频或乐句控制超出范围 {key}")
    low=(hz>0)&(hz<261.63)
    return dict(id=key,frames=len(hz),unvoiced=int(uv.sum()),low_frames=int(low.sum()),
                low_weight=round(float(registers[0,low].mean()),4) if low.any() else None,
                changed=int(np.count_nonzero(abs(diff)>.1)),max_cents=round(peak,4),
                tail=int(np.count_nonzero(cues[:,2]>.1)))


def candidates():
    from vendor.rvc.rmvpe import RMVPE
    torch.set_num_threads(3)
    rows=[]
    model=RMVPE(str(verified("rmvpe.pt")), False, device="cpu")
    for folder,name in [("发声分类","分类结果.json"),("低音寻声","低音清单.json")]:
        for r in json.loads((DATA/folder/name).read_text(encoding="utf8")):
            key=r["id"]
            if r["status"]!="优先复核" or key[0] not in "LSW":continue
            if digest(ROOT/r["listen"])!=r["sha256"]:raise ValueError("候选片段变化 "+key)
            if key.startswith("L"):
                stereo=audio.decode(ROOT/r["listen"],0,None)
                hz=voice.analyze(stereo,"cpu",0,pitch_model=model)[1]
            else:
                with np.load(DATA/folder/"帧数据"/(r["sha256"]+".npz"),allow_pickle=False) as data:
                    hz=data["f0"]
            rows.append(evaluate(key,hz))
    if not rows:raise ValueError("没有可测试的候选音高")
    totals={k:sum(r[k] for r in rows) for k in ("frames","unvoiced","low_frames","changed","tail")}
    totals.update(clips=len(rows),low_clips=sum(r["id"][0]=="L" for r in rows),
                  max_cents=max(r["max_cents"] for r in rows))
    atomic(BASE/"候选音高检查.json",dict(training=False,totals=totals,results=rows))
    print(totals)


if __name__=="__main__":
    candidates()
