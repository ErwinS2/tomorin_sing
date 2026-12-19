"""CPU-only fragment audit and export of a strictly single-singer training set."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import runpy
import shutil

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")

import numpy as np
import soxr
from assets import ROOT,digest
from train import require_features
from training.expand_high import _inside,_normalized,_Sources,read,write

DATA = ROOT / "训练素材"
LOG = ROOT / "训练记录"
SRC = LOG / "新声联合" / "特征"
OLD = LOG / "精训" / "特征"
AUDIT = LOG / "纯度核查"
OUT = LOG / "纯净微调"
TARGET = OUT / "特征"
MANIFEST = DATA / "纯净微调.json"
MODEL_HASH = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
# Existing, independently reviewed solo reference windows used for speaker checks only.
WINDOWS = {
    "BV1A1QbY4EtP":[(47.55,65.90),(97.38,108.54)],
    "BV1URUhBdEg4":[(96.79,106.75)],
    "BV1vM411o7QV":[(2.20,12.78)],
    "BV1uu4y1c7b7":[(27.62,36.16)],
}


def unit(x):
    return x / max(1e-8,np.linalg.norm(x))


def encoder():
    import torch
    from torchaudio.compliance.kaldi import fbank
    import onnxruntime as ort
    torch.set_num_threads(2)
    model=AUDIT/"voxceleb_resnet34_LM.onnx"
    if digest(model)!=MODEL_HASH:
        raise ValueError("声纹模型校验失败")
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    net=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
    with (AUDIT/"逐段复核.csv").open(encoding="utf-8-sig") as fp:
        rows=list(csv.DictReader(fp))
    refs=list(zip(np.load(AUDIT/"embedding.npy",allow_pickle=False),rows,strict=True))
    centers={}
    for bvid,bounds in WINDOWS.items():
        chosen=[v for v,r in refs if r["bvid"]==bvid and "进阶" in r["dataset"]
                and any(a<=float(r["start"]) and b>=float(r["end"]) for a,b in bounds)]
        centers[bvid]=unit(np.mean(chosen,axis=0))
    high=[(v,r["bvid"]) for v,r in refs if r["in_strict"]=="1" and float(r["c5_s"])>.35]
    if len(high)!=21:
        raise ValueError("真人高音参考变化")

    def score(y,bvid):
        f=fbank(torch.from_numpy(y*32768)[None,:],sample_frequency=16000,num_mel_bins=80,
                frame_length=25,frame_shift=10,dither=0.)
        v=unit(net.run(None,{"feats":(f-f.mean(0))[None].numpy()})[0][0])
        normal=unit(np.mean([x for k,x in centers.items() if k!=bvid],axis=0))
        upper=unit(np.mean([x for x,k in high if k!=bvid],axis=0))
        return round(float(v@normal),5),round(float(v@upper),5)
    return score


def compute():
    """Recalculate on the exact normalized 40 kHz waveforms that enter training."""
    from training.prepare import periodicity
    helpers=runpy.run_path(str(DATA/"新声真人"/"核验.py"))
    score=encoder()
    inventory=read(SRC.parent/"筛查记录.json")["feature_sha256"]
    records={}
    for src,row in zip(read(SRC/"plan.json"),read(SRC/"audit.json"),strict=True):
        for f in row["fragments"]:
            name=f["clip"]
            path=_inside(SRC/"train",name)
            if digest(path)!=inventory[name]:
                raise ValueError("NPZ 校验失败 "+name)
            if src["origin"]!="真人歌曲分轨":
                continue
            with np.load(path,allow_pickle=False) as z:
                y=soxr.resample(z["audio"],40000,16000)
                p=z["f0"]
            v1,v2=score(y,src["bvid"])
            level=np.sqrt((y.reshape(-1,160)**2).mean(1))
            active=(level>.068*np.percentile(level,97)) & (p>=85) & (p<=1000)
            corr=periodicity(y,p)
            hz,conf=helpers["pitch_fast"](y)
            both=active & (conf>=.8) & (np.abs(p-hz)<.035*p)
            records[name]=dict(sha256=inventory[name],speaker=v1,high=v2,
                harmonic=helpers["harmonic_peak"](y,p),
                weak=round(float((corr[active]<.7).mean()),5),
                simultaneous_c5=round(float((both & (p>=523.25) & (hz>=523.25)).sum()/100),2),
                simultaneous_e5=round(float((both & (p>=659.25) & (hz>=659.25)).sum()/100),2))
    return records

# Single shots do not justify rejecting every verse. Repeat sightings are excluded
# throughout that recording because unison layers need not show a second F0.
def checks(q,f,m,w,bad):
    start=round(f["start"]+q.get("offset_s",0),4)
    end=round(f["end"]+q.get("offset_s",0),4)
    old=w.get(f["clip"])
    meta=q.get("metadata",{})
    reasons=[]
    if old:
        if (old["sha256"]!=m["sha256"] or old["bvid"]!=q["bvid"] or
            [float(old["start"]),float(old["end"])]!=[start,end] or old["in_strict"]!="1" or
            old["kind"]!="通过" or old["review"]!="听评未发现明显异声部"):
            reasons.append("旧版真人听评白名单不符")
    elif meta.get("review")!="逐段复听，未辨出抢唱、其他角色独唱或清晰异声部":
        reasons.append("缺少增补听评")
    else:
        benign={"原曲含念白，此处仅取歌唱段","官方燈独唱，CPU Mel-Band 提取，仍可能有轻度残留",
                "THE FIRST TAKE 演唱，与录音室版唱法有差异","长元音或高音使声纹分数偏低，已复听，避免重复加权"}
        if set(meta["risk"])-benign:
            reasons.append("侧声或残留疑点")
    if any(t in q["title"] for t in ("名無声","迷路日々","詩超絆","世点彩")):
        reasons.append("已知成员和声风险")
    suspect=[r for r in bad if r["bvid"]==q["bvid"]]
    if len(suspect)>1:
        reasons.append("原音轨多处听出异声部或叠录")
    if any(r["sha256"]==m["sha256"] or r["start"]<end and r["end"]>start for r in suspect):
        reasons.append("命中高风险时间窗")
    if max(m["harmonic"],float((old or meta)["harmonic_peak"]))>=.016:
        reasons.append("二基频风险")
    if max(f["side_db"],meta.get("side_db",-100))>-12:
        reasons.append("侧声偏强")
    if m["speaker"]<.435 and not (m["high"]>=.435 and m["simultaneous_c5"]>.35):
        reasons.append("离开同源后的声纹相似度不足")
    if m["weak"]>.18 or f["periodicity"]<.9 or f["voiced_s"]<.57*(end-start):
        reasons.append("弱周期或有声不足")
    if f["jumps"] or f["above_1000_s"] or f["flags"]:
        reasons.append("音高异常或已有标记")
    return reasons

# Specific subjective exclusions are tied to a fixed SHA-verified snapshot.
LISTEN={
    "new_36_000000_000390.npz":"前半段空间感偏重",
    "high_08_000000_000190.npz":"音色闷，短句可辨性有限",
    "new_57_000000_000224.npz":"极高音偏薄，分离音色可疑",
    "high_28_000000_000240.npz":"长尾空间感偏重",
    "high_30_000000_000190.npz":"尾部残响",
    "new_39_000000_000390.npz":"长音残响",
    "high_29_000000_000362.npz":"空间感偏重",
    "high_27_000000_000310.npz":"停顿处明显混响",
    "19_001278_001535.npz":"气声段背景残留",
    "02_002063_002299.npz":"底噪偏重",
    "new_13_000000_000344.npz":"尾音空间感明显",
    "19_011747_012075.npz":"轻声背景残留",
}


def filter_all(ms):
    require_features(SRC)
    require_features(OLD)
    if (digest(SRC/"plan.json")!="8bcc3f417990a2cdb3c21dddbc479e23183a6f7b2d582cb9b153f25403010b52" or
            digest(SRC/"audit.json")!="9f5e7c87141a447516a0fe027ca064ab1fc566fb162518c9e9b681163403142b"):
        raise ValueError("基线版本变化，请复核听评记录")
    sources=_Sources()
    more=ROOT/"输入"/"慢情歌对照"
    for name in ("pending.json","曲目.json"):
        if (more/name).exists():
            for s in read(more/name):
                sources.test_titles.add(_normalized(s["title"]))
                sources.test_ids.update(re.findall(r"BV[A-Za-z0-9]{10}",s["url"]))
                sources.test_hashes.add(s.get("sha256"))
    sources.test_ids.update(p.stem for p in more.glob("BV*.json"))
    bad=read(AUDIT/"高风险.json")
    w=read(OLD.parent/"逐段白名单.json")
    inventory=read(SRC.parent/"筛查记录.json")["feature_sha256"]
    plan,rows,results=[],[],{}
    for q,row in zip(read(SRC/"plan.json"),read(SRC/"audit.json"),strict=True):
        if row["sha256"]!=q["sha256"] or row["split"]!="train" or row["name"]!=Path(q["file"]).name:
            raise ValueError("清单不一致")
        common=sources.check(q)
        if re.search("周杰[伦倫]|陶[喆哲]|林俊[杰傑]",json.dumps(q,ensure_ascii=False)):
            common.append("保留歌手")
        keep=[]
        for f,span in zip(row["fragments"],q["regions"],strict=True):
            n=f["clip"]
            sha=digest(_inside(SRC/"train",n))
            if sha!=inventory[n] or n in results or span!=[f["start"],f["end"]]:
                raise ValueError(n)
            if n in w and digest(_inside(OLD/"train",n))!=sha:
                raise ValueError("精训原件不匹配 "+n)
            why=common.copy()
            if q["origin"]!="真人歌曲分轨":
                why.append("非真人")
            else:
                if ms[n]["sha256"]!=sha:
                    raise ValueError("测量缓存不符")
                why+=checks(q,f,ms[n],w,bad)
                if n in LISTEN:
                    why.append("抽听："+LISTEN[n])
            results[n]=dict(title=q["title"],url=q["url"],source=q["file"],sha256=sha,
                            original_s=[round(t+q.get("offset_s",0),3) for t in span],
                            selected=not why,reasons=why,**f)
            if not why:
                keep.append(f)
        if keep:
            plan.append(dict(q,regions=[[f["start"],f["end"]] for f in keep],split="train"))
            rows.append(dict(row,clips=len(keep),candidates=len(keep),fragments=keep,
                        seconds=round(sum(f["end"]-f["start"] for f in keep),2),
                        **{k:round(sum(f[k] for f in keep),2) for k in ("voiced_s","g4_s","c5_s")}))
    if len(results)!=279 or not set(w)<=results.keys() or len(set(inventory.values()))!=279:
        raise ValueError("片段缺少或重复")
    return plan,rows,results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--recompute",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cache=OUT/"全量测量.json"
    if args.recompute or not cache.exists():
        ms=compute()
        if not cache.exists() and not args.verify:
            write(cache,ms)
        elif ms!=read(cache):
            raise ValueError("测量结果变化")
    if digest(cache)!="edc845ee9b28fd8e3567c3be0cf9b707c2f7e1c13048b20e547a1a88c107ee8f":
        raise ValueError("测量快照变化")
    ms=read(cache)
    plan,rows,results=filter_all(ms)
    selected={n:r["sha256"] for n,r in results.items() if r["selected"]}
    stats={k:round(sum(r[k] for r in rows),2) for k in ("clips","seconds","voiced_s","g4_s","c5_s")}
    stats.update({k:round(sum(ms[n][k] for n in selected),2) for k in ("simultaneous_c5","simultaneous_e5")})
    stats.update(sources=len(set(q["bvid"] for q in plan)),old=sum(n[0].isdigit() for n in selected))
    print(stats,Counter(s for r in results.values() for s in r["reasons"]))
    files={MANIFEST:plan,TARGET/"plan.json":plan,TARGET/"audit.json":rows,
           OUT/"逐段复核.json":dict(summary=stats,feature_sha256=selected,fragments=results)}
    if not args.verify:
        if TARGET.exists() or any(p.exists() for p in files):
            raise FileExistsError("已存在，请使用 --verify")
        (TARGET/"train").mkdir(parents=True)
        (TARGET/"holdout").mkdir()
        for n in selected:
            shutil.copyfile(_inside(SRC/"train",n),TARGET/"train"/n)
        for p,data in files.items():
            write(p,data)
    if (any(read(p)!=data for p,data in files.items()) or
            {p.name for p in (TARGET/"train").iterdir()}!=set(selected) or
            any(digest(_inside(TARGET/"train",n))!=sha for n,sha in selected.items())):
        raise ValueError("导出前后不一致")
    if not args.verify:
        (TARGET/"READY").write_text(digest(TARGET/"audit.json"),"ascii")
    require_features(TARGET)
    print("Verified",digest(TARGET/"audit.json"))


if __name__=="__main__":
    main()
