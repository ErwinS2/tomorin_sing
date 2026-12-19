"""Screen and audit real singing before listening. Results stay separate from live training."""
from __future__ import annotations

import os
import runpy
import io
import soxr
import argparse
from functools import lru_cache
import numpy as np
import soundfile as sf
import torch

from assets import ROOT, digest, verified
from cover import audio, voice
from training.expand_high import read
from training.longrun import atomic
from training.prepare import assess, periodicity
from training.pure20 import encoder
from training.solo_windows import DEST, HOME

WORK = ROOT/"训练记录"/"独唱筛选"
CLIPS = HOME/"入选"
PLAN = HOME.parent/"独唱增补片段.json"
REVIEW = WORK/"复听入选.json"
THRESHOLDS = {"c5":523.25, "e5":659.25, "f5":698.46}


def sustained(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((edges[1::2]-edges[::2]).max(initial=0))/100


def reasons(row):
    bad = list(row["flags"])
    if row["side_db"] > -12: bad.append("侧声")
    if row["voiced_s"] < .57 * row["seconds"]: bad.append("有效人声短")
    if row["periodicity"] < .9 or row["weak"] > .18: bad.append("弱周期")
    if row["jumps"] or row["above_1000_s"]: bad.append("跳音")
    if row["harmonic_peak"] >= .016: bad.append("多声部风险")
    if row["speaker"] < .435 and (row["high_sim"] < .435 or row["c5"] <= .35):
        bad.append("声纹不足")
    return bad


@lru_cache(maxsize=1)
def models():
    from vendor.rvc.rmvpe import RMVPE
    return (RMVPE(str(verified("rmvpe.pt")),False,device="cpu"), encoder(),
            runpy.run_path(str(ROOT/"训练素材"/"新声真人"/"核验.py")))


def measure(y, bvid):
    rm, speaker, helpers = models()
    x, p, _, _ = voice.analyze(y, "cpu", 0, pitch_model=rm)
    n = len(y)//441
    x, p = x[:n*160], p[:n]
    f, conf = helpers["pitch_fast"](x)
    side = audio.rms10((y[:,0]-y[:,1])*.5)
    level = audio.rms10(y.mean(1))
    corr = periodicity(x,p)
    def examine(i,j,*,full=True):
        s = slice(i,j)
        t = .068*np.percentile(level[s],97)
        r = assess(p[s],level[s],side[s],corr[s],t,-12.)
        active = (p[s]>=85)&(p[s]<=1000)&(level[s]>t)
        paired = active & (conf[s]>=.80) & (np.abs(f[s]-p[s])<.035*p[s])
        r.update(seconds=(j-i)/100, weak=round(float((corr[s][active]<.7).mean()),5) if active.any() else 1.)
        for k,hz in THRESHOLDS.items():
            valid=paired & (p[s]>=hz) & (f[s]>=hz)
            r[k]=int(valid.sum())/100
            r[k+"_run"]=sustained(valid)
        if full:
            data = x[i*160:j*160]
            r["speaker"],r["high_sim"]=speaker(data,bvid)
            r["harmonic_peak"]=helpers["harmonic_peak"](data,p[s])
            r["reject"]=reasons(r)
        return r
    return examine,level


def scan(path):
    meta=read(path.with_suffix(".json"))
    if meta["sha256"]!=digest(path):
        raise ValueError("人声分轨校验失败")
    bvid=meta["name"].split("-")[0]
    output=WORK/(path.stem+".json")
    if output.is_file() and read(output)["sha256"]==meta["sha256"]:
        return
    y,sr=sf.read(path,dtype="float32")
    if sr!=44100 or y.shape[1]!=2 or not np.isfinite(y).all():
        raise ValueError(path)
    examine,level=measure(y,bvid)
    n=len(level)
    choices=[]
    for size in (180,240,320,400):
        for i in range(0,n-size+1,20):
            j=i+size
            r=examine(i,j,full=False)
            if r["c5"]<.12 or r["periodicity"]<.87 or r["side_db"]>-10 or r["weak"]>.23 or r["flags"]:
                continue
            edge=(level[i:i+3].mean()+level[j-3:j].mean())/np.percentile(level,95)
            rank=6*r["e5_run"]+4*r["e5"]+r["c5"]+.3*r["c5_run"]-.3*edge+.11*size/100
            choices.append((rank,i,j))
    seen=[]
    rows=[]
    for rank,i,j in sorted(choices,reverse=True):
        if any(i < b and j > a for a,b in seen):
            continue
        r=examine(i,j)
        r.update(start=round(meta["start"]+i/100,2),end=round(meta["start"]+j/100,2))
        rows.append(r)
        if not r["reject"]:
            seen.append((i,j))
            print(bvid, r["start"],r["end"],r["c5"],r["e5"],r["e5_run"],r["speaker"],r["high_sim"],r["side_db"],flush=True)
    print(path.name,len(choices),len(seen),"shortlisted",flush=True)
    atomic(output,dict(meta,candidates=rows))


def clip_metrics(y, bvid):
    examine,level = measure(y,bvid)
    r = examine(0,len(level))
    if r["reject"]:
        raise ValueError((bvid,r))
    return r


def export():
    # Listen decisions bind to exact stereo stems. No automated admission from scan().
    selected=[]
    for name, choice in read(REVIEW).items():
        meta=read(DEST/(name+".json"))
        path=DEST/(name+".wav")
        bvid=meta["name"]
        original=read(HOME/(bvid+".json"))
        if (meta["sha256"] != choice["sha256"] or digest(path)!=choice["sha256"]
                or original["uploader"]!="MyGO_AveMujica" or "燈" not in original["title"]
                or digest(HOME/(bvid+".m4a"))!=meta["source"] or original["url"]!=meta["url"]):
            raise ValueError("待听音轨发生变化 "+name)
        y,sr=sf.read(path,dtype="float32")
        end=0
        for a,b in choice["regions"]:
            i,j=[round((v-meta["start"])*100) for v in (a,b)]
            if not (sr==44100 and end <= i < j <= len(y)//441 and 120 <= j-i <= 430):
                raise ValueError("复听窗口范围或时长有误")
            end=j
            v=y[i*441:j*441].copy()
            v[:220]*=np.linspace(0,1,220)[:,None]
            v[-220:]*=np.linspace(1,0,220)[:,None]
            dest=CLIPS/f"{bvid}_{round(a*100):05}_{round(b*100):05}.wav"
            buf=io.BytesIO()
            sf.write(buf,v,sr,format="WAV",subtype="PCM_24")
            buf.seek(0)
            r=clip_metrics(sf.read(buf,dtype="float32")[0],bvid)
            if dest.exists() and dest.read_bytes()!=buf.getvalue():
                raise FileExistsError(dest)
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                dest.write_bytes(buf.getvalue())
            selected.append(dict(title=choice["title"],url=meta["url"],bvid=bvid,
                origin="真人歌曲分轨",file=dest.relative_to(HOME.parent).as_posix(),split="train",
                source_sha256=meta["source"],sha256=digest(dest),offset_s=a,source_end_s=b,
                regions=[[0,(j-i)/100]],max_side_db=-12,metadata=dict(**r,
                double_c5_s=r["c5"],double_e5_s=r["e5"],double_f5_s=r["f5"],risk=[],
                review="逐段复听，未辨出抢唱、其他角色独唱或清晰异声部")))
            print(dest.name,r["c5"],r["e5"],r["f5"],flush=True)
    if not selected or (PLAN.exists() and selected!=read(PLAN)):
        raise ValueError("增补清单为空或与现有版本不同")
    atomic(PLAN,selected)


def verify_features():
    """Verify on the normalized 40 kHz audio and actual F0 used by training."""
    from train import require_features
    data=WORK/"提取"
    require_features(data)
    plan=read(PLAN)
    if read(data/"plan.json")!=plan:
        raise ValueError("增补清单与提取记录不一致")
    _,speaker,helpers=models()
    results=[]
    for q,a in zip(plan,read(data/"audit.json"),strict=True):
        frag,=a["fragments"]
        path=data/"train"/frag["clip"]
        if digest(HOME.parent/q["file"])!=a["sha256"] or a["sha256"]!=q["sha256"]:
            raise ValueError("来源发生变化")
        with np.load(path,allow_pickle=False) as z:
            y=soxr.resample(z["audio"],40000,16000)
            p=z["f0"]
        levels=audio.rms10(y,16000)
        corr=periodicity(y,p)
        active=(levels>.068*np.percentile(levels,97))&(p>=85)&(p<=1000)
        f,c=helpers["pitch_fast"](y)
        both=active & (c>=.8)&(np.abs(f-p)<.035*p)
        r=dict(frag,name=a["name"],sha256=digest(path),seconds=a["seconds"],
               harmonic_peak=helpers["harmonic_peak"](y,p),
               weak=round(float((corr[active]<.7).mean()),5) if active.any() else 1.)
        r["speaker"],r["high_sim"]=speaker(y,q["bvid"])
        for k,hz in THRESHOLDS.items():
            valid=both & (p>=hz)&(f>=hz)
            r[k]=int(valid.sum())/100
            r[k+"_run"]=sustained(valid)
        r["reject"]=reasons(r)
        print(r["name"],r["c5"],r["e5"],r["f5"],r["reject"])
        results.append(r)
    if any(r["reject"] for r in results):
        raise ValueError("提取后的音频未通过复核")
    atomic(WORK/"特征复核.json",results)


if __name__=="__main__":
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    torch.set_num_threads(3)
    WORK.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("scan","export","verify"),default="scan",nargs="?")
    action=parser.parse_args().action
    if action=="export":
        export()
    elif action=="verify":
        verify_features()
    else:
        for path in sorted(DEST.glob("*.wav")):
            if path.with_suffix(".json").is_file():
                scan(path)
