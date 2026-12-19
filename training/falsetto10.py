"""CPU-only model E guided synthesis for weakly labelled falsetto-style augmentation.

The trained E network generates the actual samples. The extra source and
frequency controls live on its 10 ms frame grid, before its waveform output.
No singing labels are inferred solely from pitch. No training or index update.
"""
from __future__ import annotations

import os
if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
                      OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")

import argparse
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from assets import ROOT, local_voice, stage06_preset, digest, verified
from cover import audio, stage06_infer, voice
from cover.stage06 import StageVoice
from training import p0_holdout as p0, register10

HOME = ROOT/"训练记录/数据集10/假声合成"
POOL = ROOT/"训练素材/持续寻声/发声专项/原有候选/有效片段.json"
REVIEW = ROOT/"训练素材/发声分类/分类结果.json"
F_RECORD = ROOT/"训练记录/架构07/数据/核验.json"
# Existing reviews, including soft attacks, decays and weak-to-strong transitions.
# Ascending IDs are purposefully avoided so several styles occur in the pilot set.
PRIORITY = """S309 W021 S113 W031 S210 W014 S302 W018 S209 S213 W022 S304
S112 W017 S310 W002 S312 W020 S202 W012 S218 W024 S211 W013 S219 W030
S212 W023 S115 W026 W003 W028 W004 W001 W005 W006 S116 W007 W027""".split()
TILT = (5.4, -2.9, -3.9, -4.5, -4.8, -5., -5., -5., 0.)
SEED = 261218
VERSION = 1


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text("utf8"))


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n", "utf8")
    temp.replace(path)


def color(local, path, hz, amount):
    """Thin the upper partials of the pitched source, preserving unvoiced sounds."""
    gate = local[4] * ((hz[:,None]-345.)/140.).clamp(0,1.)
    a = F.avg_pool1d(gate, 7, 1, 3)*gate.gt(0)*amount
    period, breath, effort = path.state.split(1,dim=1)
    state = torch.cat((period, breath+(1.-breath)*.29*a, effort*(1.-.32*a)),dim=1)
    source = torch.cat((local[1][:,:1]+.12*a, local[1][:,1:8]*(1.-.43*a),
                        local[1][:,8:]),dim=1)
    # H1..H8 only, residual channel untouched. No filter on consonants.
    db = path.gains.new_tensor(TILT)[None,:,None]
    out = replace(path,state=state,gains=path.gains+a*db,gain_db=path.gain_db-1.4*a)
    return (local[0],source,*local[2:]),out


class LightE(StageVoice):
    amount = 1.
    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        local,path,gap = super().curves(z,hz,phone,lengths,acoustic,cues,controls)
        local,path = color(local,path,hz,self.amount)
        return local,path,gap


def semitones(f0):
    pitch = f0[(f0>=110)&(f0<=950)]
    check(len(pitch)>=30,"主唱时长不足")
    target = 12*np.log2(580/np.median(pitch))
    cap = 12*np.log2(790/np.percentile(pitch,98))
    return int(np.clip(min(round(target),np.floor(cap)),0,11))


def conflicts(row, baseline):
    return any(x["source_sha256"]==row["source_sha256"] and
               max(x["start"],row["start"]) < min(x["end"],row["end"])-1.e-6 for x in baseline)


def sources():
    f = read(F_RECORD)
    refs = f["references"]+f["comparison"]
    badtitles = {p0.song_key(r["title"]) for r in refs}
    reserved = {r.get("source_sha256",r.get("sha256")) for r in refs}
    bvs = set(re.findall(r"BV[A-Za-z0-9]{10}",str(refs)))|{"BV1Ti42197N8","BV1xzcuewEKT"}
    eligible = {r["id"]:r for r in read(POOL) if r["状态"] in ("优先复核","补充备选")}
    review = {r["id"]:r for r in read(REVIEW)}
    previous = [r for r in review.values() if r["group"]=="train"]+f["labels"]
    for k in PRIORITY:
        r = eligible[k]
        check(review[k]["reviewed"] and review[k]["sha256"]==r["sha256"] and r["原听评"], "未确认听评 "+k)
        check(r["path"]==r["listen"] and digest(ROOT/r["path"])==r["sha256"], "来源损坏 "+k)
        bv = re.search(r"BV[A-Za-z0-9]{10}",r["source"])[0]
        if (bv in bvs or r["source_sha256"] in reserved or p0.song_key(r["title"]) in badtitles
                or conflicts(r,previous)):
            continue
        previous.append(r)
        yield dict(r,bvid=bv)


def models():
    from vendor.rvc.rmvpe import RMVPE
    weights,index = local_voice("stage06")
    check(stage06_preset()["weights"]==digest(weights), "E 模型摘要错误")
    net,rate = stage06_infer.load_trained(weights,"cpu")
    light = LightE(net.trunk)
    light.load_state_dict(net.state_dict(),strict=True)
    check(all(torch.equal(v,net.state_dict()[k]) for k,v in light.state_dict().items()), "模型权重变化")
    del net
    light.eval().requires_grad_(False)
    return ((voice.load_hubert("cpu"),light,rate,voice.Retrieval(index)),
            RMVPE(str(verified("rmvpe.pt")), False, device="cpu"))


@torch.inference_mode()
def synth(source, bundle, n):
    loaded, rmvpe = bundle
    guide,sr=sf.read(ROOT/source["path"],dtype="float32",always_2d=True)
    check(len(guide)>sr and guide.shape[1] in (1,2) and np.isfinite(guide).all(),"无效导唱")
    if sr!=44100:
        guide=audio.resample(guide,sr,44100)
    if guide.shape[1]==1:
        guide=np.repeat(guide,2,axis=1)
    frames=round((source["end"]-source["start"])*100)
    check(abs(len(guide)-frames*441)<442, "原片时标不符 "+source["id"])
    guide=audio.fit(guide,frames*441)
    x,hz,cuts,_=voice.analyze(guide,"cpu",0,pitch_model=rmvpe)
    key=semitones(hz)
    cfg=voice.pitch_plan(hz,voice.rms10(x,16000),key)
    cfg.update(phrasing=False,retrieval_mode="base",noise_scale=.50,synthesis_seed=SEED+n)
    light = loaded[1]
    light.amount = (.89,1.00,.81,.94)[n%4]
    y=stage06_infer.synthesize(x,hz,cuts,cfg,"cpu",.52,guide,lambda *_:None,loaded=loaded)
    check(len(y)==len(guide) and np.isfinite(y).all() and abs(y).max()>1.e-5,"异常输出")
    y=y.astype("f",copy=True)
    y*=min(1.,.91/float(np.max(abs(y))))
    fade=np.sin(np.linspace(0.,np.pi/2,132))**2
    y[:132]*=fade
    y[-132:]*=fade[::-1]
    stats=register10.analyze(y,44100)
    sid=f"S6{n:03d}"
    return y,dict(id=sid,guide_id=source["id"],guide_file=source["path"],guide_sha256=source["sha256"],
        guide_review=source["原听评"],title=source["title"],bvid=source["bvid"],url=source["source"],
        start_s=source["start"],end_s=source["end"],duration_s=frames/100,frames=frames,
        source_sha256=source["source_sha256"],kind="synthetic",sr=44100,channels=1,
        origin="E 模型定向合成",style="合成假声风格",register_verified=False,guide_overlaps_train=False,
        pitch_shift=key,synthesis_seed=SEED+n,index_rate=.52,noise_scale=.50,style_strength=light.amount,
        model_sha256=stage06_preset()["weights"],prior_dereverb=True,already_dry=True,
        guide_p50=float(np.median(hz[hz>0])),metrics=stats,
        c5_s=stats["c5_s"],falsetto_s=stats["falsetto_s"],falsetto_ranges=stats["falsetto_spans"])


def track(wave, sr, n):
    """Independent Praat contour on the same 10 ms clock as register10."""
    import parselmouth as pm
    y=audio.fit(audio.resample(wave,sr,16000),160*n)
    p=register10._pitch(pm.Sound(y,sampling_frequency=16000),n,"to_pitch_ac")
    level=np.sqrt(np.mean(y.reshape(n,160)**2,axis=1))
    return np.where(level>.068*np.percentile(level,97),p,0.)


def audit():
    """Reopen all assets, isolate synthetic labels and inspect measured pitch."""
    manifest=HOME/"清单.json"
    signature=digest(manifest)
    data=read(manifest)
    preset=stage06_preset()
    check(data["version"]==VERSION and data["preset"]==preset and digest(POOL)==data["source_pool_sha256"],
          "模型或导唱库变化")
    pool={r["id"]:r for r in sources()}
    rows=data["clips"]
    for field in ("id","sha256","guide_id","guide_sha256"):
        check(len(set(r[field] for r in rows))==len(rows),"合成重复 "+field)
    check({p.name for p in (HOME/"wav").glob("*.wav")}=={r["id"]+".wav" for r in rows},
          "目录中存在多余或缺少的音频")
    # The clip names alone cannot identify cross-posts or cuts at other offsets.
    original=read(HOME.parent/"真人候选/manifest.json")
    check(len(original)==174,"缺失真人基线")
    bank={}
    for real in original:
        path=ROOT/real["file"]
        check(digest(path)==real["sha256"],"真人基线音频被更改")
        wave,s=sf.read(path,dtype="float32",always_2d=True)
        bank[real["id"]]=p0.mono(wave.mean(1),s)
    detail=[]
    for row in rows:
        k=row["id"]
        path=HOME/"wav"/(k+".wav")
        src=pool[row["guide_id"]]
        check(path==ROOT/row["file"] and digest(path)==row["sha256"] and
              row["guide_sha256"]==src["sha256"] and row["guide_file"]==src["path"]
              and row["source_sha256"]==src["source_sha256"] and row["bvid"]==src["bvid"]
              and row["model_sha256"]==preset["weights"] and row["kind"]=="synthetic"
              and not row["register_verified"],"波形或来源异常 "+k)
        y,sr=sf.read(path,dtype="float32")
        n=row["frames"]
        check(sr==44100 and y.shape==(n*441,) and abs(y).max()<.92 and np.isfinite(y).all()
              and sf.info(path).subtype=="FLOAT","输出格式异常 "+k)
        metrics=register10.analyze(y,sr)
        for key in ("c5_s","clear_c5_s","falsetto_s","voiced_s"):
            check(metrics[key]==row["metrics"][key],"独立声区复算差异 "+k)
        guide,s=sf.read(ROOT/src["path"],dtype="float32",always_2d=True)
        mono=p0.mono(guide.mean(1),s)
        similarity,nearest=max((p0.correlation(mono,w),uid) for uid,w in bank.items())
        check(similarity<p0.THRESHOLD,"导唱与现有录音疑似重合 "+k+" "+nearest)
        bank[k]=mono
        target=track(guide.mean(1),s,n)*2**(row["pitch_shift"]/12)
        measured=track(y,sr,n)
        valid=(target>=85)&(target<=1000)
        check(valid.sum()>=20,"可比帧不足 "+k)
        error=1200*np.log2(np.maximum(measured[valid],1.)/target[valid])
        hits=int(np.sum(np.abs(error)<=50))
        count=int(valid.sum())
        detail.append(dict(id=k,guide_id=src["id"],peak=float(abs(y).max()),frames=count,
                           nearest=nearest,guide_corr=round(similarity,6),
                           matched=hits,hit_pct=round(100*hits/count,2),
                           c5_s=metrics["c5_s"],clear_c5_s=metrics["clear_c5_s"],
                           falsetto_s=metrics["falsetto_s"],falsetto_on_c5_s=metrics["falsetto_on_c5_s"],
                           voiced_s=metrics["voiced_s"]))
    result=dict(clips=len(detail),sources=len({r["source_sha256"] for r in rows}),
                songs=len({p0.song_key(r["title"]) for r in rows}),
                style_candidates=sum(d["falsetto_s"]>0 for d in detail),
                guide_corr_peak=max(d["guide_corr"] for d in detail),
                measured_hit_pct=round(100*sum(d["matched"] for d in detail)/sum(d["frames"] for d in detail),2),
                measured_seconds={key:round(sum(d[key] for d in detail),2)
                                  for key in ("c5_s","clear_c5_s","falsetto_s","falsetto_on_c5_s","voiced_s")})
    check(digest(manifest)==signature,"审核期间清单变化")
    save(HOME/"核验.json",dict(summary=result,detail=detail,manifest_sha256=digest(manifest),
                              source_code_sha256=digest(Path(__file__)),register_rules=register10.RULES,
                              duplicate_check="导唱对 174 段真人及本组合成所用其余导唱。1 秒窗口，步长 0.5 秒，4 kHz 全延迟去均值相关绝对值，不能排除明显变速变调的重复。",
                              pitch_test="导唱原调经记录半音换算，输出 ±50 音分命中，未检出计入分母。",
                              note="所有片段均为直出模型干声，prior_dereverb 表示跳过二次去混响。"))
    print(result,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,default=27)
    parser.add_argument("--seconds",type=float,default=91.)
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.audit:
        return audit()
    pool=list(sources())
    print("eligible",len(pool),[r["id"] for r in pool],flush=True)
    check(len(pool)>=args.count,"独立候选不足")
    HOME.mkdir(parents=True,exist_ok=True)
    (HOME/"wav").mkdir(exist_ok=True)
    manifest=HOME/"清单.json"
    meta=dict(version=VERSION,preset=stage06_preset(),cpu_threads=4,source_pool_sha256=digest(POOL),
              method="E 声源气流及力度调制与谐波控制，原导唱只提供旋律、节奏与内容。",
              caveat="人工控制的合成假声风格。声学倾向另列，不能证明真人唱法。",tilt_db=TILT)
    prior=read(manifest) if manifest.exists() else {}
    done={r["guide_id"]:r for r in prior.get("clips",[])}
    clips=[]
    net=None
    for n,src in enumerate(pool,1):
        if len(clips)>=args.count or sum(r["duration_s"] for r in clips)>=args.seconds:
            break
        row=done.get(src["id"])
        if row is not None:
            check(prior["version"]==VERSION and row["guide_sha256"]==src["sha256"]
                  and row["model_sha256"]==meta["preset"]["weights"]
                  and digest(ROOT/row["file"])==row["sha256"],"旧记录校验失败")
        else:
            if net is None:
                net=models()
            wave,row=synth(src,net,n)
            if row["metrics"]["clear_voiced_s"]<.45:
                print("skipped",src["id"], "voicing",row["metrics"]["clear_voiced_s"],flush=True)
                continue
            file=HOME/"wav"/(row["id"]+".wav")
            sf.write(file,wave,44100,subtype="FLOAT")
            row.update(file=p0.relative(file),sha256=digest(file))
        clips.append(row)
        print(row["id"],src["id"],row["pitch_shift"],row["duration_s"],row["c5_s"],row["falsetto_s"],
              row["metrics"]["p50_hz"],flush=True)
        if len(clips)>=len(done):
            save(manifest,dict(**meta,clips=clips,
                 totals={k:round(sum(x[k] for x in clips),2) for k in ("duration_s","c5_s","falsetto_s")}))
    print("done",len(clips),read(manifest)["totals"],flush=True)


if __name__=="__main__":
    main()
