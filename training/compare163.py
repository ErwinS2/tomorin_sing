"""Publish the +5 retraining comparison after development-only checkpoint selection."""
from __future__ import annotations

import argparse
import msvcrt
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr
import torch

from assets import ROOT, digest
from cover import audio
from training import mandarin as m, models5, select163 as sel, thermal
from training.longrun import atomic
from training.post_octave import fingerprints, alignment
from training.report163 import KEYS, write_report
from training.retrieval_similarity import speaker
from training.verify_ballads import observations, SCOPES, read, require, check_song

GROUP="重训对照升5"
WORK=ROOT/"训练记录"/GROUP
OUT=ROOT/"输出"/GROUP
PLAN=dict(voice_semitones=5,rvc_semitones=5,backing_semitones=5,vocal_post_semitones=0)


def bundle(cfg):
    old_paths,old_ids=models5.bundle()
    paths=dict(solo=old_paths["solo"],tune=(sel.MODEL/"control.pth",sel.INDEX),
               fresh=(sel.MODEL/"best.pth",sel.INDEX))
    paths["full"]=paths["fresh"]
    tune=cfg["models"]["tune"]["epoch"]
    fresh=cfg["models"]["fresh"]["epoch"]
    labels=dict(solo="独唱增补 153 · 20+2 轮",tune=f"同集微调 163 · 20+{tune} 轮",
                fresh=f"重训 163 · {fresh} 轮 · 标准推理",full=f"重训 163 · {fresh} 轮 · 增强推理")
    profiles={k:cfg["profile" if k=="full" else "base"] for k in KEYS}
    ids={k:dict(label=labels[k],model=digest(a),index=digest(b),profile=profiles[k])
         for k,(a,b) in paths.items()}
    require(len({v["model"] for v in ids.values()})==3 and
            all(ids["solo"][f]==old_ids["solo"][f] for f in ("model","index")),"对照模型身份异常")
    return paths,ids,profiles


def tracks():
    playlist=list(models5.catalog())
    original=read(models5.WORK/"实测.json")
    require(len(playlist)==len({s["title"] for s in playlist})==len({s["source"] for s in playlist})==43,
            "曲目列表有变")
    for track,ref in zip(playlist,original,strict=True):
        require(all(ref[k]==v for k,v in track.items()) and ref["guide"]["pitch_plan"]==PLAN and
                ref["duration"]==m.LENGTH and ref["pitch"]==5 and ref["rate"]==m.RATE and ref["room"]==.08,
                "与上轮选段或设置不符")
        # Keep the previous round intact. This round also selects on 可惜没如果.
        if track["title"] in sel.SOURCES:
            track = dict(track, collection="开发")
        yield track,ref


def verify(folder,row,ref,ids):
    require(row["guide"]["pitch_plan"]==PLAN and row["pcm_sha256"]==ref["pcm_sha256"],"分轨或移调变更")
    require(row["models"]==ids and row["pitch"]==5,"模型配置或音高变更")
    for k in KEYS:
        require(all(row["inference"][k].get(f)==v for f,v in ids[k]["profile"].items()),"推理参数不符")
        require(-1.00001<=row["speaker"][k]<=1.00001,"干声声纹不符")
    for scope in SCOPES:
        observations(row,scope,keys=KEYS)
        for field in ("source_seconds","source_threshold_hz"):
            require(row["praat"]["solo"][scope][field]==ref["praat"]["solo"][scope][field],
                    "原人声统计发生变化")
    spread,peak=check_song(folder,row,{k:(v["model"],v["index"]) for k,v in ids.items()},keys=KEYS)
    return dict(spread_lu=spread,peak_dbtp=peak)


def check_sync(folder,bed):
    """Use the room-free reference if vocal reflections bias the inter-mix peak."""
    waves={k:sf.read(folder/(k+".wav"),dtype="float32")[0] for k in KEYS}
    anchor=waves["solo"]
    if np.std(anchor[:,0]-anchor[:,1])<=.0005:
        return {}
    try:
        return {"alignment":{k:alignment(waves[k],anchor) for k in KEYS[1:]}}
    except ValueError as err:
        print("改用无混响的原始升调伴奏逐版核对",err,flush=True)
        pure=audio.shift_stereo(bed,PLAN["backing_semitones"])[m.CORE]
        return {"alignment_ref":"shifted_bed",
                "alignment":{k:alignment(waves[k],pure) for k in KEYS}}


def process(session,record,ref,ids,profiles,cosine,selection_hash,audit):
    folder=OUT/(record["artist"]+" - "+record["title"])
    dest=folder/"对照.json"
    expected=dict(**record,pitch=5,duration=m.LENGTH,rate=m.RATE,room=.08,models=ids,
                  selection=selection_hash,pcm_sha256=ref["pcm_sha256"])
    if dest.exists():
        old=read(dest)
        require(all(old[k]==v for k,v in expected.items()),"已有其他版本的对照，请先归档")
        if audit:
            vox,bed=models5.sources(ref)
            require(fingerprints(vox,bed)==old["pcm_sha256"],"原始分轨不符")
            sync=check_sync(folder,bed)
            require(sync.get("alignment_ref")==old.get("alignment_ref") and
                    sync.get("alignment",{}).keys()==old.get("alignment",{}).keys(),"对齐记录变化")
            checks=verify(folder,old,ref,ids)
            require(abs(checks["spread_lu"]-old["checks"]["spread_lu"])<.0001 and
                    abs(checks["peak_dbtp"]-old["checks"]["peak_dbtp"])<.0001,"实测电平变化")
        else:
            require(all(digest(folder/(k+".wav"))==old["hashes"][k] for k in KEYS),"已有音频损坏")
        return old
    require(not audit,"尚未生成 "+record["title"])
    m.yield_to_studio()
    thermal.pause_if_hot(block=True)
    # The previous collection identifies the stem location, independently
    # of this round's evaluation split.
    vox,bed=models5.sources(ref)
    require(fingerprints(vox,bed)==ref["pcm_sha256"],"上轮原始分轨不符")
    dry,details={},{}
    result=session.convert(vox,bed,5,keys=KEYS,dry_out=dry,profiles=profiles,inference_out=details)
    require(result is not None,"导唱不足")
    mixes,scores,guide=result
    require(guide==ref["guide"],"导唱前处理不同")
    expected.update(target_lufs=m.match_loudness(mixes),guide=guide,praat=scores,inference=details,
                    speaker={k:cosine(soxr.resample(y,m.SR,16000)) for k,y in dry.items()},
                    baseline_matches=(scores["solo"]==ref["praat"]["solo"]),hashes={})
    with TemporaryDirectory(dir=WORK) as temp:
        stage=Path(temp)
        for k,wave in zip(KEYS,mixes,strict=True):
            dest_wav=stage/(k+".wav")
            audio.save(dest_wav,wave,final=True)
            expected["hashes"][k]=digest(dest_wav)
        expected["checks"]=verify(stage,expected,ref,ids)
        # Side-channel cross-correlation checks synchronized switching.
        expected.update(check_sync(stage,bed))
        folder.mkdir(exist_ok=True,parents=True)
        for k in KEYS:
            (stage/(k+".wav")).replace(folder/(k+".wav"))
        atomic(dest,expected)
    return expected


def run(audit=False):
    torch.set_num_threads(4)
    os.environ["RVC_THERMAL_GUARD"]="1"
    cfg=sel.frozen(audit_only=True) if audit else sel.select()
    paths,ids,profiles=bundle(cfg)
    session=None if audit else m.Session(bundle=(paths,ids))
    cosine=None if audit else speaker()
    token=digest(sel.FREEZE)
    rows=[]
    for record,ref in tracks():
        row=process(session,record,ref,ids,profiles,cosine,token,audit)
        rows.append(row)
        print(len(rows),record["title"],"复核" if audit else "就绪",row["baseline_matches"],flush=True)
    require(len({v for r in rows for v in r["hashes"].values()})==172,"有重复录音")
    require(token==digest(sel.FREEZE) and cfg==sel.frozen(audit_only=audit),"选定参数变化")
    if audit:
        require(read(WORK/"实测.json")==rows,"逐曲记录与总表不一致")
    else:
        atomic(WORK/"实测.json",rows)
    write_report(rows,WORK)
    print("已核验",len(rows),"首",len(rows)*4,"条，原独唱复现",sum(r["baseline_matches"] for r in rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/"batch.lock").open("a+b") as fh:
        fh.seek(0)
        msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
        run(args.audit)
