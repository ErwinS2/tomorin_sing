"""Freeze input recordings and E/J/K, cache the full guide analysis and J once per song."""
from pathlib import Path
import json
import numpy as np
import sing
from assets import ROOT, digest, stage06_preset
from cover import audio

BASE=ROOT/"训练记录"/"架构07"
SONGS=(ROOT/"输入/整曲对照/林俊杰 - 浪漫血液.m4a",ROOT/"输入/慢情歌对照/周杰伦 - 黑色幽默.m4a")
HASHES=("a74b99107c6c43e620fdf94f6d973bd4afd8d3530f1c089168d8488273798e01",
        "ef138493ae599a73fc4bc9aa3903b0866ba2c390aeae785d3566d361178ddb47")


def write(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf8"))


def freeze():
    BASE.mkdir(exist_ok=True)
    paths=[ROOT/"cover"/(s+".py") for s in (
        "audio","stage06","stage06_infer","articulated_infer","phase4","performance","articulated",
        "voice","onset_guard","guide_integrity","guide_auto","voice_body","phase_source",
        "whole","fusion","fusion_vst","production","studio_plugins","parts","part_shift","part_sources","part_mask")]
    if tuple(map(digest,SONGS))!=HASHES:
        raise ValueError("原曲已改变")
    row=dict(voice=stage06_preset(),sources=list(HASHES),code={p.name:digest(p) for p in paths},
             pitch=7,rate=.52,room=.08,seed=2026,backing="parts",mix="whole",pitch_motion="legacy")
    path=BASE/"基准.json"
    if not path.exists():
        write(path,row)
    if row!=read(path):
        raise ValueError("冻结配置已变")
    return row


def load(i):
    folder=BASE/str(i)
    info=read(folder/"source.json")
    if info["baseline"]!=digest(BASE/"基准.json") or info["source"]!=HASHES[i]:
        raise ValueError("输入已改变")
    arrays={}
    for k,expected in info["files"].items():
        file=folder/(k+".npy")
        if digest(file)!=expected: raise ValueError(k)
        arrays[k]=np.load(file,allow_pickle=False,mmap_mode="c")
    return arrays,info


def prep(i):
    from cover import voice,parts
    from cover.guide_auto import enhance
    import torch
    torch.set_num_threads(3)
    freeze()
    folder=BASE/str(i)
    folder.mkdir(exist_ok=True)
    if (folder/"source.json").exists():
        load(i)
        return
    args=sing.args_for([str(SONGS[i]),"--pitch","7","--voice","stage06","--mix-mode","whole",
        "--room",".08","--lift","--compress","--auto-guide","--device","cuda"])
    song,vocals,lead,guide,sep,names=sing.prepare_stems(args,"cuda")
    del vocals
    voice.clean()
    x,hz,cuts,plan=voice.analyze(guide,"cuda",7)
    voice.clean()
    data={}
    ref=enhance(guide.copy(),hz,report=data)
    data["changed"]=not np.array_equal(ref,guide)
    if data["changed"]:
        x,hz,cuts,plan=voice.analyze(ref,"cuda",7)
        voice.clean()
    # The usual nearest-key shortcut maps +7 to -5. This protocol explicitly
    # requires the backing an octave above that shortcut.
    plan["automatic_backing_semitones"]=plan["backing_semitones"]
    plan["backing_semitones"]=7
    if plan["rvc_semitones"]!=7 or plan["vocal_post_semitones"]:
        raise ValueError(plan)
    plan.update(retrieval_mode="base",phrasing=False,noise_scale=.66666)
    back={}
    band=parts.transpose(song-lead,7,device="cuda",report=back,
             progress=lambda j,n:print("J",j,n,flush=True))
    if back["fallbacks"] or back["analysis_passes"]!=1: raise ValueError(back)
    files={}
    arrays=dict(song=song,lead=lead,guide=guide,x=x,hz=hz,band=band)
    if data["changed"]: arrays["ref"]=ref
    for k,a in arrays.items():
        if not np.isfinite(a).all(): raise ValueError(k)
        path=folder/(k+".npy")
        # Old and new checksummed inputs can share NTFS storage. Replace the
        # directory entry when regenerating, never mutate a shared inode.
        temporary=folder/(k+".part.npy")
        np.save(temporary,a,allow_pickle=False)
        temporary.replace(path)
        files[k]=digest(path)
    write(folder/"source.json",dict(source=digest(args.song),baseline=digest(BASE/"基准.json"),
          files=files,sep=sep,names=names,adjust=data,back=back,cuts=list(map(int,cuts)),
          plan=plan,n=len(song),seconds=len(song)/audio.SR))
    print("READY",i,len(song)/audio.SR,flush=True)


if __name__=="__main__":
    import sys
    for i in map(int,sys.argv[1:]): prep(i)
