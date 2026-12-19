"""Compare a new-voices trial on the fixed 20 cached excerpts, without changing the blind playlist."""
import sys
import numpy as np
import torch

from assets import ROOT, digest
from cover import audio, stem_library
from training.choose_mandarin import WORK, MANIFEST, WINDOW, read, path_for
from training.longrun import atomic
from training.mandarin import Session, MARGIN, CORE, match_loudness, yield_to_studio


def measure(run):
    folder=ROOT/"训练记录"/run
    if not folder.name.startswith("浏览器-") or folder.resolve().parent!=ROOT/"训练记录":
        raise ValueError("请指定浏览器训练记录的目录名")
    cfg=read(folder/"配置.json")
    assert cfg["dataset"]=="新声联合" and cfg["parent"]=="精训"
    assert cfg["audit_sha256"]==digest(ROOT/"训练记录"/"新声联合"/"特征"/"audit.json")
    assert cfg["rounds"]==1 and cfg["epochs"]==4
    weights=folder/"模型"/"voice-4.pth"
    index=weights.parent/"voice.index"
    stats=read(folder/"评估-4.json")
    assert stats["model_sha256"]==digest(weights) and stats["index_sha256"]==digest(index)
    torch.set_num_threads(4)
    trial=Session()
    trial.paths["new"]=(weights,index)
    records=[]
    # Save only one short sampler, rather than yet another copy of the full playlist.
    clips=[]
    for item,row in zip(read(MANIFEST),read(WORK/"实测.json"),strict=True):
        path=path_for(item)
        assert row["source"]==item["sha256"] and row["models"]==trial.identities
        yield_to_studio()
        song,vocal,_,cache=stem_library.extract(path,row["start"]-MARGIN,WINDOW,False,"cuda",
                                               lambda *_:None,cache_only=True)
        assert cache["hit"] and cache["computed"]==0
        # Rerun the original control once as a numerical check on the evaluation setup.
        keys=("high","new") if not records else ("new",)
        mixes,pitch,_=trial.convert(vocal,song-vocal,row["pitch"],keys)
        if not records:
            for cat in ("all","upper_decile","target_c5"):
                for metric in ("source_seconds","within_50_cents_pct"):
                    a=pitch["high"][cat][metric]
                    b=row["praat"]["high"][cat][metric]
                    if a!=b and (a is None or b is None or abs(a-b)>.15):
                        raise ValueError("基线复现未通过")
        records.append(dict(source=row["source"],title=row["title"],start=row["start"],
                            pitch=row["pitch"],praat=pitch["new"],separation=cache))
        if item["title"] in ("晴天","江南","遇见","后来","寂寞先生"):
            clips.append(mixes[-1])
        print(item["title"],pitch["new"]["all"]["within_50_cents_pct"],flush=True)
    assert len(clips)==5
    target=match_loudness(clips)
    data=[]
    for clip in clips:
        if data:data.append(np.zeros((audio.SR,2),dtype="f"))
        data.append(clip)
    wav=ROOT/"输出"/"新声联合 五曲试听.wav"
    tmp=wav.with_suffix(".part.wav")
    audio.save(tmp,np.concatenate(data),final=True)
    tmp.replace(wav)
    summary=dict(run=run,model=digest(weights),index=digest(index),data=cfg["audit_sha256"],
                 sha256=digest(wav),target_lufs=target,results=records)
    atomic(WORK/"新声试验.json",summary)
    print(wav,flush=True)


if __name__=="__main__":
    measure(sys.argv[1])
