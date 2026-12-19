"""If stereo dereverberation discards the performance, isolate one intact vocal channel."""
import os
import numpy as np
import torch
from training import phase4_inputs as src
from training.body_inputs import read,record,save,pcm,SR
from training.sep_post import separate_stage,DRY
from training.silk_metrics import _pitch


def check(signal):
    x=signal[4*SR:20*SR].mean(1)
    hz=_pitch(x)
    level=np.sqrt((x.reshape(-1,441)**2).mean(1))
    valid=(hz>75)&(hz<650)&(level>.05*np.percentile(level,97))
    return dict(voiced_s=float(valid.sum()/100),rms=float(x.std()),p50=float(np.median(hz[valid])) if valid.any() else 0.)


def damaged(lead,dry):
    return dry["rms"]<.12*lead["rms"] or dry["voiced_s"]<.65*lead["voiced_s"]


def load(i):
    meta,signals=src.load(i)
    if i<6:return meta,signals
    folder=src.folder(i)
    receipt=folder/"guide_check.json"
    if not receipt.is_file():
        raise ValueError(f"英文导唱 {i} 需要先做语音完整性核验")
    info=read(receipt)
    if info["source"]!=meta["stems"]:
        raise ValueError("英文导唱的原始分轨发生改变")
    if info["choice"]!="original":
        signals["dry"]=src._read_wav(folder/"checked.wav")
    if pcm(signals["dry"])!=info["guide"] or damaged(info["lead"],info["final"]):
        raise ValueError("导唱指纹或有效人声比例异常")
    return dict(meta,stems=dict(meta["stems"],dry=info["guide"]),guide_check=info),signals


def repair(i):
    folder=src.folder(i)
    receipt=folder/"guide_check.json"
    if receipt.exists():
        print(i,load(i)[0]["guide_check"])
        return
    meta,w=src.load(i)
    main=w["lead"]
    selected=w["dry"]
    lead,raw=map(check,(main,selected))
    choice="original"
    record0=dict(source=meta["stems"],lead=lead,raw=raw)
    if damaged(lead,raw):
        # Use one take for double-tracked vocals. Keep the original stereo lead
        # for the subtraction from the backing. Redo only the last pass.
        side=int(np.argmax(main[4*SR:20*SR].std(0)))
        mono=np.repeat(main[:,side:side+1],2,axis=1)
        print(i,lead,raw,side,flush=True)
        selected=separate_stage(mono,DRY,"cuda")
        record0.update(retry=check(selected),channel=side)
        choice="single_channel_dereverb"
        if damaged(lead,record0["retry"]):
            selected=mono
            choice="single_channel_lead"
        save(folder/"checked.wav",selected)
    after=check(selected)
    if after["voiced_s"]<6 or damaged(lead,after):
        raise ValueError("英文分离缺失过多")
    record(receipt,**record0,choice=choice,guide=pcm(selected),final=after)
    print(i,load(i)[0]["guide_check"],flush=True)


if __name__=="__main__":
    import sys
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(2)
    for s in sys.argv[1:]:
        repair(int(s))
