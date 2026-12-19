"""Verify and prepare the same E input before comparing production effects."""
import os
import numpy as np
import torch

from assets import ROOT, digest
from cover import audio, backing, stage06_infer
from cover.guide_auto import enhance
from cover.voice_body import lift_voice
from cover.mix_compressor import compress_vocal
from training import stage06_render as stage, thermal
from training.body_inputs import read, record, SR, LENGTH
from training.body_render import CORE, STEP, RATE, PROFILE
from training.sep_render import load_wav
from training.verify_ballads import require

BASE = ROOT/"训练记录"/"制作01-伴奏与混音"
CACHE = ROOT/".cache"/"mix01"
SONGS = range(8)


def identity(i):
    f = stage.BASE/"work"/str(i)/"metrics.json"
    return dict(stage=digest(f),prepare=digest(ROOT/"training/mix_prepare.py"),
                backing=digest(ROOT/"cover/backing.py"),mask=digest(ROOT/"cover/beat_mask.py"))


def ready(i):
    receipt = read(CACHE/f"{i}.json")
    fp = CACHE/f"{i}.npz"
    require(receipt["config"]==identity(i) and digest(fp)==receipt["sha256"],"试听输入或实现发生变化")
    return receipt,fp


def prepare():
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    model,index,_,settings = stage.dependencies()
    session = stage.mandarin.Session(bundle=({},{}))
    loaded = stage06_infer.bundle(model,index,"cuda")
    drum_net = backing.drum_model("cuda")
    CACHE.mkdir(parents=True,exist_ok=True)
    for i in SONGS:
        if (CACHE/f"{i}.json").exists():
            ready(i)
            continue
        thermal.pause_if_hot(block=True)
        meta,sig = stage.previous.inputs.load(i)
        previous = read(stage.BASE/"work"/str(i)/"metrics.json")
        require(previous["settings"]==settings and previous["stems"]==meta["stems"],
                "E 版素材或模型发生变化")
        guide = sig["dry"]
        x,hz,cuts,plan = session.analyze(guide,STEP)
        ref = enhance(guide.copy(),hz,report={})
        if not np.array_equal(guide,ref):
            x,hz,cuts,plan = session.analyze(ref,STEP)
        require(previous["cuts"]==list(cuts),"断句不一致")
        cfg = dict(plan,**PROFILE)
        dry = stage06_infer.synthesize(x,hz,cuts,cfg,"cuda",RATE,ref,lambda *_:None,loaded=loaded)
        dry = lift_voice(dry,hz,enabled=True)
        oldvoice = compress_vocal(dry)[CORE].copy()
        fade = np.sin(np.linspace(0,np.pi/2,round(.075*SR)))**2
        oldvoice[:len(fade)] *= fade
        oldvoice[-len(fade):] *= fade[::-1]
        oldvoice *= np.float32(audio.gain(previous["gain_db"]["E_dry"]))
        path = stage.SITE/"audio"/str(i)/"E_dry.wav"
        require(digest(path)==previous["checks"]["files"]["E_dry"]["sha256"],"E 存档变化")
        err = float(np.max(abs(oldvoice-load_wav(path,SR*LENGTH,"PCM_24")[:,0])))
        require(err<1.e-5,"无法复现 E 版干声")
        original = sig["song"]-sig["lead"]
        same = audio.shift_stereo(original,STEP)
        report = {}
        new = backing.transpose(original,STEP,device="cuda",model=drum_net,report=report)
        require(not report["fallbacks"],"新移调路径不可用")
        fp = CACHE/f"{i}.npz"
        np.savez(fp,dry=dry,hz=hz,old=same,new=new)
        record(CACHE/f"{i}.json",title=meta["title"],config=identity(i),
               sha256=digest(fp),backing=report,voice_error=err,weights=settings["stage"]["weights"])
        print(i,meta["title"],err,report.get("protection"),round(report["drums_relative_db"],2),flush=True)


if __name__=="__main__":
    prepare()
