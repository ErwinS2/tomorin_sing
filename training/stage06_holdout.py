"""Matched reconstruction of a held-out feature. Writes metrics, never weights or audio."""
import argparse
import numpy as np
import torch

from assets import digest
from cover import performance_infer, phrase_plan, stage06_infer
from cover.articulated import Switches, details, frame_phase
from cover.performance import Controls
from training import engine as e, phase4_render
from training.phase4_audit import HOLDOUT, HOLDOUT_SHA
from training.stage06_train import HOME, MODEL, read, atomic, SEED
from training.stage06_loss import periodicity, articulation
from training.verify_ballads import require


@torch.inference_mode()
def run(interim=False):
    torch.set_num_threads(1)
    receipt = HOME / ("最新断点.json" if interim else "训练完成.json")
    done = read(receipt)
    model = MODEL/"voice.pth"
    require(digest(model)==done["weights"] and digest(HOLDOUT)==HOLDOUT_SHA,
            "留出特征或独立权重不匹配")
    _,_,_,old,_ = phase4_render.check_models()
    d = performance_infer.load_trained(old,"cpu")[0]
    new = stage06_infer.load_trained(model,"cpu")[0]
    wave,hz,phone = e._read_clip(HOLDOUT)
    def tensor(x):
        return torch.as_tensor(x)[None]
    x = tensor(wave)[:,None]
    f0 = tensor(hz)
    args = (tensor(phone), tensor(len(hz)), tensor(e.quantize(hz)), f0, tensor(0))
    kwargs = dict(acoustic=tensor(e.acoustic_features(wave,e.SR,hz)),
                  cues=tensor(phrase_plan.plan(hz,vibrato=0.)[1]),
                  controls=Controls(vibrato=0.), noise_scale=.66666)
    extra = dict(initial=frame_phase(f0), detail=details(x,f0), switch=Switches())
    ref = periodicity(x,f0)
    mask = f0[:,None]>0
    takes=[]
    for seed in (SEED,SEED+1,SEED+2):
        for key in ("D","E"):
            torch.random.default_generator.manual_seed(seed)
            y = (d.infer(*args,**kwargs) if key=="D" else new.perform(*args,**kwargs,**extra))[0]
            require(y.shape==x.shape and torch.isfinite(y).all() and y.std()>.001,"留出回唱失效")
            y=y*(x.square().mean()/y.square().mean()).sqrt()
            scores=dict(zip(("attack","slope","burst","mask"),map(float,articulation(y,x,f0)),strict=True))
            period_mae=(periodicity(y,f0)-ref).abs()[mask].mean()
            takes.append(dict(key=key,seed=seed,period_mae=float(period_mae),**scores))
    means={key:{name:float(np.mean([r[name] for r in takes if r["key"]==key]))
                for name in ("attack","slope","burst","period_mae")} for key in ("D","E")}
    require(digest(model)==done["weights"] and done==read(receipt),"训练断点已更新")
    result=dict(epoch=done["epoch"],steps=done["steps"],weights=done["weights"],
                previous=digest(old),feature=HOLDOUT_SHA,rows=takes,means=means,
                note="同一留出片段，三个随机种子，按原调回唱。无检索、移调、额外颤音或后处理。")
    atomic(HOME/("留出复核-%02d.json" % done["epoch"]),result)
    print(done["epoch"],means)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--interim",action="store_true")
    run(parser.parse_args().interim)
