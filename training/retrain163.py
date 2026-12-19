"""New RVC v2 branch initialized from verified general weights, never an old singer."""
from __future__ import annotations

import argparse
import json
import msvcrt
import os
import shutil
import time

from assets import ROOT, digest, verified
from train import require_features
import torch
from training import engine, thermal
from training.longrun import atomic
from training.mandarin import yield_to_studio

HOME = ROOT / "训练记录" / "新训163"
FEATURES = HOME / "特征"
MODEL = HOME / "模型"
INDEX = MODEL / "voice.index"
TRIALS = (5, 10, 15, 20, 25, 30)


def read(p):
    return json.loads(p.read_text("utf8"))


def keep_model(model, epoch, steps, offset, coverage):
    if offset or steps != 82*epoch or coverage["draws"] != epoch*163:
        raise ValueError("步数或跨轮窗口记录异常")
    target = MODEL / f"voice-{epoch}.pth"
    tmp = target.with_suffix(".part")
    shutil.copyfile(model,tmp)
    tmp.replace(target)
    meta = dict(epoch=epoch,steps=steps,model_sha256=digest(target),index_sha256=digest(INDEX),
                coverage=coverage, timestamp=time.time(), gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    atomic(HOME/f"轮次-{epoch}.json",meta)
    print("已保留", target.name,meta,flush=True)


def run(resume=False):
    os.environ.update(RVC_ENGINE_MODE="compat",RVC_THERMAL_GUARD="1",RVC_SEGMENT_POLICY="coverage")
    torch.set_num_threads(4)
    require_features(FEATURES)
    if len(list((FEATURES/"train").glob("*.npz")))!=163:
        raise ValueError("需要完整的 163 段")
    g,d=[verified(f"pretrained_v2/f0{part}40k.pth") for part in ("G","D")]
    cfg = dict(branch="新训163", generator=digest(g), discriminator=digest(d), parent=None,
               epochs=TRIALS[-1], candidates=TRIALS, batch=2, seed=2026, initial_lr=.0001,
               audit=digest(FEATURES/"audit.json"),index=digest(INDEX),
               segment_policy="coverage",spectral_weight=1.,precision="FP32",
               code={k:digest(ROOT/"training"/(k+".py")) for k in ("engine","window_history","spectral","segments")})
    config=HOME/"训练配置.json"
    if config.exists():
        if read(config)!=json.loads(json.dumps(cfg)):
            raise ValueError("训练环境变化，需另立实验目录")
    else:
        atomic(config,cfg)
    yield_to_studio()
    thermal.pause_if_hot(block=True)
    now=time.time()
    print("新训开始",time.strftime("%Y-%m-%d %H:%M:%S"),cfg,flush=True)
    engine.train(FEATURES,MODEL,g,d,epochs=cfg["epochs"],batch_size=cfg["batch"],save_every=5,
                 device="cuda",seed=cfg["seed"],resume=resume,learning_rate=cfg["initial_lr"],
                 spectral_weight=cfg["spectral_weight"],on_save=keep_model)
    records = [read(HOME/f"轮次-{e}.json") for e in TRIALS]
    if any(r["model_sha256"]!=digest(MODEL/f"voice-{e}.pth") for e,r in zip(TRIALS,records,strict=True)):
        raise ValueError("轮次校验失败")
    atomic(HOME/"训练完成.json", dict(start=now,finish=time.time(),resumed=resume,records=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    with (HOME/"train.lock").open("a+b") as fh:
        fh.seek(0)
        msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
        run(args.resume)
