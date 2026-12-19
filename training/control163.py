"""Comparable short fine-tune on the same 163 clips, same loss and sampling as retrain163."""
from __future__ import annotations

import argparse
import msvcrt
import os
import shutil
import time

from assets import digest
from train import require_features
import torch
from training import engine, thermal
from training.anchor20 import PARENT, METADATA
from training.longrun import atomic
from training.mandarin import yield_to_studio
from training.retrain163 import HOME, FEATURES, INDEX, read

CONTROL=HOME/"同集微调"
TRIALS=(2,4,6)


def keep_control(model, epoch, steps, offset, coverage):
    if offset or steps != 82*epoch or coverage["draws"] != epoch*163:
        raise ValueError("微调训练步数异常")
    target=CONTROL/f"voice-{epoch}.pth"
    tmp=target.with_suffix(".part")
    shutil.copyfile(model,tmp)
    tmp.replace(target)
    report=dict(epoch=epoch,steps=steps,model_sha256=digest(target),index_sha256=digest(INDEX),
                coverage=coverage, timestamp=time.time(), gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    atomic(CONTROL/f"轮次-{epoch}.json",report)
    print("已保留同集微调",target.name,report,flush=True)


def run(resume):
    os.environ.update(RVC_ENGINE_MODE="compat",RVC_THERMAL_GUARD="1",RVC_SEGMENT_POLICY="coverage")
    torch.set_num_threads(4)
    require_features(FEATURES)
    main=read(HOME/"训练配置.json")
    meta=read(METADATA)
    if (digest(PARENT)!=meta["checkpoint"] or meta["epoch"]!=20 or meta["steps"]!=1780 or
            main["audit"]!=digest(FEATURES/"audit.json") or main["index"]!=digest(INDEX) or
            any(digest(HOME.parents[1]/"training"/(k+".py"))!=v for k,v in main["code"].items())):
        raise ValueError("对照起点、数据或训练代码改变")
    cfg=dict(main,branch="同集微调",parent=digest(PARENT),candidates=list(TRIALS),
             epochs=TRIALS[-1],initial_lr=.00002,generator=None,discriminator=None)
    config=CONTROL/"训练配置.json"
    if config.exists() and read(config)!=cfg:
        raise ValueError("已有不同配置")
    atomic(config,cfg)
    yield_to_studio()
    thermal.pause_if_hot(block=True)
    now=time.time()
    print("同集微调开始",time.strftime("%Y-%m-%d %H:%M:%S"),cfg,flush=True)
    engine.train(FEATURES,CONTROL,None,None,epochs=cfg["epochs"],batch_size=cfg["batch"],
                 save_every=2,device="cuda",seed=cfg["seed"],resume=resume,
                 initialize_from=None if resume else PARENT,learning_rate=cfg["initial_lr"],
                 spectral_weight=cfg["spectral_weight"],on_save=keep_control)
    records=[read(CONTROL/f"轮次-{e}.json") for e in TRIALS]
    atomic(CONTROL/"训练完成.json",dict(start=now,finish=time.time(),resumed=resume,records=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    CONTROL.mkdir(exist_ok=True)
    with (HOME/"train.lock").open("a+b") as fh:
        fh.seek(0)
        msvcrt.locking(fh.fileno(),msvcrt.LK_NBLCK,1)
        run(args.resume)
