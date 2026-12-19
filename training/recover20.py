"""Replay the original training in isolation. Never change the archived experiment."""
import json
import os
import time
from train import ROOT, require_features
from assets import verified, digest
from training.longrun import atomic

OLD=ROOT/"训练记录"/"精训"
HERE=ROOT/"训练记录"/"纯净微调"
RESTORE=HERE/"重建20"
EXPECTED="6399a0ca33452dd1f73c136f87e02963da36d8f143efafca43502f1aafa424cd"


def main():
    import torch
    import msvcrt
    from training.engine import train
    from cover.voice import clean
    torch.set_num_threads(4)
    data=OLD/"特征"
    meta=json.loads((OLD/"状态.json").read_text("utf8"))
    require_features(data)
    if (digest(data/"audit.json")!=meta["audit"] or digest(data/"plan.json")!=meta["plan"]
            or meta["best"]!=20 or digest(OLD/"模型"/"best.pth")!=EXPECTED):
        raise ValueError("原始训练数据或权重校验失败")
    RESTORE.mkdir(parents=True,exist_ok=True)
    with (RESTORE/"replay.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        cp=RESTORE/"resume.pt"
        if (RESTORE/"锚点.json").exists():
            from training.anchor20 import build
            print("保留已经校准的 20 轮训练起点",build(),flush=True)
            return
        if (RESTORE/"重建核对.json").is_file():
            prior=json.loads((RESTORE/"重建核对.json").read_text("utf8"))
            if prior.get("done"):
                if not cp.is_file() or digest(cp)!=prior["checkpoint"]:
                    raise ValueError("重建断点不符，请先检查文件")
                print("已完成重建，请执行 python -m training.anchor20",flush=True)
                return
        record=dict(baseline=EXPECTED,started=time.time(),pid=os.getpid(),results=[])
        for e in (10,20):
            if cp.exists() and torch.load(cp,map_location="cpu",weights_only=True)["epoch"]>e:
                continue
            path=train(data,RESTORE,verified("pretrained_v2/f0G40k.pth"),
                       verified("pretrained_v2/f0D40k.pth"),device="cuda",batch_size=2,
                       save_every=5,epochs=e,resume=cp.exists(),seed=2026)
            clean()
            ref=json.loads((OLD/f"评估-{e}.json").read_text("utf8"))
            result=dict(epoch=e,sha256=digest(path),reference=ref["model_sha256"],
                        matches=digest(path)==ref["model_sha256"])
            print(result,flush=True)
            record["results"].append(result)
            atomic(RESTORE/"重建核对.json",record)
        record.update(checkpoint=digest(cp),done=time.time())
        atomic(RESTORE/"重建核对.json",record)


if __name__=="__main__":
    main()
