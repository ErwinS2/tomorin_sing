"""Rebuild a trainable parent whose inference state exactly equals the archived 20."""
from __future__ import annotations

import json
from assets import digest
from training.recover20 import RESTORE, OLD, EXPECTED
from training.longrun import atomic

PARENT = RESTORE/"anchor.pt"
METADATA = RESTORE/"锚点.json"


def read(path):
    return json.loads(path.read_text("utf8"))


def restore_parameters(training, original):
    import torch
    keys = {k for k in training if not k.startswith("enc_q.")}
    if keys != original.keys() or not keys:
        raise ValueError("归档权重与重建网络结构不一致")
    delta = 0
    for k in sorted(keys):
        w = original[k]
        current = training[k]
        if w.shape != current.shape or w.dtype != torch.float16 or not torch.isfinite(w).all():
            raise ValueError(f"无效的 20 轮权重 {k}")
        if not torch.equal(current.half(), w):
            delta += 1
    if delta:
        for k in keys:
            training[k].copy_(original[k])
    if not all(torch.equal(training[k].half(), original[k]) for k in keys):
        raise ValueError("20 轮推理参数校准失败")
    return dict(verified_tensors=len(keys), different_before=delta, reset_optimizers=bool(delta))


def build():
    import torch
    from training.engine import CONFIG, _save, _signature
    torch.set_num_threads(4)
    archive = OLD/"模型"/"best.pth"
    report = read(RESTORE/"重建核对.json")
    if not report.get("done") or report["baseline"] != EXPECTED or digest(archive) != EXPECTED:
        raise ValueError("未通过联合精训 20 轮校验")
    if METADATA.exists():
        meta = read(METADATA)
        if (meta["checkpoint"] != digest(PARENT) or meta["baseline"] != EXPECTED
                or meta["replay"] != report["checkpoint"]):
            raise ValueError("重建锚点已变更")
        return meta
    source = RESTORE/"resume.pt"
    if report["checkpoint"] != digest(source):
        raise ValueError("重建断点摘要不符")
    cp = torch.load(source, map_location="cpu", weights_only=True)
    ref = torch.load(archive, map_location="cpu", weights_only=True)
    if (cp["epoch"], cp["offset"], cp["steps"], cp["batch_size"], cp["seed"]) != (20, 0, 1780, 2, 2026):
        raise ValueError("重建的训练步数有误")
    if (cp["signature"] != "b73f640d689082fcc37ec2ef58c362eeb7ab67ffa75e0c10719986721fd0fdd8"
            or cp["signature"] != _signature(sorted((OLD/"特征"/"train").glob("*.npz")))
            or ref["config"] != CONFIG):
        raise ValueError("重建训练集或配置不符")
    meta = dict(baseline=EXPECTED, replay=report["checkpoint"], epoch=20, steps=1780,
                training_only="重放的 enc_q、判别器与随机数状态",
                **restore_parameters(cp["g"], ref["weight"]))
    if meta["reset_optimizers"]:
        for opt in ("opt_g", "opt_d"):
            cp[opt]["state"] = {}
    cp["anchor"] = meta.copy()
    _save(PARENT, cp)
    del cp
    check = torch.load(PARENT, map_location="cpu", weights_only=True)
    if any(not torch.equal(check["g"][k].half(), w) for k,w in ref["weight"].items()):
        raise ValueError("落盘后推理权重不一致")
    meta.update(checkpoint=digest(PARENT))
    atomic(METADATA, meta)
    return meta


if __name__ == "__main__":
    print(build())
