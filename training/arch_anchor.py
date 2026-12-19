"""Rebuild a common trainable 163/20+2 anchor without touching archived runs."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
import torch

from assets import ROOT, digest
from train import require_features
from training import engine, thermal
from training.anchor20 import PARENT, restore_parameters
from training.longrun import atomic
from training.mandarin import yield_to_studio
from training.retrain163 import FEATURES, HOME, INDEX, MODEL, read


EXPERIMENT = ROOT / "训练记录" / "架构01-音高与能量"
SOURCE = MODEL / "control.pth"


def _publish_anchor(folder, expected):
    """Keep the replay for diagnosis, but expose only the calibrated inference file."""
    target = folder / "voice.pth"
    archived = folder / "重放校准前.pth"
    if target.is_file():
        if digest(target) == expected:
            return
        if archived.exists():
            raise ValueError("起点推理权重已变更")
        target.rename(archived)
    tmp = folder / "voice.pth.part"
    shutil.copyfile(SOURCE, tmp)
    if digest(tmp) != expected:
        raise ValueError("校准后的推理权重摘要不符")
    tmp.replace(target)


def verify_inputs():
    require_features(FEATURES)
    cfg = read(HOME / "同集微调" / "训练配置.json")
    files = sorted((FEATURES / "train").glob("*.npz"))
    if (len(files) != 163 or {p.name: digest(p) for p in files}
            != read(HOME / "数据核验.json")["feature_sha256"]):
        raise ValueError("163 段训练特征不一致")
    chosen = read(HOME / "选定.json")["models"]["tune"]
    if (chosen["epoch"] != 2 or digest(SOURCE) != chosen["sha256"]
            or digest(PARENT) != cfg["parent"] or digest(INDEX) != cfg["index"]
            or digest(FEATURES / "audit.json") != cfg["audit"]):
        raise ValueError("起点、权重或训练集记录不符")
    return dict(source=chosen["sha256"], index=cfg["index"], parent=cfg["parent"],
                signature=engine._signature(files))


def prepare(root: Path = EXPERIMENT):
    folder = root / "起点"
    folder.mkdir(parents=True, exist_ok=True)
    os.environ.update(RVC_ENGINE_MODE="compat", RVC_THERMAL_GUARD="1",
                      RVC_SEGMENT_POLICY="coverage")
    torch.set_num_threads(4)
    refs = verify_inputs()
    report = folder / "核对.json"
    path = folder / "resume.pt"
    if report.exists():
        if read(report)["checkpoint"] != digest(path) or read(report)["inputs"] != refs:
            raise ValueError("起点记录已变化")
        _publish_anchor(folder, refs["source"])
        return path
    if not path.exists():
        yield_to_studio()
        thermal.pause_if_hot(block=True)
        engine.train(FEATURES, folder, None, None, initialize_from=PARENT,
                     epochs=2, batch_size=2, save_every=2, device="cuda",
                     seed=2026, learning_rate=2e-5, spectral_weight=1.)
    cp = torch.load(path, map_location="cpu", weights_only=True)
    if (cp["epoch"], cp["offset"], cp["steps"], cp["signature"], cp["parent"]["sha256"]) != (
            2, 0, 164, refs["signature"], refs["parent"]):
        raise ValueError("重放断点异常")
    original = torch.load(SOURCE, map_location="cpu", weights_only=True)
    meta = restore_parameters(cp["g"], original["weight"])
    # Use the same fresh-optimizer protocol even on a bitwise-exact GPU replay.
    for key in ("opt_g", "opt_d"):
        cp[key]["state"] = {}
    meta["reset_optimizers"] = True
    engine._save(path, cp)
    del cp
    check = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if any(not torch.equal(check["g"][k].half(), w) for k, w in original["weight"].items()):
        raise ValueError("推理起点与选定模型不同")
    result = dict(inputs=refs, checkpoint=digest(path), **meta)
    _publish_anchor(folder, refs["source"])
    atomic(report, result)
    print("核对完成", result, flush=True)
    return path


if __name__ == "__main__":
    prepare()
