"""Load the high-register source shared by the full-range voice. Inference only."""
import json

import torch

from assets import ROOT, digest
from cover import high20
from training import train11 as base

HOME = ROOT / "训练记录/高音20"
MODELS = HOME / "模型"
EXPORT = (15,)


def _restore(weights, device):
    trunk = base.e.SynthesizerTrnMs768NSFsid(*base.pt.CONFIG, is_half=False)
    base.conditioner.attach(trunk, "pitch")
    base.silk.attach(trunk)
    del trunk.enc_q
    net = high20.attach(base.Voice11(trunk))
    net.load_state_dict(weights, strict=True)
    trunk.remove_weight_norm()
    net.bf16 = False
    return net.eval().requires_grad_(False).to(device)


def load(epoch, device="cpu"):
    if epoch not in EXPORT:
        raise ValueError("该轮未设置独立导出")
    cfg_file = HOME/"训练配置.json"
    cfg = json.loads(cfg_file.read_text("utf8"))
    meta = json.loads((HOME/f"候选{epoch}.json").read_text("utf8"))
    path = MODELS/f"voice-{epoch}.pth"
    steps = epoch * (cfg["draws"] // cfg["batch"])
    if (meta != dict(config_sha=digest(cfg_file), epoch=epoch, steps=steps,
                     weights=digest(path), index=cfg["index"])
            or cfg["version"] != high20.VERSION or cfg["factors"] != list(high20.FACTORS)
            or any(digest(ROOT/p) != sha for p, sha in cfg["hashes"].items() if p.startswith("cover/"))):
        raise ValueError("高音候选与训练快照不匹配")
    row = torch.load(path, weights_only=True, map_location="cpu")
    expected = dict(group="high20", epoch=epoch, steps=steps, version="v2", sr="40k", f0=1,
                    stage11_version=base.VERSION, config=base.pt.CONFIG,
                    performance_version=base.pt.VERSION, factors=list(base.FACTORS))
    if (any(row.get(k) != v for k,v in expected.items()) or base.conditioner.mode_from(row) != "pitch"
            or not all(torch.isfinite(x).all() for x in row["weight"].values())):
        raise ValueError("高音候选声码器参数无效")
    return _restore(row["weight"], device)
