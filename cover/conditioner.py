"""Optional additive conditioning of the RVC prior, before its activation."""
import torch
from torch import nn

MODES = ("none", "pitch", "energy", "both")
VERSION = 1
LR_FACTOR = 10.


def _branch(size, hidden, seed):
    # Isolate initialization from crop selection and stochastic synthesis.
    # The same branch starts identically alone and in the combined network.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        layer = nn.Sequential(nn.Linear(size, 32, bias=False), nn.Tanh(),
                              nn.Linear(32, hidden, bias=False))
        nn.init.zeros_(layer[-1].weight)
    return layer


class AcousticResidual(nn.Module):
    def __init__(self, mode, hidden):
        super().__init__()
        if mode not in MODES[1:]:
            raise ValueError("未知声学条件")
        if mode in ("pitch", "both"):
            self.pitch = _branch(2, hidden, 20261)
        if mode in ("energy", "both"):
            self.energy = _branch(1, hidden, 20262)

    def forward(self, x, features):
        if features is None or features.shape != (*x.shape[:2], 3):
            raise ValueError("声学条件必须逐帧匹配内容特征")
        if hasattr(self, "pitch"):
            x = x + self.pitch(features[..., :2])
        if hasattr(self, "energy"):
            x = x + self.energy(features[..., 2:])
        return x


def attach(net, mode):
    if mode not in MODES or hasattr(net.enc_p, "acoustic"):
        raise ValueError("声学分支类型错误或重复装载")
    if mode != "none":
        net.enc_p.acoustic = AcousticResidual(mode, net.enc_p.hidden_channels)
        net.conditioning = mode


def mode_from(state):
    mode = state.get("conditioning", "none")
    if mode not in MODES or (mode != "none" and state.get("condition_version") != VERSION):
        raise ValueError("不兼容的声学条件权重")
    return mode


def metadata(net):
    mode = getattr(net, "conditioning", "none")
    return {} if mode == "none" else {"conditioning": mode, "condition_version": VERSION}
