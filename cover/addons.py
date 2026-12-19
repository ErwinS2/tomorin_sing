"""Small independently trained RVC add-ons. The 768-D index stays unchanged."""
from types import SimpleNamespace

import torch
from torch import nn

from cover.layer_mix import LayerMix
from cover.source_split import SplitSource


class RetrievalCorrection(nn.Module):
    """Learn a bounded low-rank correction on blended features, without a clean input."""
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20264)
            self.layers = nn.Sequential(nn.Linear(768, 16, bias=False), nn.Tanh(),
                                        nn.Linear(16, 768, bias=False))
            nn.init.zeros_(self.layers[-1].weight)

    def forward(self, blended):
        # Cap each change to 15% of the post-retrieval frame norm.
        rms = blended.square().mean(-1, keepdim=True).sqrt()
        x = blended / rms.clamp_min(1e-6)
        return blended + .15 * rms * torch.tanh(self.layers(x))


class MultiLayerHubert:
    """Pack three aligned HuBERT states for the shared per-song feature cache."""
    def __init__(self, hubert):
        self.hubert = hubert

    def __call__(self, audio):
        out = self.hubert(audio, output_hidden_states=True)
        if len(out.hidden_states) != 13:
            raise ValueError("需要 12 层 HuBERT")
        packed = torch.cat((out.last_hidden_state, out.hidden_states[6], out.hidden_states[9]), -1)
        return SimpleNamespace(last_hidden_state=packed)


class FeaturePath:
    """Only the original final layer is used for nearest-neighbor search."""
    def __init__(self, index, adapter=None):
        self.index, self.adapter = index, adapter

    def blend(self, packed, f0, rate):
        if packed.shape[-1] != 2304 or rate != .52:
            raise ValueError("第二组实验要求三层 HuBERT 与 52% 检索")
        last, six, nine = packed.split(768, -1)
        matched = self.index.blend(last.contiguous(), f0, rate)
        if isinstance(self.adapter, LayerMix):
            return self.adapter(matched, six, nine)
        if isinstance(self.adapter, RetrievalCorrection):
            return self.adapter(matched)
        if self.adapter is not None:
            raise ValueError("未知的内容分支")
        return matched


def source_gate(net):
    if isinstance(net.dec.m_source, SplitSource):
        raise ValueError("已安装声源门控")
    net.dec.m_source = SplitSource(net.dec.m_source)
    return net.dec.m_source.gate


def consistency_loss(student, teacher):
    """Per-frame KL from the clean teacher prior to the retrieved student prior."""
    mu, log_std, mask = student
    target, log_target, _ = teacher
    relative = log_target - log_std
    loss = .5*(torch.expm1(2*relative)-2*relative +
               (target-mu).square()*torch.exp(-2*log_std))
    return (loss*mask).sum()/mask.sum()
