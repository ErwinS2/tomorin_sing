"""Trainable residual mix of two HuBERT layers after last-layer retrieval."""

import torch
from torch import nn
from torch.nn import functional as F


class LayerMix(nn.Module):
    """Keep the original 768-D vectors intact at initialization, including scale."""

    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(2, 768))

    def forward(self, last, mid6, mid9):
        if (last.ndim != 3 or last.shape[-1] != 768 or
                mid6.shape != last.shape or mid9.shape != last.shape):
            raise ValueError("HuBERT 第 6、9、12 层的维度应一致且为 [B,T,768]")
        # Normalize independently per frame in float32, including for cached
        # float16 states. Never normalize across a changing inference window.
        # Each residual has norm <= 10% of last; the gate slope at zero is 1.
        gain = .1 * torch.tanh(10 * self.gates.float())
        residual = (gain[0] * F.normalize(mid6.float(), dim=-1)
                    + gain[1] * F.normalize(mid9.float(), dim=-1))
        scale = torch.linalg.vector_norm(last.float(), dim=-1, keepdim=True)
        return last + (scale * residual).to(last.dtype)
