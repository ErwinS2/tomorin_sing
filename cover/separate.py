"""Shared stereo FP32 overlap-add utilities for RoFormer inference."""
import numpy as np
import torch


def grid(length, size, overlap):
    step = size // overlap
    last = length + 2*(size//2) - size
    return list(range(0, last, step)) + [last]


def overlap_add(x, size, overlap, predict, update):
    edge = size // 2
    audio = np.pad(x, ((edge, edge), (0, 0)), mode="reflect")
    starts = grid(len(x), size, overlap)
    window = np.hanning(size).astype("f")[:, None]
    accum = np.zeros_like(audio)
    weight = np.zeros_like(audio[:, :1])
    for i, start in enumerate(starts):
        region = slice(start, start + size)
        chunk = predict(audio[region])
        if chunk.shape != (size, 2) or not np.isfinite(chunk).all():
            raise ValueError("分离模型输出无效。")
        accum[region] += chunk * window
        weight[region] += window
        update(i+1, len(starts))
    return accum[edge:edge+len(x)] / weight[edge:edge+len(x)]


@torch.inference_mode()
def predict_fp32(model, chunk, device):
    batch = torch.from_numpy(chunk.T.copy()).unsqueeze(0).to(device)
    return model(batch)[0].T.contiguous().cpu().numpy()
