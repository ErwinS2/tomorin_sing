"""Frame-aligned 320 ms training crops, with optional emphasis on sustained C5+."""
from __future__ import annotations

import torch

MIX = .30
MIN_RUN = 12  # 120 ms at the 100 Hz analysis rate.
KEYS = ("windows", "c5_frames", "uniform_c5_frames", "eligible", "changed")


def resolve_policy(requested, resume=None):
    """A fresh branch is uniform unless requested. Old checkpoints were uniform."""
    saved = resume.get("segment_policy", "uniform") if resume is not None else "uniform"
    policy = saved if requested is None else requested
    if policy not in ("uniform", "high", "coverage"):
        raise ValueError("RVC_SEGMENT_POLICY 必须为 uniform、high 或 coverage")
    if resume is not None and policy != saved:
        raise ValueError("续训须沿用断点的窗口策略，切换请用 initialize_from 新建分支")
    return policy


def choose(draw, starts, preferred):
    """One draw per row. Use its within-bin fraction for the 30% mixture.

    For continuous U, floor(U*N) and frac(U*N) are independent and uniform
    on the legal starts and [0,1) respectively. Preserve the original integer
    for about 70% of draws, and always when every or no start is preferred.
    """
    scaled = draw * starts
    original = scaled.long()
    fraction = scaled - original
    legal = torch.arange(preferred.size(1), device=starts.device)[None] < starts[:, None]
    ranks = (preferred & legal).cumsum(1)
    count = ranks[:, -1]
    use = (fraction < MIX) & (count > 0) & (count < starts)
    rank = torch.minimum((fraction * (count / MIX)).long(), count - 1)
    replacement = (ranks <= rank[:, None]).sum(1)
    return torch.where(use, replacement, original), original


class SegmentBatch:
    """Masks computed on the exact cropped inputs, never the generated waveform."""

    @torch.no_grad()
    def __init__(self, wave, f0, size, hop):
        # The engine batches equal-length crops without right padding.
        level = wave.view(wave.size(0), f0.size(1), hop).square().mean(2).sqrt()
        reference = torch.quantile(level, .97, dim=1, keepdim=True)
        # Match prepare.assess for the logged C5+ duration. For preferential
        # selection require a stronger sustained tone (within 12 dB of P97).
        self.high = (f0 >= 523.25) & (f0 <= 1000) & (level > reference * .068)
        strong = self.high & (level >= (.25 * reference).clamp_min(.001))
        sustained = strong.unfold(1, MIN_RUN, 1).all(2)
        self.preferred = sustained.unfold(1, size - MIN_RUN + 1, 1).any(2)
        self.size = size
        self.original = None

    def select(self, draw, starts):
        ids, self.original = choose(draw, starts, self.preferred)
        return ids

    @torch.no_grad()
    def counts(self, ids):
        reference = ids if self.original is None else self.original
        windows = self.high.unfold(1, self.size, 1)

        def frames(index):
            return windows.gather(1, index[:, None, None].expand(-1, 1, self.size)).sum()

        actual = frames(ids)
        baseline = actual if self.original is None else frames(reference)
        return torch.stack((ids.new_full((), ids.numel()), actual, baseline,
                            self.preferred.any(dim=1).sum(), (ids != reference).sum()))


class Coverage:
    """Collect all observed counts with one device-to-host transfer per epoch."""
    def __init__(self, policy, previous=None):
        self.policy = policy
        self.previous = previous or {}
        self.totals = None

    def add(self, batch, ids):
        new = batch.counts(ids)
        self.totals = new if self.totals is None else self.totals + new

    def state(self):
        counts = self.totals.tolist() if self.totals is not None else [0] * len(KEYS)
        return {k: self.previous.get(k, 0) + n for k, n in zip(KEYS, counts)}


def preview(epochs=14, seed=2026):
    """Replay only the sampler, using a separate CPU stream. Never updates a model."""
    import random
    from assets import ROOT
    from train import require_features
    from training import engine
    data = ROOT / "训练记录" / "纯净微调" / "特征"
    require_features(data)
    paths = sorted((data / "train").glob("*.npz"))
    cache = engine._ClipCache(256)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    coverage = Coverage("high")
    steps = 0
    for epoch in range(epochs):
        order = paths.copy()
        random.Random(seed + epoch).shuffle(order)
        for i in range(0, len(order), 2):
            batch = engine._batch(order[i:i+2], torch.device("cpu"), random.Random(seed + steps), cache)
            segments = SegmentBatch(batch[0], batch[1], engine.SEGMENT, engine.HOP)
            draw = torch.rand([len(batch[0])], generator=rng)
            ids = segments.select(draw, batch[4] - engine.SEGMENT + 1)
            coverage.add(segments, ids)
            steps += 1
    return dict(seed=seed, epochs=epochs, steps=steps, **coverage.state())


if __name__ == "__main__":
    torch.set_num_threads(2)
    print("纯净微调 CPU 抽样模拟（未运行网络）", preview())
