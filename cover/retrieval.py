"""Optional RVC v2 retrieval ablations. Input features step at 20 ms, pitch at 10 ms."""
from __future__ import annotations

import numpy as np
import torch

from assets import digest
from .voice import Retrieval

MODES = ("base", "pitch", "adaptive", "smooth")
LABELS = dict(zip(MODES, ("原版检索", "音高重排", "加自适应", "再加连续性")))
# Rerank by a bounded penalty in log squared-L2 units. A poor pitch match
# may never compensate for a grossly wrong phoneme. Keep the same final k.
CANDIDATES, K = 32, 8


def rerank(d, ids, hz, ref_hz):
    """Treat missing F0 separately. Unvoiced queries keep the old top eight."""
    d = np.maximum(d, 1e-5)
    valid = ids >= 0
    ref = ref_hz[np.maximum(ids, 0)]
    semitones = 12 * np.abs(np.log2(np.maximum(ref, 1) / np.maximum(hz[:, None], 1)))
    mismatch = np.where(ref > 0, semitones**2 / (semitones**2 + 25.), 1.)
    penalty = .32 * np.where(hz[:, None] > 0, mismatch, 0.)
    cost = np.where(valid, d * np.exp(penalty), np.inf)
    sel = np.argsort(cost, axis=1, kind="stable")[:, :K]
    ranked = np.take_along_axis(ids, sel, axis=1)
    scores = np.take_along_axis(cost, sel, axis=1)
    w = np.square(1 / scores)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-20)
    return ranked, w


def confidence(dist, ids, scale):
    """Absolute mismatch relative to leave-one-clip-out reference distances."""
    neighbors = ids[:, :K]
    typical = np.median(scale[np.maximum(neighbors, 0)], axis=1)
    ratio = np.median(dist[:, :K], axis=1) / np.maximum(typical, 1e-5)
    # Preserve full rate around in-domain matches, then decay continuously.
    excess = np.clip(ratio - .95, 0, 8)
    return np.where(neighbors[:, 0] >= 0, 1 / (1 + 1.8 * excess**2), 0).astype("f")


def continuous(delta, query, hz, scales):
    """Filter only the retrieval displacement. No smearing across unvoiced edges."""
    if len(query) < 2:
        return delta
    gap = np.diff(query, axis=0)
    change = np.einsum("ij,ij->i", gap, gap) / np.maximum(1e-5, np.minimum(scales[1:], scales[:-1]))
    jump = 12 * np.abs(np.diff(np.log2(np.maximum(hz, 1))))
    gate = np.exp(-2.5 * change - (jump / 2.5)**2)
    gate *= (hz[:-1] > 0) & (hz[1:] > 0)
    # Flow along an edge is symmetric and bounded (<= .24 per neighbor).
    flux = (.24 * gate[:, None]) * np.diff(delta, axis=0)
    out = delta.copy()
    out[:-1] += flux
    out[1:] -= flux
    return out


class GuidedRetrieval:
    def __init__(self, source, bank, mode):
        if mode not in MODES[1:]:
            raise ValueError("未知实验检索方式")
        self.source, self.bank, self.mode = source, bank, mode
        self.stats = []

    def blend(self, features, f0, rate):
        if not rate:
            return features
        query = np.ascontiguousarray(features[0].detach().cpu().numpy(), dtype="f")
        hz = np.asarray(f0[::2][:len(query)], dtype="f")
        if hz.shape != (len(query),) or not np.isfinite(hz).all() or not 0 <= rate <= 1:
            raise ValueError("F0、检索率或特征长度异常")
        dist, ids = self.source.idx.search(query, CANDIDATES)
        chosen, weights = rerank(dist, ids, hz, self.bank["f0"])
        matched = np.einsum("nk,nkd->nd", weights, self.source.vectors[np.maximum(chosen, 0)])
        voiced = hz > 0
        strength = np.where(voiced, rate, rate * .28).astype("f")
        strength *= ids[:, 0] >= 0
        displacement = matched - query
        if self.mode in ("adaptive", "smooth"):
            trust = confidence(dist, ids, self.bank["scale"])
            strength[voiced] *= trust[voiced]
        if self.mode == "smooth":
            scales = self.bank["scale"][np.maximum(ids[:, 0], 0)]
            # Smooth before applying trust so even isolated outliers retain their
            # fallback. Limit a neighbor's influence when it has little support.
            smoothed = continuous(displacement, query, hz, scales * trust)
            displacement = smoothed
        self.stats.append(dict(voiced=int(voiced.sum()),
                               changed_first=int(((chosen[:, 0] != ids[:, 0]) & voiced).sum()),
                               sum_rate=float(strength[voiced].sum())))
        out = query + displacement * strength[:, None]
        return torch.from_numpy(out).to(features).unsqueeze(0)


def variants(index):
    from training.retrieval_bank import load_bank
    source = Retrieval(index)
    bank = load_bank(index_sha256=digest(index), size=source.idx.ntotal)
    return {"base": source, **{m: GuidedRetrieval(source, bank, m) for m in MODES[1:]}}


def experiment(index, mode):
    if mode not in MODES[1:] or index is None:
        raise ValueError("实验检索需要纯净微调索引")
    return variants(index)[mode]
