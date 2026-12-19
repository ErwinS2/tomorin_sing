"""Event-aware waveform windows on the original 100 Hz grid. No extra training draws."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import json
import os
import random
from typing import NamedTuple

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")

import numpy as np
import torch
from scipy.signal import find_peaks

from training import attack_coverage as coverage
from training.window_history import WindowHistory


SIZE, EPOCHS = 80, 20
OUT = coverage.OUT.with_name("采样模拟.json")
LABELS = ("气实转换", "轻声转强", "实声转轻", "带音高气声", "低于 C4", "中低音浊音", "稳定浊音")
REGISTERS = ("<C4", "C4–330", "330–C5", "≥C5")


class Event(NamedTuple):
    label: str
    start: int
    end: int
    target: int


def attacks(wave, hz):
    """Candidate onsets, not phoneme labels. Include rises inside voiced phrases."""
    n = len(hz)
    if (hz.shape != (n,) or wave.shape != (400*n,) or n < SIZE or not np.isfinite(wave).all()
            or not np.isfinite(hz).all() or np.any(hz < 0)):
        raise ValueError("音频和基频未在同一 10 ms 网格上")
    voiced = hz > 0
    def event(t, name, pitch):
        band = int(np.searchsorted([261.63, 330., 523.25], np.median(pitch), side="right"))
        # Require the lead-in and following vowel together, with slightly more
        # repetition at the two less common ends of the vocal range.
        return Event(name + " " + REGISTERS[band], t-8, t+25, 3 if band in (0, 3) else 2)

    for t in np.flatnonzero(voiced & ~np.r_[False, voiced[:-1]]):
        t = int(t)
        if 8 <= t <= n-25 and not voiced[t-5:t].any() and voiced[t:t+10].all():
            yield event(t, "起声", hz[t:t+10])

    # Measure the original target at a 5 ms hop, not repeated HuBERT frames.
    # Reject near-silence and require a subsequent voiced nucleus. A broad
    # refractory interval avoids turning every burst into many training targets.
    frames = np.lib.stride_tricks.sliding_window_view(wave, 400)[::200]
    power = np.abs(np.fft.rfft(frames * np.hanning(400), axis=1))**2
    high = power[:, 40:140].sum(1)  # 4–14 kHz
    total = power.sum(1)
    ref = max(float(np.percentile(total, 95)), .01*float(total.max()))
    if ref <= 1e-8:
        return
    db = 10*np.log10(high/ref + 1e-10)
    rise = db - np.pad(db, (4, 0), mode="edge")[:-4]
    peaks, _ = find_peaks(np.where(db > -34, rise, 0.), height=7., distance=28)
    for t in np.unique((peaks+1)//2):
        t = int(t)
        pitch = hz[t:t+16]
        if 8 <= t <= n-25 and np.count_nonzero(pitch) >= 6:
            yield event(t, "高频起音", pitch[pitch > 0])


def _minimum(lo, hi, demand):
    """Optimal interval multicover. The rightmost feasible point also helps later intervals."""
    points = []
    for i in np.flatnonzero(demand > 0)[np.argsort(hi[demand > 0], kind="stable")]:
        need = int(demand[i]) - (len(points) - bisect_left(points, lo[i]))
        if need > 0:
            points.extend([int(hi[i])] * need)
    return points


class _Clip:
    def __init__(self, row, wave, hz):
        self.length = n = len(hz)
        self.events = list(attacks(wave, hz))
        for spot in row["spots"]:
            a, b = round(100*spot["start"]), round(100*spot["end"])
            if not 0 <= a < b <= n:
                raise ValueError("标注范围超出训练片段")
            key = spot["label"]
            if key in LABELS and b-a <= SIZE:
                self.events.append(Event(key, a, b, 1 if key in LABELS[-2:] else 2))
        # Each frame or complete event defines an inclusive range of legal
        # window starts. Count an event only when ONE window contains it all.
        self.lo = np.maximum(0, np.r_[np.arange(n)+1, [e.end for e in self.events]].astype(int)-SIZE)
        self.hi = np.minimum(n-SIZE, np.r_[np.arange(n), [e.start for e in self.events]].astype(int))
        self.target = np.r_[np.ones(n, int), [e.target for e in self.events]].astype(int)
        if len(_minimum(self.lo, self.hi, self.target)) > EPOCHS:
            raise ValueError("20 轮不足以实现整段及起音覆盖，请先复核候选时标")

    def choose(self, counts, offset, frames, old, frac):
        n = frames-SIZE+1
        used = int(counts.sum()) // SIZE
        starts = coverage.recover_starts(counts, SIZE, used) if used else np.empty(0, dtype=int)
        a, b = self.lo[self.length:], self.hi[self.length:]
        seen = np.searchsorted(starts, b, side="right") - np.searchsorted(starts, a)
        missing = self.target - np.r_[counts, seen]
        # Corpus.batch registers full clips. Respect a caller's shorter outer
        # crop as well, without counting inaccessible events as covered.
        lo, hi = np.maximum(0, self.lo-offset), np.minimum(n-1, self.hi-offset)
        missing[lo > hi] = 0
        if used < EPOCHS:
            reserve = _minimum(lo, hi, missing)
            if reserve and len(reserve) >= EPOCHS-used:
                return reserve[min(int(frac*len(reserve)), len(reserve)-1)]
        if frac < .20:
            return old
        costs = np.convolve(counts[offset:offset+frames], np.ones(SIZE, np.int32), "valid")
        candidates = np.arange(n)
        pending = np.flatnonzero(missing[self.length:] > 0) + self.length
        if len(pending) and frac < .55:
            # Prefer a window satisfying several underserved events without
            # giving a longer vowel or a louder sibilant more votes.
            votes = np.zeros(n+1, dtype=int)
            np.add.at(votes, lo[pending], 1)
            np.add.at(votes, hi[pending]+1, -1)
            score = np.cumsum(votes[:-1])
            candidates = np.flatnonzero(score == score.max())
            u = (frac-.20)/.35
        else:
            u = (frac-.55)/.45 if len(pending) else (frac-.20)/.80
        options = candidates[costs[candidates] == costs[candidates].min()]
        if len(options) == n:
            return old
        return int(options[min(int(u*len(options)), len(options)-1)])


class AttackSampler(WindowHistory):
    """WindowHistory-compatible selector with no private RNG or hidden epoch state."""
    def __init__(self, data, state=None):
        super().__init__(SIZE, state)
        self.clips = {}
        self.paths = set(data.files)
        if len({p.name for p in self.paths}) != len(data.files) or self.paths != data.rows.keys():
            raise ValueError("训练清单重复或标注缺失")
        for p in data.files:
            row = data.rows[p]
            if (row["group"] != "train" or row["status"] != "已入训" or row["duplicate_of"]
                    or not row["id"].startswith("T") or row["origin"] != "真人歌曲分轨"):
                raise ValueError("只允许已入训的 T 类真人片段")
            wave, hz, _ = data.clips.get(p)
            self.clips[p.name] = _Clip(row, wave, hz)
        for name, c in self.rows.items():
            if (name not in self.clips or c.shape != (2, self.clips[name].length)
                    or c.dtype != np.int32 or c[0].sum() != c[1].sum()):
                raise ValueError("历史采样记录与训练清单不一致")
            for track in c:
                if track.any():
                    coverage.recover_starts(track, SIZE, int(track.sum())//SIZE)

    def start_batch(self):
        super().start_batch()
        self.names = []

    def register(self, path, length, start, frames):
        if path not in self.paths or length != self.clips[path.name].length:
            raise ValueError("不认识的训练片段或时长不符")
        super().register(path, length, start, frames)
        self.names.append(path.name)

    def select(self, draws, starts):
        us, ns = draws.tolist(), starts.tolist()
        if (len(us) != len(self.batch) or len(ns) != len(self.batch)
                or any(not 0 <= u < 1 for u in us)
                or any(n != length-SIZE+1 for n, (_, _, length) in zip(ns, self.batch))):
            raise ValueError("训练批次、随机数或窗口时标异常")
        ids, originals = [], []
        for name, (row, offset, length), u, n in zip(self.names, self.batch, us, ns, strict=True):
            scaled = float(np.float32(u*n))
            old = min(int(scaled), n-1)
            new = self.clips[name].choose(row[0], offset, length, old, scaled-old)
            for track, pos in enumerate((new, old)):
                row[track, offset+pos:offset+pos+SIZE] += 1
            ids.append(new)
            originals.append(old)
        self.originals = starts.new_tensor(originals)
        return starts.new_tensor(ids)

    def state(self):
        return {k: torch.from_numpy(v.copy()) for k, v in self.rows.items()}


def summarize(sampler, history):
    events = defaultdict(list)
    unique = 0
    for name, clip in sampler.clips.items():
        starts = coverage.recover_starts(history.rows[name][0], SIZE, EPOCHS)
        unique += len(np.unique(starts))
        for event in clip.events:
            events[event.label].append((coverage.hits(starts, SIZE, event.start, event.end), event.target))
    labels = {key: dict(total=len(rows), covered=sum(n > 0 for n, _ in rows),
                        twice=sum(n >= 2 for n, _ in rows), target_met=sum(n >= t for n, t in rows),
                        hits=sum(n for n, _ in rows)) for key, rows in sorted(events.items())}
    return dict(**history.summary(), distinct_starts=unique, events=labels)


def simulate():
    from training import performance_train as pt
    from training.phase4_train import SEED, BATCH
    torch.set_num_threads(1)
    archive = coverage.read(coverage.OUT)
    data = pt.Corpus(cache=False)
    if (archive["source"]["labels"] != data.label_sha or archive["source"]["signature"] != pt.FROZEN
            or archive["window_frames"] != SIZE or archive["source"]["epoch"] != EPOCHS):
        raise ValueError("历史窗口诊断与当前训练清单不一致")
    before, after = WindowHistory(SIZE), AttackSampler(data)
    # Reproduce CPU initialization draws only. No forward pass, optimizer,
    # training, context extraction or GPU session is needed.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        models = pt.build("cpu")
        del models
        for epoch in range(EPOCHS):
            order = data.files.copy()
            random.Random(SEED+epoch).shuffle(order)
            for i in range(0, len(order), BATCH):
                batch = order[i:i+BATCH]
                ns = [after.clips[p.name].length for p in batch]
                draws = torch.rand(len(batch))
                for history in (before, after):
                    history.start_batch()
                    for p, n in zip(batch, ns, strict=True):
                        history.register(p, n, 0, n)
                    history.select(draws, torch.tensor(ns)-SIZE+1)
                if not torch.equal(before.originals, after.originals):
                    raise ValueError("两组随机裁窗基准不一致")
    for row in archive["windows"].values():
        for counts, key in zip(before.rows[row["clip"]], ("actual", "uniform"), strict=True):
            if coverage.recover_starts(counts, SIZE, EPOCHS).tolist() != row[key]:
                raise ValueError("随机数流与原训练不一致")
    a, b = summarize(after, before), summarize(after, after)
    if (before.summary() != archive["coverage"] or b["covered"] != b["frames"]
            or any(r["target_met"] != r["total"] for r in b["events"].values())):
        raise ValueError("模拟覆盖未达到要求")
    return dict(seed=SEED, batch=BATCH, epochs=EPOCHS, source=archive["source"], replay_exact=True,
                window_frames=SIZE, previous=a, proposed=b, notes=[
                    "仅模拟同一组波形损失窗口，每段每轮一次。未训练权重，没有听感结论。",
                    "标注按完整包含计，超过 80 帧的标注不计。稳定浊音、中低音浊音至少一次，其余所列标注至少两次。",
                    "起声要求连续 50 ms 无音高后持续 100 ms 有音高。高频起音指 4–14 kHz 能量上升的候选。",
                    "两类起音按前 80 ms 至后 250 ms 同窗计算。低于 C4、C5 及以上至少三次，中间两段至少两次。",
                    "各类事件可能重叠。声学边界并非词或音素的人工标注。"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="将模拟报告写入架构06目录")
    args = parser.parse_args()
    result = simulate()
    if args.report:
        coverage.atomic(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
