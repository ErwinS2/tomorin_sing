"""Record the 10 ms frames used for decoder losses across epochs."""
from __future__ import annotations
import numpy as np
import torch


class WindowHistory:
    """Keep one fifth of draws uniform. For the rest, prefer least-seen spans.

    Keep the outer crop and the generator's RNG stream unchanged. The shadow
    mask records the exact uniform alternative for each draw on these crops.
    """
    def __init__(self, size, state=None):
        self.size = size
        self.rows = {} if state is None else {
            k: v.numpy().copy() for k, v in state.items()
        }

    def start_batch(self):
        self.batch = []

    def register(self, path, length, start, frames):
        if path.name not in self.rows:
            self.rows[path.name] = np.zeros((2, length), dtype=np.int32)
        row = self.rows[path.name]
        if row.shape != (2, length) or not 0 <= start <= length - frames or frames < self.size:
            raise ValueError("训练随机裁剪超出原片段")
        self.batch.append((row, start, frames))

    def select(self, draws, starts):
        ids = []
        originals = []
        for (row, offset, length), u, n in zip(self.batch, draws.tolist(), starts.tolist(), strict=True):
            if n != length - self.size + 1:
                raise ValueError("训练帧坐标不一致")
            # Same uniform choice as RVC, including float32 rounding.
            scaled = float(np.float32(u * n))
            old = min(int(scaled), n-1)
            new = old
            frac = scaled - old
            if frac >= .2:
                frame_hits = row[0, offset:offset+length]
                costs = np.convolve(frame_hits, np.ones(self.size, np.int32), 'valid')
                options = np.flatnonzero(costs == costs.min())
                # If there is no preference retain the original uniform draw.
                if len(options) < n:
                    new = int(options[min(int((frac-.2)/.8*len(options)),len(options)-1)])
            for track, pos in enumerate((new,old)):
                row[track, offset+pos:offset+pos+self.size] += 1
            ids.append(new)
            originals.append(old)
        self.originals = starts.new_tensor(originals)
        return starts.new_tensor(ids)

    def state(self):
        return {name:torch.from_numpy(row) for name,row in self.rows.items()}

    def summary(self):
        actual, shadow = np.concatenate(list(self.rows.values()), axis=1)
        return dict(clips=len(self.rows), frames=len(actual), draws=int(actual.sum())//self.size,
                    covered=int((actual>0).sum()), uniform=int((shadow>0).sum()))
