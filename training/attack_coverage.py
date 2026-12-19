"""Reconstruct waveform loss windows from the frozen phase 4 hit counts, CPU only."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1")

import numpy as np

from assets import ROOT, digest
from training.longrun import atomic


HOME = ROOT / "训练记录" / "架构05-声源与乐句" / "独立重训"
LABELS = ROOT / "训练素材" / "发声分类" / "分类结果.json"
OUT = ROOT / "训练记录" / "架构06-咬字与声源" / "覆盖诊断.json"


def read(path):
    return json.loads(path.read_text("utf8"))


def recover_starts(counts, size, draws):
    """Invert c[t]-c[t-1] = starts[t]-starts[t-size], retaining repeated starts."""
    c = np.asarray(counts)
    if (c.ndim != 1 or not 0 < size <= len(c) or draws <= 0 or c.dtype.kind not in "iu"
            or np.any(c < 0) or np.any(c > draws)):
        raise ValueError("窗口长度、次数或帧计数无效")
    m = np.diff(c.astype(np.int64), prepend=0)
    for i in range(size, len(c)):
        m[i] += m[i - size]
    bins = len(c) - size + 1
    if np.any(m < 0) or m.sum() != draws or np.any(m[bins:]):
        raise ValueError("计数无法还原为规定次数的完整窗口")
    starts = np.repeat(np.arange(bins), m[:bins])
    # Rebuild from the actual start list, including both clip boundaries.
    rebuilt = np.convolve(np.bincount(starts, minlength=bins), np.ones(size, dtype=np.int64))
    if not np.array_equal(c, rebuilt):
        raise ValueError("还原窗口与断点逐帧计数不匹配")
    return starts


def hits(starts, size, a, b):
    """Count windows enclosing the entire half-open interval [a,b)."""
    return int(np.count_nonzero((starts <= a) & (b <= starts + size)))


def summary(events, size, trim=0):
    valid = [r for r in events if 0 < r["frames"] - 2*trim <= size]
    def stats(key):
        counts = [r[key] for r in valid]
        return dict(covered=sum(n > 0 for n in counts), twice_or_more=sum(n >= 2 for n in counts),
                    hits=sum(counts), missed=[r["id"] for r in valid if not r[key]])
    return dict(eligible=len(valid), actual=stats(f"actual_{trim}"), uniform=stats(f"uniform_{trim}"))


def measure(rows, history, size, draws):
    """Each spot is one event. Neither a frame union nor two partial hits count as a whole event."""
    windows, by_label = {}, defaultdict(list)
    total = dict(clips=len(history), frames=0, draws=draws*len(history), covered=0, uniform=0)
    if (len(rows) != len(history) or {Path(r["path"]).name for r in rows} != history.keys()
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError("训练标注与采样片段不对应")
    for row in rows:
        name = Path(row["path"]).name
        n = round(row["duration"] * 100)
        c = np.asarray(history[name])
        if c.shape != (2, n):
            raise ValueError(f"断点采样长度不符 {name}")
        actual, uniform = (recover_starts(track, size, draws) for track in c)
        total["frames"] += n
        total["covered"] += int(np.count_nonzero(c[0]))
        total["uniform"] += int(np.count_nonzero(c[1]))
        windows[row["id"]] = dict(clip=name, frames=n, actual=actual.tolist(), uniform=uniform.tolist())
        for spot in row["spots"]:
            a, b = round(100 * spot["start"]), round(100 * spot["end"])
            if not 0 <= a < b <= n:
                raise ValueError(f"标注超出片段 {name}")
            result = dict(id=row["id"], start=a, end=b, frames=b-a)
            for trim in (0, 5):
                for key, starts in (("actual", actual), ("uniform", uniform)):
                    result[f"{key}_{trim}"] = (hits(starts, size, a+trim, b-trim)
                                                if 0 < b-a-2*trim <= size else None)
            by_label[spot["label"]].append(result)
    labels = {key: dict(total=len(items), frames=sum(x["frames"] for x in items),
                        whole=summary(items, size), trim_50ms=summary(items, size, 5), events=items)
              for key, items in sorted(by_label.items())}
    return dict(coverage=total, labels=labels, windows=windows)


def diagnose():
    import torch
    torch.set_num_threads(1)
    config, done, receipt = (HOME / name for name in ("训练配置.json", "训练完成.json", "权重验收.json"))
    checkpoint = HOME / "模型" / "resume.pt"
    cfg, end, audit = read(config), read(done), read(receipt)
    if not (audit["ok"] and digest(done) == audit["done_sha"]
            and digest(config) == audit["config_sha"] == end["config_sha"]
            and digest(checkpoint) == audit["checkpoint"] == end["checkpoint"]
            and digest(LABELS) == cfg["labels"] and cfg["signature"] == audit["signature"]
            and cfg["epochs"] == end["epoch"] == 20 and end["steps"] == 1100
            and cfg["segment"] == 80 and cfg["clips"] == 163):
        raise ValueError("标注、配置或断点与第四阶段权重验收不符")
    rows = [r for r in read(LABELS) if r["group"] == "train"]
    if len(rows) != cfg["clips"] or any(not r["id"].startswith("T") or r["status"] != "已入训"
                                       or r["duplicate_of"] for r in rows):
        raise ValueError("只接受原有 163 段训练标注")
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if (state["config_sha"], state["epoch"], state["steps"]) != (end["config_sha"], 20, 1100):
        raise ValueError("断点信息与训练记录不一致")
    result = measure(rows, state["history"], cfg["segment"], state["epoch"])
    if not result["coverage"] == end["coverage"] == audit["coverage"]:
        raise ValueError("还原后的覆盖率与验收记录不符")
    source = dict(checkpoint=end["checkpoint"], config=end["config_sha"], labels=cfg["labels"],
                  signature=cfg["signature"], epoch=end["epoch"], steps=end["steps"])
    return dict(source=source, frame_ms=10, window_frames=cfg["segment"], notes=[
        "仅统计解码波形损失窗口。全片发声状态监督仍覆盖片内有效帧。",
        "每个标注单独计数，起止帧左闭右开。一次完整命中要求同一个窗口包含整个标注。",
        "whole 使用原始区间，trim_50ms 将左右各缩短 5 帧。两组分别统计长度在 1 至 80 帧的区间。",
        "actual 和 uniform 分别对应实际取段和同随机数下的均匀取段。后者只模拟窗口，没有另训模型。",
        "事件后缀 0 与 5 是每端缩短的帧数，null 表示该区间不适用。窗口起点保留重复次数，无法还原轮次顺序。",
    ], **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="复算并核对已有诊断，不写文件")
    args = parser.parse_args(argv)
    result = diagnose()
    if args.check:
        if read(OUT) != result:
            raise ValueError("现有诊断与复算结果不同")
    else:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        atomic(OUT, result)
    print(result["coverage"])
    for label in ("气实转换", "轻声转强", "带音高气声"):
        stats = result["labels"][label]
        print(label, stats["whole"], "两端各缩短 50 ms", stats["trim_50ms"])
    print("核对通过" if args.check else "已写入", OUT)


if __name__ == "__main__":
    main()
