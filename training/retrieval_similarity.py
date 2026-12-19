"""CPU-only, paired dry-vocal speaker check for the retrieval listening experiment."""
from __future__ import annotations

import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1")

import numpy as np
import soundfile as sf
import soxr

from assets import ROOT, digest
from training.longrun import atomic

WORK = ROOT / "训练记录" / "检索优化对照"
OUT = ROOT / "输出" / "检索优化对照"
ARMS = ("base", "pitch", "adaptive", "smooth")
NAMES = dict(zip(ARMS, ("原版检索", "音高重排", "加自适应", "再加连续性")))
GROUPS = {"常规": 20, "升八度": 7, "茜": 1}
REFERENCES = {
    "纯度核查/voxceleb_resnet34_LM.onnx": "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068",
    "纯度核查/embedding.npy": "ae4e672999c7d03f39e35e0081ddb238a2909479a0780ea229503fe04ee915f9",
    "纯度核查/目录.json": "12c7c9d566092b2d97386c9dfc5e6bb40213f27a1ef1683166055f3f90f78663",
    "精训/逐段白名单.json": "03a526f5250e712b610d3ab64546131c2324a4dbb22a7473eb5e62d69a385caf",
}


def speaker():
    for name, expected in REFERENCES.items():
        if digest(ROOT / "训练记录" / name) != expected:
            raise ValueError(f"声纹评估依赖发生变化，需先复核 {name}")
    from training.paired_check import make_speaker
    center, extract = make_speaker()
    return lambda y: float(center @ extract(y))


def classify(title):
    if title == "茜":
        return "茜"
    return "升八度" if title.endswith(" · 升八度") else "常规"


def measure(folder: Path, row, score):
    title = row["title"]
    expected = row["dry_hashes"]
    if (folder.name != f"{row['artist']} - {title}" or row["duration"] != 16
            or set(expected) != set(ARMS) or len(set(expected.values())) != 4):
        raise ValueError(f"干声目录、时长或四路校验值不符 {folder}")
    scores = {}
    for key in ARMS:
        path = folder / (key + ".wav")
        if digest(path) != expected[key]:
            raise ValueError(f"干声文件与原始记录不符 {path}")
        y, rate = sf.read(path, dtype="float32")
        if rate != 44100 or y.shape != (16 * 44100,) or not np.isfinite(y).all() or not y.any():
            raise ValueError(f"干声需为 16 秒 44.1 kHz 有效单声道 {path}")
        sim = score(soxr.resample(y, rate, 16000))
        if not -1.000001 <= sim <= 1.000001:
            raise ValueError(f"声纹余弦异常 {path}")
        scores[key] = sim
    return dict(title=title, artist=row["artist"], group=classify(title), start=row["start"],
                pitch=row["pitch"], dry_hashes=expected, scores=scores)


def summarize(rows, expected=GROUPS):
    """Matched bootstrap over whole songs, within each group only."""
    result = {}
    rng = np.random.default_rng(20261218)
    for group, count in expected.items():
        subset = [r for r in rows if r["group"] == group]
        if len(subset) != count or len({r["title"] for r in subset}) != count:
            raise ValueError(f"{group}应有 {count} 首不同曲目")
        means = {k: float(np.mean([r["scores"][k] for r in subset])) for k in ARMS}
        samples = rng.integers(count, size=(10000, count)) if count > 1 else None
        pairs = {}
        for left, right in (("pitch", "base"), ("adaptive", "pitch"), ("smooth", "adaptive"),
                            ("adaptive", "base"), ("smooth", "base")):
            delta = np.array([r["scores"][left] - r["scores"][right] for r in subset])
            ci = None if samples is None else np.percentile(delta[samples].mean(1), [2.5, 97.5]).tolist()
            pairs[left + "-" + right] = dict(mean=float(delta.mean()), ci=ci,
                higher=int((delta > 0).sum()), tied=int((delta == 0).sum()), lower=int((delta < 0).sum()))
        result[group] = dict(n=count, means=means, pairs=pairs)
    return result


def markdown(rows, groups):
    lines = ["# 检索四版的干声声纹对照", "",
             "建议先完成盲听，再查看本表。声纹余弦只衡量与参考录音在模型中的接近程度，"
             "不能判断咬字、颤音、自然度或个人偏好。", "",
             "沿用 WeSpeaker 和项目已审核的 173 条真人参考。先按来源求归一化中心，"
             "再将 17 个来源等权平均并归一化。每版使用同一段完整的 16 秒单声道干声，"
             "转为 16 kHz 后提取一个向量，不按生成结果挑选时间窗。"
             "每组按曲等权，日语验证曲独立统计。", "",
             "| 组别 | 曲数 | 原版检索 | 音高重排 | 加自适应 | 再加连续性 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, g in groups.items():
        lines.append(f"| {name} | {g['n']} | " +
                     " | ".join(f"{g['means'][key]:.5f}" for key in ARMS) + " |")
    lines += ["", "## 同曲配对差", "",
              "按表内顺序计算两个版本的差，正值表示前者更接近声纹参考。"
              "区间来自 10,000 次按曲有放回重采样，单曲不估计区间。"
              "各曲仅测一个片段，区间仅作描述。", "",
              "| 组别 | 版本差 | 均差 | 95% 区间 | 高 / 平 / 低 |", "|---|---|---:|---|---:|"]
    for name, g in groups.items():
        for key, pair in g["pairs"].items():
            a, b = key.split("-")
            ci = pair["ci"]
            interval = "单曲" if ci is None else f"[{ci[0]:+.5f}, {ci[1]:+.5f}]"
            lines.append(f"| {name} | {NAMES[a]} − {NAMES[b]} | {pair['mean']:+.5f} | {interval} | "
                         f"{pair['higher']} / {pair['tied']} / {pair['lower']} |")
    lines += ["", "## 逐曲记录", "",
              "| 组别 | 曲目 | 原版检索 | 音高重排 | 加自适应 | 再加连续性 |",
              "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['title']} | " +
                     " | ".join(f"{r['scores'][key]:.5f}" for key in ARMS) + " |")
    lines += ["", "参考片段与训练数据可能重合，声纹相似度也会受到音高、语言、弱声、"
              "静音和分离残留的影响。结果只用于检查同一乐句更换检索方式后的变化，不能证明歌手身份。", ""]
    return "\n".join(lines)


def main():
    expected = {k:v for k,v in GROUPS.items() if k != "升八度"}
    records = [p for p in sorted(OUT.glob("*/对照.json")) if not p.parent.name.endswith(" · 升八度")]
    if len(records) != sum(expected.values()):
        raise ValueError("请在升 5 与原调验证组四版全部生成并验收后运行")
    score = speaker()
    rows = []
    for record in records:
        row = json.loads(record.read_text("utf8"))
        rows.append(measure(WORK / "干声" / record.parent.name, row, score))
        print(len(rows), "/", len(records), row["title"], flush=True)
    groups = summarize(rows, expected)
    atomic(WORK / "保留声纹对照.json", dict(references=REFERENCES, groups=groups, rows=rows))
    (WORK / "保留声纹对照.md").write_text(markdown(rows, groups), "utf8")
    for name, g in groups.items():
        print(name, g["means"], flush=True)


if __name__ == "__main__":
    main()
