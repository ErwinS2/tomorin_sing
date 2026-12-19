"""Produce the paired, per-repertoire checks after retrieval_compare completes."""
from __future__ import annotations

import numpy as np
from training.retrieval_bank import BANK
from training.retrieval_similarity import GROUPS, classify, NAMES
from training.verify_ballads import SCOPES, read, require, summarize, paired_text

WORK = BANK.parent
KEYS = tuple(NAMES)
PAIRS = (("音高重排减原版", "pitch", "base"), ("加入自适应", "adaptive", "pitch"),
         ("再加入连续性", "smooth", "adaptive"), ("完整方案减原版", "smooth", "base"))


def describe(rows):
    require(len(rows) == 28 and len(set(r["title"] for r in rows)) == 28, "缺少四路试听")
    require(len({r["source"] for r in rows}) == 23, "音源数量不符")
    spread = max(r["checks"]["spread_lu"] for r in rows)
    peak = max(r["checks"]["peak_dbtp"] for r in rows)
    data = [chunk for r in rows for chunk in r["retrieval"]["adaptive"]]
    n = sum(m["voiced"] for m in data)
    changed = sum(m["changed_first"] for m in data) / n
    strength = sum(m["sum_rate"] for m in data) / n
    lines = [
        "# 检索盲听的客观对照", "",
        "每段取 24 秒上下文的中间 16 秒。20 首慢情歌维持原实验的 +5 半音，"
        "7 首固定模型直升八度，其中 5 首也在慢情歌组。开发曲《茜》保持原调。"
        "共 23 首歌、28 组、112 个混音文件和 112 个对应干声。", "",
        "统一使用 RVC v2 纯净微调 20+2 权重、同一 139 段真人净索引、"
        "索引率 52%、相同导唱与基频、随机种子 2026、混响 8%。"
        "7 组升八度和 20 组慢情歌原版的 Praat 结果已逐项对照历史记录。"
        f"各组最大响度差 {spread:.6f} LU，最高真峰值 {peak:.2f} dBTP。", "",
        "四版逐步叠加。音高重排先按内容取 32 个候选，按送入合成器的基频调整距离，"
        "取前 8 个。自适应以目标库中跨片段近邻的距离为参照，对匹配弱的有声帧降低检索量。"
        "连续性只平滑有声帧的检索修正量，遇到音高或内容突变时减弱。", "",
        f"按实际处理的有基频帧统计，首选近邻改变 {changed:.1%}，平均检索强度从 52% 变为 {strength:.1%}。"
        "此处含推理上下文、补边与重叠，不能当作有效演唱时长。", "",
        "## 分组比较", "",
        "用 Praat 在同一导唱掩码上计算干声音高与目标相差不超过 50 音分的帧占比，"
        "未检出计作未命中。各曲等权，C5 及以上指标仅纳入该音区至少 0.5 秒的段落。"
        "95% 区间按曲成对重抽样 10,000 次，单位为百分点。高、平、低均相对原版。", "",
        "| 组别 | 音区 | 段数 | 原版 % | 音高重排 % | 加自适应 % | 再加连续性 % | 完整方案减原版 · 区间 · 高/平/低 |",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    steps = []
    for group, expected in GROUPS.items():
        subset = [r for r in rows if classify(r["title"]) == group]
        require(len(subset) == expected, "盲听分组不完整")
        scores = summarize(subset, KEYS, PAIRS)
        for scope, label in SCOPES.items():
            stats = scores[scope]
            if not stats["n"]:
                continue
            line = " | ".join(f"{stats['means'][k]:.2f}" for k in KEYS)
            effect = paired_text(stats["pairs"]["smooth", "base"])
            lines.append(f"| {group} | {label} | {stats['n']} | {line} | {effect} |")
            if scope == "all":
                for desc, a, b in PAIRS[:-1]:
                    steps.append(f"| {group} | {desc} | {paired_text(stats['pairs'][a,b])} |")
    lines += ["", "## 各步的全音域配对变化", "", "| 组别 | 步骤 | 均差 · 95% 区间 · 高/平/低 |",
              "|---|---|---|", *steps, "", "## 逐段记录", "",
              "| 歌曲 | 原曲起点 | 移调 | 原版 % | 音高重排 % | 加自适应 % | 再加连续性 % |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        pos = int(row["start"])
        line = " | ".join(f"{row['praat'][k]['all']['within_50_cents_pct']:.2f}" for k in KEYS)
        lines.append(f"| {row['title']} | {pos//60:02d}:{pos%60:02d} | {row['pitch']:+d} | {line} |")
    lines += ["", "音准和[干声声纹](声纹对照.md)都无法替代咬字、音色与自然度的盲听。"
              "升八度组含开发曲《安静》和《搁浅》，另有重复音源，三组不合并推断。"
              "未检出音高也可能来自测音误差。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    report = describe(read(WORK / "实测.json"))
    (WORK / "检索对照.md").write_text(report, encoding="utf-8")
    print(report.split("## 逐段")[0])
