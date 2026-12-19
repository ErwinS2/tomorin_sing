"""Paired, song-level estimates for the four direct +5 RVC listening arms.

Consumes the renderer's verified rows; never opens a synthesizer or a ballot.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training.verify_ballads import SCOPES, SECONDS, observations, require

KEYS = ("solo", "tune", "fresh", "full")
SOURCES = ("安静", "搁浅", "可惜没如果", "茜")
DEV = frozenset(SOURCES)
PAIRS = (
    ("重训 − 微调", "fresh", "tune"),
    ("优化推理 − 常规推理", "full", "fresh"),
    ("完整方案 − 原独唱增补", "full", "solo"),
    ("微调 − 原独唱增补", "tune", "solo"),
)
N_BOOT = 10_000
SEED = 20261217  # Match the preceding +5 report's song resampling sequence.


def _metadata(rows):
    require(len(rows) == len({r["title"] for r in rows}) == len({r["source"] for r in rows}) == 43,
            "需要 43 首互不重复的曲目和音源")
    require({r["title"] for r in rows if r["collection"] == "开发"} == DEV, "开发曲目不符")
    models = rows[0]["models"]
    labels = {k: models[k]["label"] for k in KEYS}
    require(all(labels.values()) and len(set(labels.values())) == 4, "需要四个不同的版本名称")
    require(models["fresh"]["model"] == models["full"]["model"], "两种重训推理的权重不同")
    require(len({models[k]["index"] for k in ("fresh", "full", "tune")}) == 1, "新索引不一致")
    for row in rows:
        require(row["pitch"] == 5 and row["duration"] == SECONDS, "移调或时长不符")
        require(all(row["models"][k][f] == models[k][f] for k in KEYS
                    for f in ("label", "model", "index")), "跨曲目的版本发生变化")
        check = row["checks"]
        require(0 <= check["spread_lu"] < .025 and math.isfinite(check["peak_dbtp"])
                and check["peak_dbtp"] < -1, "响度或真峰值异常")
        for field in ("filled_frames", "protected_frames"):
            frames = row["inference"]["full"][field]
            require(type(frames) is int and frames >= 0, f"{field} 应为非负整数")
    return dict(labels=labels, models=models, songs=len(rows), tracks=len(rows) * len(KEYS),
                pitch=5, duration=SECONDS, seed=SEED, draws=N_BOOT,
                max_spread_lu=max(r["checks"]["spread_lu"] for r in rows),
                max_peak_dbtp=max(r["checks"]["peak_dbtp"] for r in rows))


def _paired(delta, draws):
    ci = None
    if len(delta) > 1:
        ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist()
    return dict(mean=float(delta.mean()), ci=ci, higher=int((delta > 0).sum()),
                tied=int((delta == 0).sum()), lower=int((delta < 0).sum()))


def _group(rows):
    rng = np.random.default_rng(SEED)
    interventions = {}
    for field in ("filled_frames", "protected_frames"):
        frames = [r["inference"]["full"][field] for r in rows]
        interventions[field] = dict(frames=sum(frames), seconds=sum(frames) / 100,
                                    songs=sum(n > 0 for n in frames))
    result = dict(n=len(rows), titles=[r["title"] for r in rows], inference=interventions)
    for scope in SCOPES:
        hits, misses, gaps, durations = [], [], [], []
        for row in rows:
            sec, values = observations(row, scope, KEYS)
            if scope == "target_c5" and sec < .5:
                continue
            metrics = [row["praat"][k][scope] for k in KEYS]
            durations.append(sec)
            hits.append(values)
            misses.append([100 - m["detected_pct"] for m in metrics])
            gaps.append([m["longest_undetected_ms"] for m in metrics])
        n = len(hits)
        stats = result[scope] = dict(n=n, seconds=round(sum(durations), 2), means={}, pairs={})
        if not n:
            continue
        require(np.isfinite(gaps).all() and np.min(gaps) >= 0, "未检出时长异常")
        draws = rng.integers(n, size=(N_BOOT, n))
        for name, data in (("within_50_cents_pct", hits), ("missed_pct", misses),
                           ("longest_undetected_ms", gaps)):
            matrix = np.asarray(data, dtype=np.float64)
            stats["means"][name] = dict(zip(KEYS, matrix.mean(axis=0).tolist()))
            for _, left, right in PAIRS:
                diff = matrix[:, KEYS.index(left)] - matrix[:, KEYS.index(right)]
                stats["pairs"].setdefault(left + "-" + right, {})[name] = _paired(diff, draws)
    return result


def _esc(s):
    return str(s).replace("|", r"\|").replace("\n", " ")


def _difference(pair):
    ci = pair["ci"]
    interval = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "（单曲）"
    return f"{pair['mean']:+.2f}{interval}"


def _markdown(data):
    groups = data["groups"]
    head = " | ".join(_esc(data["labels"][k]) for k in KEYS)
    lines = [
        "# 163 段真人歌声重训 · 升 5 半音对照",
        "",
        "[进入本轮盲听](http://127.0.0.1:17862/compare?set=retrain5) · [下载逐组统计](统计.json)",
        "",
        "每首歌的 A–D 顺序独立打乱。建议先盲听并记录偏好，再看下表。"
        "表中是干声测量和混音检查，未读取任何人的投票。",
        "",
        f"43 首歌共 172 条混音，每条 {SECONDS} 秒。所有版本都在模型内直接升 5 半音，伴奏同步升 5。"
        f"同曲四版响度差最大 {data['max_spread_lu']:.7f} LU，最高真峰值 {data['max_peak_dbtp']:.2f} dBTP。",
        "",
        f"## {groups['evaluation']['n']} 首对照曲",
        "",
        "按曲等权。Praat 检测的生成干声与原唱升 5 半音后的目标音高相差不超过 50 音分，计为命中。"
        "漏检帧计入分母并算未命中。每首目标达到 C5 的有效时长至少有 0.5 秒才进入该音区统计。",
    ]
    for section, field, unit in (
            ("音准命中率", "within_50_cents_pct", "%"),
            ("有声帧漏检率", "missed_pct", "%"),
            ("各曲最长连续漏检时长的均值", "longest_undetected_ms", " ms")):
        lines.extend(["", f"### {section}", "",
                      f"| 音区 | 曲数 | 有效秒数 | {head} |", "|---|---:|---:|---:|---:|---:|---:|"])
        for scope, label in SCOPES.items():
            stats = groups["evaluation"][scope]
            if stats["n"]:
                values = " | ".join(f"{stats['means'][field][k]:.2f}{unit}" for k in KEYS)
                lines.append(f"| {label} | {stats['n']} | {stats['seconds']:.2f} | {values} |")
    lines.extend([
        "",
        "## 同曲配对差",
        "",
        "同曲两版先相减，再按曲取平均。方括号给出按整首歌配对重采样 10,000 次的 95% 百分位区间。"
        "命中率差为正表示前者命中更多，漏检率差为负表示前者漏检更少。曲数只按音准命中率比较。",
        "",
        "| 音区 | 版本差 | 命中率差（百分点） | 命中较高 / 持平 / 较低 | 漏检率差（百分点） |",
        "|---|---|---:|---:|---:|",
    ])
    for scope, label in SCOPES.items():
        stats = groups["evaluation"][scope]
        if stats["n"]:
            for title, left, right in PAIRS:
                pair = stats["pairs"][left + "-" + right]
                hit = pair["within_50_cents_pct"]
                lines.append(f"| {label} | {title} | {_difference(hit)} | "
                             f"{hit['higher']} / {hit['tied']} / {hit['lower']} | {_difference(pair['missed_pct'])} |")
    lines.extend([
        "",
        "重训和微调使用同一批 163 段、同一索引、跨轮取段和多尺度频谱损失。"
        "训练起点、训练步数与学习率有差别，无法把两版差值单独归因于起点。"
        "常规推理和优化推理共用重训权重。原独唱增补使用自己的索引。",
        "",
        "音准和漏检率不能衡量音色相似度、吐字清晰度或换气自然度。"
        "和声、伴奏残留和参考测音误差也可能影响读数。",
        "",
        f"## {len(SOURCES)} 首开发曲",
        "",
        "".join(f"《{title}》" for title in SOURCES) + "等权参与选轮，单独统计音准命中率。",
        "",
        f"| 音区 | 曲数 | {head} |", "|---|---:|---:|---:|---:|---:|",
    ])
    for scope, label in SCOPES.items():
        stats = groups["development"][scope]
        if stats["n"]:
            values = " | ".join(f"{stats['means']['within_50_cents_pct'][k]:.2f}%" for k in KEYS)
            lines.append(f"| {label} | {stats['n']} | {values} |")
    lines.extend([
        "",
        "## 优化推理的实际处理量",
        "",
        "按每秒 100 帧计。以下为推理时的处理记录，可能包含选段前后的上下文。"
        "两项可能重叠，处理时长不能直接解释为可听的变化时长。",
        "",
        "| 范围 | 操作 | 涉及曲数 | 帧数 | 秒数 |", "|---|---|---:|---:|---:|",
    ])
    for key, group in (("evaluation", "对照曲"), ("development", "开发曲"), ("all", "全部曲目")):
        for field, action in (("filled_frames", "补齐音高短缺口"), ("protected_frames", "辅音和换气保护")):
            info = groups[key]["inference"][field]
            lines.append(f"| {group} | {action} | {info['songs']} | {info['frames']} | {info['seconds']:.2f} |")
    return "\n".join(lines) + "\n"


def write_report(rows, work: Path) -> None:
    """Publish only after validating the complete list and computing all tables."""
    data = _metadata(rows)
    data["groups"] = {
        "evaluation": _group([r for r in rows if r["collection"] != "开发"]),
        "development": _group([r for r in rows if r["collection"] == "开发"]),
        "all": _group(rows),
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    markdown = _markdown(data)
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as folder:
        for filename, text in (("统计.json", payload), ("验收.md", markdown)):
            path = Path(folder) / filename
            path.write_text(text, encoding="utf8")
            path.replace(work / filename)
