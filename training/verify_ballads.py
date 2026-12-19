"""CPU-only offline audit. Run python -m training.verify_ballads [--partial]."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assets import ROOT, digest
from cover import audio

SET = "慢情歌对照"
COUNT, SECONDS = 20, 16
KEYS = ("selected", "control", "tuned", "pure20")
SCOPES = {"all": "全部有声帧", "upper_decile": "各曲最高一成", "target_c5": "目标 C5 及以上"}
PAIRS = (
    ("微调与新索引合用", "pure20", "selected"),
    ("旧索引下换权重", "tuned", "selected"),
    ("新索引下换权重", "pure20", "control"),
    ("原权重下换索引", "control", "selected"),
    ("微调权重下换索引", "pure20", "tuned"),
)
BASELINE = (
    "6399a0ca33452dd1f73c136f87e02963da36d8f143efafca43502f1aafa424cd",
    "d9689a82eb5286e981b420ed98b0e46a13168cd621cf3217731eeb97d8fc6abd",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_grid(root):
    """Hash the actual files directly without loading model code or GPU libraries."""
    def hashes(name):
        folder = root / "训练记录" / name / "模型"
        return digest(folder / "best.pth"), digest(folder / "voice.index")

    original, old = hashes("精训")
    tuned, new = hashes("纯净微调")
    require((original, old) == BASELINE, "精训第 20 轮权重或索引已改变")
    require(tuned != original and new != old, "需要两个不同权重和两个不同索引")
    return {"selected": (original, old), "control": (original, new),
            "tuned": (tuned, old), "pure20": (tuned, new)}


def check_song(folder, row, expected, keys=KEYS):
    require(row["duration"] == SECONDS, "片段时长不符")
    for field in ("models", "hashes", "praat"):
        require(set(row[field]) == set(keys), f"{field} 的四个版本不完整")
    require(len(set(row["hashes"].values())) == 4, "存在相同的试听文件")
    levels, peaks = [], []
    for key in keys:
        model = row["models"][key]
        require((model["model"], model["index"]) == expected[key], f"{key} 权重或索引不符")
        path = folder / (key + ".wav")
        require(digest(path) == row["hashes"][key], f"{key} WAV 的 SHA-256 不符")
        with sf.SoundFile(path) as f:
            require(f.format == "WAV" and f.subtype == "PCM_24" and f.channels == 2
                    and f.samplerate == audio.SR and f.frames == SECONDS * audio.SR,
                    f"{key} WAV 的编码、声道数、采样率或帧数不符")
            wav = f.read(dtype="float32", always_2d=True)
        require(wav.shape == (SECONDS * audio.SR, 2) and np.isfinite(wav).all(),
                f"{key} WAV 不完整或含无效采样")
        level, peak = audio.loudness(wav), float(audio.true_peak(wav))
        require(abs(level - row["target_lufs"]) < .025, f"{key} 响度偏离目标，实测 {level:.4f} LUFS")
        require(peak < -1, f"{key} 真峰值过高，实测 {peak:.3f} dBTP")
        levels.append(level)
        peaks.append(peak)
    spread = max(levels) - min(levels)
    require(spread < .025, f"四版响度极差过大，实测 {spread:.4f} LU")
    return spread, max(peaks)


def observations(row, scope, keys=KEYS):
    """Use the common guide mask. Missing pitch detections remain in the denominator."""
    metrics = [row["praat"][key][scope] for key in keys]
    seconds = metrics[0]["source_seconds"]
    hz = metrics[0]["source_threshold_hz"]
    label = row["title"] + " " + scope
    require(0 <= seconds <= SECONDS and math.isfinite(hz) and hz > 0, label + " 源时长或阈值异常")
    require(all(m["source_seconds"] == seconds and m["source_threshold_hz"] == hz for m in metrics),
            label + " 各版本源时长或阈值不同")
    if scope == "target_c5":
        target = 440 * 2 ** ((3 - row["pitch"]) / 12)
        require(math.isclose(hz, target, abs_tol=.001), label + " C5 阈值与移调不符")
    values = [m["within_50_cents_pct"] for m in metrics]
    if not seconds:
        require(scope == "target_c5" and all(v is None for v in values), label + " 零帧统计异常")
    else:
        require(all(v is not None and 0 <= v <= m["detected_pct"] <= 100
                    for v, m in zip(values, metrics)), label + " 音准统计缺失或超出有效范围")
    return seconds, values


def summarize(rows, keys=KEYS, pairs=PAIRS):
    """Each draw samples whole matched songs, never individual audio frames."""
    columns = {key: i for i, key in enumerate(keys)}
    require(keys and len(columns) == len(keys), "版本列表为空或含重复项")
    require(all(a in columns and b in columns for _, a, b in pairs), "比较的版本不在统计范围内")
    rng = np.random.default_rng(20261217)
    result = {}
    for scope in SCOPES:
        records = [observations(row, scope, keys) for row in rows]
        eligible = [(sec, values) for sec, values in records if scope != "target_c5" or sec >= .5]
        n = len(eligible)
        group = result[scope] = {"records": records, "n": n, "seconds": sum(x[0] for x in eligible),
                                 "means": {}, "pairs": {}}
        if not n:
            continue
        values = np.asarray([x[1] for x in eligible], dtype=float)
        group["means"] = dict(zip(keys, values.mean(axis=0).tolist()))
        samples = rng.integers(n, size=(10000, n))
        for _, a, b in pairs:
            delta = values[:, columns[a]] - values[:, columns[b]]
            ci = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5]) if n >= 2 else None
            group["pairs"][a, b] = {
                "mean": float(delta.mean()), "ci": None if ci is None else ci.tolist(),
                "counts": (int(sum(delta > 0)), int(sum(delta == 0)), int(sum(delta < 0))),
            }
    return result


def paired_text(item):
    if not item:
        return "—"
    ci = item["ci"]
    interval = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "单曲"
    counts = "/".join(map(str, item["counts"]))
    return f"{item['mean']:+.2f} {interval} · {counts}"


def markdown(rows, checks):
    n = len(rows)
    head = f"# 慢情歌四版验收 · {n}/{COUNT} 首"
    if not n:
        return head + "\n\n等待第一首完整的四版试听生成。\n"
    stats = summarize(rows)
    spread = max(x[0] for x in checks)
    peak = max(x[1] for x in checks)
    lines = [
        head, "",
        f"已核对 {n} 首原曲和 {4*n} 个 {SECONDS} 秒、44.1 kHz、24 位立体声 WAV 的 SHA-256，"
        "四种权重与索引组合均与本机文件一致。",
        f"同曲四版最大响度差 {spread:.4f} LU，最高真峰值 {peak:.3f} dBTP。",
        "",
        "## 音准命中率",
        "",
        "按曲等权平均。沿用生成时的 Praat 干声记录，目标音高 ±50 音分内计为命中，漏检计为未命中。"
        "目标 C5 及以上按移调后音高筛选，每首累计至少 0.5 秒才纳入该项。",
        "",
        "| 音区 | 曲数 | 有效秒数 | 原 20 轮＋旧索引 | 原 20 轮＋新索引 | 微调＋旧索引 | 微调＋新索引 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, label in SCOPES.items():
        group = stats[scope]
        means = group["means"]
        cells = " | ".join(f"{means[k]:.2f}%" if means else "—" for k in KEYS)
        lines.append(f"| {label} | {group['n']} | {group['seconds']:.2f} | {cells} |")
    lines += [
        "", "## 同曲配对差", "",
        "前者减后者，单位为百分点。方括号为按歌曲成组有放回重采样 10,000 次的 95% 百分位区间，"
        "每格最后三个数字依次表示改善、持平、下降的曲数。", "",
        "| 变更 | 全部有声帧 | 各曲最高一成 | 目标 C5 及以上 |",
        "|---|---|---|---|",
    ]
    for label, a, b in PAIRS:
        cells = " | ".join(paired_text(stats[s]["pairs"].get((a, b))) for s in SCOPES)
        lines.append(f"| {label}（{a} - {b}） | {cells} |")
    lines += [
        "", "这些区间只描述本批选段的波动。样本少或区间跨零时应谨慎判断。"
        "音准差异不能证明音色更像、咬字更清楚或听感更好，需结合盲听。", "",
        "<details><summary>各曲命中率（%）与目标高音时长</summary>", "",
        "依次为 selected、control、tuned、pure20。星号表示高音不足 0.5 秒，该曲不计入 C5 汇总。", "",
        "| 曲目 | 全部有声帧 | 最高一成 | 目标 C5 及以上 | C5 秒数 |", "|---|---|---|---|---:|",
    ]
    for i, row in enumerate(rows):
        cells = []
        for scope in SCOPES:
            sec, values = stats[scope]["records"][i]
            cells.append(" / ".join(f"{x:.2f}" for x in values) if sec else "—")
        c5 = stats["target_c5"]["records"][i][0]
        name = (row["artist"] + " · " + row["title"]).replace("|", r"\|").replace("\n", " ")
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {c5:.2f}{'＊' if c5 < .5 else ''} |")
    return "\n".join(lines + ["", "</details>", ""])


def audit(root, partial=False):
    inputs = root / "输入" / SET
    outputs = root / "输出" / SET
    reports = {p.parent.name: p for p in outputs.glob("*/对照.json")}
    if not reports and partial:
        return markdown([], [])
    manifest = read(inputs / "曲目.json")
    require(0 < len(manifest) <= COUNT and (partial or len(manifest) == COUNT), "曲目清单数量不符")
    require(len({x["sha256"] for x in manifest}) == len(manifest), "清单含重复音源")
    stems = [Path(x["file"]).stem for x in manifest]
    require(len(set(stems)) == len(stems), "清单含重复目录名")
    require(not reports.keys() - set(stems), "输出中存在清单外的对照记录")
    if not partial:
        require(len(reports) == COUNT, f"仅有 {len(reports)}/{COUNT} 份完整记录，预览请加 --partial")
    expected = model_grid(root)
    rows, checks = [], []
    for item, stem in zip(manifest, stems):
        if stem not in reports:
            continue
        try:
            require(Path(item["file"]).name == item["file"], "音源文件名不合法")
            row = read(reports[stem])
            require(row["artist"] == item["artist"] and row["title"] == item["title"]
                    and row["source"] == item["sha256"] == digest(inputs / item["file"]),
                    "原曲或曲名与清单不符")
            require(0 <= row["start"] <= item["duration"] - SECONDS, "原曲选段超界")
            checks.append(check_song(reports[stem].parent, row, expected))
            rows.append(row)
        except (KeyError, TypeError, OSError, ValueError, sf.LibsndfileError) as exc:
            raise ValueError(f"{stem} 验收失败，{exc}") from exc
    return markdown(rows, checks)


def main():
    parser = argparse.ArgumentParser(description="离线核验慢情歌试听及按曲配对差")
    parser.add_argument("--partial", action="store_true", help="只验收已写完对照记录的歌曲，空集显示等待")
    args = parser.parse_args()
    path = ROOT / "训练记录" / SET / "验收.md"
    try:
        result = audit(ROOT, args.partial)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete_on_close=False) as fp:
            fp.write(result)
            fp.close()
            Path(fp.name).replace(path)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"验收未通过，{exc}\n")
    print(result.split("<details>", 1)[0].strip())
    print(path)


if __name__ == "__main__":
    main()
