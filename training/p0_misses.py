"""Locate asymmetric pitch detections in the historical +5 D/E trial (CPU only)."""
import csv
import hashlib
import json
import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import soundfile as sf

from assets import ROOT, digest
from cover import audio, phrase_plan
from training.paired_check import praat

HISTORY = ROOT / "训练记录"
D = HISTORY / "架构05-声源与乐句/八首对照"
E = HISTORY / "架构06-咬字与声源/八首对照"
CACHE = ROOT / ".cache/mix01"
OUT = HISTORY / "P0审查/基频诊断"
SR = 44100
CORE = slice(4 * SR, 20 * SR)
SHIFT = 2 ** (5 / 12)
EXPECTED = dict(frames=10670, common=10242, D_only=91, E_only=31, neither=306)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def wav(path, seconds):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    check(rate == SR and x.shape == (seconds * SR, 2) and np.isfinite(x).all(), str(path))
    return x


def model_input(raw, plan):
    """Reconstruct the continuous pitch contour as in performance_infer, no inference."""
    cfg = plan["performance"]
    initial = raw * SHIFT
    adjusted, cues = phrase_plan.plan(initial, vibrato=cfg["vibrato"] * cfg["expression"],
                                     release=cfg["release"])
    delta = abs(1200 * np.log2(np.maximum(1., adjusted) / np.maximum(1., initial)))
    check(plan["rvc_semitones"] == 5 and plan["vocal_post_semitones"] == 0
          and not plan["f0_repair"] and int((delta > .1).sum()) == cfg["vibrato_frames"]
          and abs(delta.max() - cfg["max_cents"]) < .001
          and int((cues[:, 2] > .1).sum()) == cfg["tail_frames"], "输入 F0 规划摘要不匹配")
    return np.where(adjusted == initial, raw, adjusted / SHIFT).astype(np.float32) * SHIFT


def archived(i, title):
    paths = {k: base / "work" / i / "metrics.json" for k, base in zip("DE", (D, E))}
    d, e = map(read, paths.values())
    check(all(d[k] == e[k] for k in ("title", "source", "start", "duration", "margin",
                                      "pitch", "stems", "cuts"))
          and e["title"] == title and (e["duration"], e["margin"], e["pitch"]) == (16, 4, 5),
          f"{title} D/E 条件不符")
    plans = {"D": d["plans"]["D"], "E": e["plans"]["E"]}
    check(plans["D"]["performance"] == plans["E"]["performance"], f"{title} 乐句设置不符")
    folder = (HISTORY / "饱满度实验/work" if int(i) < 4 else D / "inputs") / i
    choice = read(folder / "guide_check.json")["choice"] if int(i) >= 6 else "original"
    paths["reference"] = folder / ("dry.wav" if choice == "original" else "checked.wav")
    guide = wav(paths["reference"], 24)
    check(hashlib.sha256(np.ascontiguousarray(guide)).hexdigest() == e["stems"]["dry"],
          f"{title} 导唱 PCM 不符")
    signals = {"reference": guide[CORE].mean(1)}
    for k, base, receipt in (("D", D, d), ("E", E, e)):
        paths[k + "_dry"] = path = base / "site/audio" / i / f"{k}_dry.wav"
        check(digest(path) == receipt["checks"]["files"][k + "_dry"]["sha256"], str(path))
        signals[k] = wav(path, 16)[:, 0]
    paths["cache"] = CACHE / f"{i}.npz"
    paths["receipt"] = CACHE / f"{i}.json"
    meta = read(paths["receipt"])
    check(meta["title"] == title and meta["sha256"] == digest(paths["cache"])
          and meta["config"]["stage"] == digest(paths["E"])
          and meta["weights"] == e["settings"]["stage"]["weights"]
          and 0 <= meta["voice_error"] < 1.e-5, f"{title} 复现缓存与 E 存档不符")
    with np.load(paths["cache"], allow_pickle=False) as cached:
        raw, pre = cached["hz"], cached["dry"]
    check(raw.shape == (2400,) and pre.shape == (24 * SR,) and np.isfinite(pre).all(),
          f"{title} 缓存长度或波形不符")
    target = model_input(raw, plans["E"])
    pre = pre[CORE].copy()
    fade = np.sin(np.linspace(0, np.pi / 2, round(.075 * SR))) ** 2
    pre[:len(fade)] *= fade
    pre[-len(fade):] *= fade[::-1]
    signals["E_pre"] = pre
    provenance = dict(files={k: v.relative_to(ROOT).as_posix() for k, v in paths.items()},
                      npz_sha256=meta["sha256"], E_reproduction_error=meta["voice_error"],
                      sha256={k: digest(v) for k, v in paths.items() if k != "cache"})
    return e, plans, signals, raw[400:2000], target[400:2000], provenance


def masks(ref, d, e):
    dv, ev = d > 75, e > 75
    return {"common": ref & dv & ev, "D_only": ref & dv & ~ev,
            "E_only": ref & ~dv & ev, "neither": ref & ~dv & ~ev}


def runs(mask):
    """Integer frame labels, [start, stop) including edge cases."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def hit(hz, goal):
    return bool(hz > 0 and abs(1200 * np.log2(hz / goal)) <= 50)


def verify(old, ref, pitch, groups):
    counts = dict(frames=int(ref.sum()), **{k: int(v.sum()) for k, v in groups.items()})
    check(counts["frames"] == old["frames"] and counts["common"] == old["common"],
          f"{old['title']} 参考帧或交集变化")
    for k in "DE":
        f = pitch[k]
        delta = abs(1200 * np.log2(np.maximum(f, 1.) / np.maximum(pitch["reference"], 1.)) - 500)
        good = ref & (f > 75)
        stats = dict(missing=int((ref & ~good).sum()), matched=int((good & (delta <= 50)).sum()),
                     off_pitch=int((good & (delta > 50)).sum()))
        check(all(old[k][name] == v for name, v in stats.items()), f"{old['title']} {k} 复算不符")
    return counts


def waveform(frame, goal):
    """40 ms centered 16 kHz signal. Short-window YIN CMND and target-period correlation."""
    x = np.asarray(frame, dtype=float)
    if x.shape != (640,):
        raise ValueError("需要 640 个采样")
    # Use equal 24 ms support for every lag. Keep each pair centered in the window.
    lags = np.arange(1, 216)[:, None]
    left = (len(x) - 384 - lags) // 2 + np.arange(384)
    diff = np.sum((x[left] - x[left + lags]) ** 2, axis=1)
    sums = np.cumsum(diff)
    cmnd = np.r_[1., np.divide(diff * lags[:, 0], sums, out=np.ones_like(diff), where=sums > 1.e-12)]
    hz, trough = 0., float(cmnd[15:215].min())
    for t in range(15, 215):
        a, b, c = cmnd[t - 1:t + 2]
        if b < .20 and a > b <= c:
            h = 16000 / (t + .5 * (a - c) / (a + c - 2 * b))
            if 75 <= h <= 1050:
                hz, trough = h, float(b)
                break
    corr = None
    if 75 <= goal <= 1050:
        lag = 16000 / goal
        start = int((len(x) - 384 - lag) // 2)
        y = x[start:start + 384]
        z = np.interp(start + np.arange(384) + lag, np.arange(len(x)), x)
        y, z = y - y.mean(), z - z.mean()
        den = np.linalg.norm(y) * np.linalg.norm(z)
        if den > 1.e-12:
            corr = round(float(y @ z / den), 4)
    return round(float(hz), 2), round(trough, 4), corr


def inspect(i, old):
    title = old["title"]
    meta, plans, signals, raw, target, files = archived(str(i), title)
    waves = {k: audio.resample(x, SR, 16000) for k, x in signals.items()}
    pitch = {k: praat(x) for k, x in waves.items()}
    rms = {k: audio.rms10(x) for k, x in signals.items()}
    energy = rms["reference"]
    ref = (pitch["reference"] > 75) & (energy > .07 * np.percentile(energy, 97))
    ref[:10] = ref[-10:] = False
    groups = masks(ref, pitch["D"], pitch["E"])
    counts = verify(old, ref, pitch, groups)
    peaks = {k: np.percentile(x, 97) for k, x in rms.items()}
    boundary = np.flatnonzero(np.diff((raw > 0).astype(int))) + 1
    def near(points, j):
        return any(abs(j - b) <= 3 for b in points)

    subsets = dict(input_unvoiced=raw == 0, near_input_edge=[near(boundary, j) for j in range(len(ref))],
                   near_cut=[near(meta["cuts"], j + 400) for j in range(len(ref))],
                   near_onset=[near(plans["E"]["articulation"]["points"], j + 400) for j in range(len(ref))],
                   E_pre_voiced=pitch["E_pre"] > 75)
    subsets["edge_and_onset"] = np.logical_and(subsets["near_input_edge"], subsets["near_onset"])
    for k in "DE":
        events = plans[k]["onset_guard"]["events"]
        subsets[k + "_guard"] = [any(ev["start_s"] <= (j + 400) / 100 < ev["end_s"]
                                        for ev in events) for j in range(len(ref))]
        subsets[k + "_guard_window"] = [
            any(ev["start_s"] < (j + 402) / 100 and ev["end_s"] > (j + 398) / 100
                for ev in events) for j in range(len(ref))]
    exposure = {g: {k: int((mask & v).sum()) for k, v in subsets.items()}
                for g, mask in groups.items()}
    frames, spans = [], []
    for group in ("D_only", "E_only"):
        for a, b in runs(groups[group]):
            start = meta["start"]
            span = dict(index=i, title=title, group=group, start=a / 100, end=b / 100,
                        song_start=round(start + a / 100, 2), song_end=round(start + b / 100, 2),
                        length=b - a, first=len(frames))
            spans.append(span)
            for j in range(a, b):
                goal = float(pitch["reference"][j] * SHIFT)
                row = dict(index=i, title=title, group=group, frame=j, clip_s=j / 100,
                           song_s=round(start + j / 100, 2), goal_hz=round(goal, 2),
                           rmvpe_hz=round(float(raw[j]), 2), E_input_hz=round(float(target[j]), 2),
                           goal_in_band=bool(goal <= 1050), input_hit=hit(float(target[j]), goal),
                           **{k: bool(v[j]) for k, v in subsets.items()})
                for k in signals:
                    row[k + "_praat"] = round(float(pitch[k][j]), 2)
                    row[k + "_dbfs"] = round(float(20 * np.log10(rms[k][j])), 2)
                    row[k + "_db_rel"] = round(float(20 * np.log10(rms[k][j] / peaks[k])), 2)
                    f = goal / SHIFT if k == "reference" else goal
                    hz, cmnd, corr = waveform(waves[k][160 * j - 320:160 * j + 320], f)
                    row[k + "_yin"] = hz
                    row[k + "_cmnd"] = cmnd
                    row[k + "_corr"] = corr
                    row[k + "_yin_hit"] = hit(hz, f)
                    row[k + "_praat_hit"] = hit(pitch[k][j], f)
                    row[k + "_next_to_voiced"] = bool(pitch[k][j - 1] > 75 or pitch[k][j + 1] > 75)
                frames.append(row)
    return dict(title=title, start=meta["start"], counts=counts, exposure=exposure,
                provenance=files, spans=spans, frames=frames)

def summarize(songs, group):
    rows = [r for song in songs for r in song["frames"] if r["group"] == group]
    spans = [s for song in songs for s in song["spans"] if s["group"] == group]
    valid = [r for r in rows if r["goal_in_band"]]
    summary = dict(frames=len(rows), spans=len(spans), singles=sum(s["length"] == 1 for s in spans),
                   max_frames=max(s["length"] for s in spans), goal_in_band=len(valid),
                   input_hit=sum(r["input_hit"] for r in rows))
    for k in ("D", "E"):
        corr = [r[k + "_corr"] for r in valid if r[k + "_corr"] is not None]
        summary[k] = dict(yin=sum(r[k + "_yin"] > 0 for r in rows),
                          yin_hit=sum(r[k + "_yin_hit"] for r in rows),
                          praat_hit=sum(r[k + "_praat_hit"] for r in rows),
                          next_to_voiced=sum(r[k + "_next_to_voiced"] for r in rows),
                          corr_count=len(corr), median_corr=round(float(np.median(corr)), 3),
                          strong_corr=sum(v >= .70 for v in corr),
                          min_dbfs=min(r[k + "_dbfs"] for r in rows),
                          median_db_rel=float(np.median([r[k + "_db_rel"] for r in rows])))
    return summary


def aggregate(songs):
    counts = {k: sum(s["counts"][k] for s in songs) for k in EXPECTED}
    check(counts == EXPECTED, f"历史试验总数变化 {counts}")
    exposure = {g: {k: sum(s["exposure"][g][k] for s in songs) for k in keys}
                for g, keys in songs[0]["exposure"].items()}
    stats = {g: summarize(songs, g) for g in ("D_only", "E_only")}
    for g, summary in stats.items():
        check(summary["frames"] == counts[g], f"{g} 定位不全")
    return dict(counts=counts, exposure=exposure, stats=stats)


def period(a, b):
    return f"{a:.2f}–{b:.2f}"


def priorities(songs):
    lines = ["", "## 建议先听的时刻", "",
             "筛选仅 D 检出的帧。第一类要求 E 差分法命中目标，第二类要求 D 和 E 计划输入均命中、"
             "D 的目标周期相关 ≥0.70 且 E <0.30。阈值仅用于安排复核顺序。"
             "建议结合前后各 0.5 秒听字头和延音，不能从单帧判断漏字。", "",
             "|线索|曲目|片内秒|原曲秒|目标 Hz|E 差分 Hz|D / E 相关|E 电平 dBFS|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for song in songs:
        for r in song["frames"]:
            if r["group"] != "D_only" or r["D_corr"] is None or r["E_corr"] is None:
                continue
            if r["E_yin_hit"]:
                label = "E 仍有目标周期线索"
            elif r["D_praat_hit"] and r["input_hit"] and r["D_corr"] >= .70 and r["E_corr"] < .30:
                label = "E 目标周期明显变弱"
            else:
                continue
            yin = f"{r['E_yin']:.1f}" if r["E_yin"] else "—"
            lines.append(f"|{label}|{song['title']}|{r['clip_s']:.2f}|{r['song_s']:.2f}|"
                         f"{r['goal_hz']:.1f}|{yin}|{r['D_corr']:.2f} / {r['E_corr']:.2f}|"
                         f"{r['E_dbfs']:.1f}|")
    return lines


def table(songs, group):
    lines = []
    for song in songs:
        segments = [s for s in song["spans"] if s["group"] == group]
        lines += ["", f"### 《{song['title']}》", "",
                  "|片内秒|原曲秒|帧|目标 Hz|E 入模 Hz|D / E Hz|压前检出|E 电平|D / E 相关|E 差分命中|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in segments:
            a, n = s["first"], s["length"]
            batch = song["frames"][a:a + n]

            def med(k, digits=0, positive=False):
                vals = [r[k] for r in batch if r[k] is not None and (not positive or r[k] > 0)]
                return f"{np.median(vals):.{digits}f}" if vals else "—"

            lines.append(
                f"|{period(s['start'], s['end'])}|{period(s['song_start'], s['song_end'])}|{n}|"
                f"{med('goal_hz')}|{med('E_input_hz', positive=True)}|"
                f"{med('D_praat', positive=True)} / {med('E_praat', positive=True)}|"
                f"{sum(r['E_pre_voiced'] for r in batch)}/{n}|{med('E_dbfs', 1)}|"
                f"{med('D_corr', 2)} / {med('E_corr', 2)}|"
                f"{sum(r['E_yin_hit'] for r in batch)}/{n}|")
    return lines


def strata(result):
    """Use all eligible frames as denominators and count overlapping flags once."""
    buckets = {name: {} for name in ("切换与字头重叠", "仅靠近切换", "仅靠近字头", "均不靠近")}
    for group, flags in result["exposure"].items():
        shared = flags["edge_and_onset"]
        edge, onset = flags["near_input_edge"], flags["near_onset"]
        n = result["counts"][group]
        parts = [shared, edge-shared, onset-shared, n-edge-onset+shared]
        check(min(parts) >= 0 and sum(parts) == n, "边界与字头分组不完备")
        for b, value in zip(buckets.values(), parts, strict=True):
            b[group] = value
    return buckets


def report(result, songs):
    c = result["counts"]
    s, t = result["stats"]["D_only"], result["stats"]["E_only"]
    d, e, x = s["D"], s["E"], result["exposure"]["D_only"]
    lines = [
        "# 旧八曲升五半音试验的基频检出差异", "",
        f"保持架构 06 原评分口径。{c['frames']:,} 个有效参考帧里，两版均检出 {c['common']:,} 帧，"
        f"两版均未检出 {c['neither']} 帧，仅 D 检出 {s['frames']} 帧，仅 E 检出 {t['frames']} 帧。"
        f"E 比 D 净多 {s['frames'] - t['frames']} 个未检出帧。"
        f"仅 D 的 {s['frames']} 帧中，D 在目标 ±50 音分内的只有 {d['praat_hit']} 帧。"
        f"反向 {t['frames']} 帧里 E 命中 {t['E']['praat_hit']} 帧。", "",
        "|曲目|参考|共同|仅 D|仅 E|均未检出|", "|---|---:|---:|---:|---:|---:|",
    ]
    for song in songs:
        a = song["counts"]
        lines.append(f"|{song['title']}|{a['frames']}|{a['common']}|{a['D_only']}|{a['E_only']}|{a['neither']}|")
    lines += ["", "## 清浊切换和字头的重合情况", "",
              "切换和字头都取前后 30 毫秒，以下四组互斥。分母是各组全部有效导唱帧。"
              "E 净多漏检等于仅 D 检出数减去仅 E 检出数。相邻帧相关，不能将此表作因果解释。", "",
              "|区间|参考帧|仅 D|仅 E|均未检出|E 净多漏检|占组内参考帧|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for label, group in result["strata"].items():
        n = sum(group.values())
        diff = group["D_only"]-group["E_only"]
        rate = f"{diff/n:.2%}" if n else "—"
        lines.append(f"|{label}|{n}|{group['D_only']}|{group['E_only']}|{group['neither']}|{diff}|{rate}|")
    lines += ["", "## 仅 D 检出的帧能说明什么", "",
        f"- 共 {s['spans']} 段，其中 {s['singles']} 段只有一帧，最长 {10 * s['max_frames']} 毫秒。"
        f"有 {e['next_to_voiced']} 帧在前后相邻一帧内就能检出 E。计数不能直接当成听得见的断音时长。",
        f"- E 复现缓存的 RMVPE 在 {s['frames'] - x['input_unvoiced']} 帧有值，"
        f"恢复乐句规划后有 {s['input_hit']} 帧在参考目标 ±50 音分内。"
        f"另有 {s['frames'] - s['goal_in_band']} 帧的参考升调目标超过本次检测上限 1050 Hz。",
        f"- {x['near_input_edge']} 帧靠近输入清浊切换，{x['near_onset']} 帧靠近咬字点，"
        f"{x['near_cut']} 帧靠近分块点，均按前后 30 毫秒计。"
        f"{x['E_guard']} 帧的标称时刻落在 E 起音保护区，{x['E_guard_window']} 帧的 40 毫秒分析窗与保护区相交。"
        "各条件有重合，不能相加或据此指定原因。",
        f"- 在 E 复现缓存的压缩前信号中，Praat 于这些位置检出 {x['E_pre_voiced']} 帧。"
        "该信号已经过起音保护和弱声补偿，不能用它区分声源生成、咬字控制、检索或补偿的作用。"
        "历史复现误差见 JSON。未改动压缩器，未重新运行模型。",
        f"- E 最低 10 毫秒 RMS 为 {e['min_dbfs']:.2f} dBFS。D、E 相对各自片段第 97 百分位电平的中位数分别为 "
        f"{d['median_db_rel']:.1f} 和 {e['median_db_rel']:.1f} dB。能量也可能来自气声、齿音或噪声。",
        f"- 独立差分法在 E 检出周期 {e['yin']} 帧，命中目标 {e['yin_hit']} 帧，可优先复核检测器漏检。"
        f"同样的算法在 D 也只检出 {d['yin']} 帧、命中 {d['yin_hit']} 帧，不能把其余帧判为真实失声。",
        f"- {e['corr_count']} 帧可按参考目标周期求相关，中位数 D 为 {d['median_corr']:.3f}，"
        f"E 为 {e['median_corr']:.3f}。相关值 ≥0.70 的帧分别有 {d['strong_corr']} 和 {e['strong_corr']} 个。"
        "这组按 Praat 差异选出的短窗内，E 在目标周期上的重复性偏弱。结果不代表整曲表现，也不能证明缺音。",
        *priorities(songs), "",
        "## 复核方法与读表", "",
        "- 复用历史导唱、D 和 E 的左声道干声及 E 的复现缓存。逐曲核对导唱 PCM、干声摘要、缓存与 E 的配置关联、"
        "原试验参考分母、共同帧、两版命中、偏移、未检出数。运行命令为 python -m training.p0_misses。",
        "- 原判据为 16 kHz Praat 自相关，步长 10 毫秒，75–1050 Hz。参考要求 F0 >75 Hz、"
        "10 毫秒 RMS 超过本曲第 97 百分位的 7%，去首尾各 100 毫秒。目标为参考 F0 升五半音。"
        "参考可能有倍频错误，模型实际分析的导唱还可能经过增强。",
        "- 片内与原曲时间均为秒，左闭右开。原曲秒取历史片段起点加帧号除以 100。"
        "它们是评分时间格，Praat 取最近的分析帧，不能精确标定波形断点。",
        "- 表中频率为段内有效值的中位数，缺测记为 —。E 入模值由增强流程后的 RMVPE 缓存、"
        "升调和乐句规划重建，已比对颤音帧数、最大音分变化和收尾帧数，未直接读取当时的网络内部张量。"
        "压前检出为 E 压缩前 Praat 检出帧数占比，E 电平为 RMS 中位数，单位 dBFS。",
        "- 独立复核沿用 16 kHz 波形，以标称时刻为中心取 40 毫秒窗，各延迟取对称的 24 毫秒样本对。"
        "YIN 式累积均值归一化差分取首个低于 0.20 的局部谷并抛物线插值，"
        "仅保留 75–1050 Hz。差分命中要求与目标相差不超过 50 音分。"
        "相关为目标周期延迟的去均值相关系数中位数，非独立基频估计。"
        "超边界或无方差时留空。邻窗重叠，周期证据可能来自前后音节。",
        "- 逐帧 CSV 和 JSON 同时记录导唱、D、E 压缩前后数值。F0 为 0 表示未检出，"
        "cmnd 为所选谷值或无候选时的搜索带最小值。JSON 的 first 是该曲 frames 数组中的起始下标。", "",
        f"## 仅 D 检出 · {s['spans']} 段"]
    lines += table(songs, "D_only")
    lines += ["", f"## 仅 E 检出 · {t['spans']} 段"]
    lines += table(songs, "E_only")
    return "\n".join(lines) + "\n"


def run():
    source = E / "音高拆分.json"
    archived_songs = read(source)["songs"]
    check(len(archived_songs) == 8, "历史曲目数变化")
    songs = [inspect(i, old) for i, old in enumerate(archived_songs)]
    totals = aggregate(songs)
    totals["strata"] = strata(totals)
    archive = dict(source=source.relative_to(ROOT).as_posix(), source_sha256=digest(source),
                   step_ms=10, semitones=5, summary=totals, songs=songs)
    detail = json.dumps(archive, indent=2, ensure_ascii=False, allow_nan=False)
    markdown = report(totals, songs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "定位结果.json").write_text(detail + "\n", encoding="utf8")
    with (OUT / "逐帧定位.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(songs[0]["frames"][0]))
        writer.writeheader()
        for song in songs:
            writer.writerows(song["frames"])
    (OUT / "时段定位.md").write_text(markdown, encoding="utf8")
    print(totals)


if __name__ == "__main__":
    run()


