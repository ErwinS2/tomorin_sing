"""P0: CPU-only checks of frozen D/E archives or aligned full-length dry stems.

No neural model, separation, training, voting or audio rendering is invoked.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import parselmouth as pm
import soundfile as sf
import soxr
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

SR, HOP = 44100, 441
ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "训练记录"
OUT = LOG / "P0审查" / "双向评价"
SOURCE = ROOT / "输入" / "整曲对照" / "林俊杰 - 浪漫血液.m4a"
SOURCE_SHA = "a74b99107c6c43e620fdf94f6d973bd4afd8d3530f1c089168d8488273798e01"
SOURCE_SAMPLES = 12018720  # Decoded at 44.1 kHz, including the final 147-sample partial frame.


def _read(path):
    return json.loads(path.read_text("utf8"))


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(path):
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False, mmap_mode="r")
    y, sr = sf.read(path, dtype="float32")
    if sr != SR:
        raise ValueError("所有音轨必须为 44.1 kHz")
    return y


def _mono(y):
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.floating):
        raise ValueError("请提供浮点音频波形")
    if y.ndim == 2 and y.shape[1] in (1, 2):
        y = y.mean(axis=1)
    if y.ndim != 1 or len(y) < SR//2 or not np.isfinite(y).all():
        raise ValueError("请提供时长至少半秒、数值有限的单声道或双声道波形")
    return np.ascontiguousarray(y, dtype=np.float32)


def _pitch(y, n):
    # Historical Praat convention: nearest 10 ms frame, never interpolate across gaps.
    x = soxr.resample(y, SR, 16000, quality="VHQ")
    p = pm.Sound(x, sampling_frequency=16000).to_pitch_ac(
        time_step=.01, pitch_floor=75., pitch_ceiling=1050.)
    ids = np.rint((np.arange(n)*.01-p.x1)/p.dx).astype(int)
    valid = (ids >= 0) & (ids < p.nx)
    hz = np.zeros(n)
    hz[valid] = p.selected_array['frequency'][ids[valid]]
    return hz


def _features(y):
    # Keep the last partial frame and trim only the numerical padding in time labels.
    z = np.pad(y, (0, -len(y) % HOP))
    rms = np.sqrt((z.reshape(-1, HOP)**2).mean(1)+1.e-14)
    if len(y) % HOP:
        rms[-1] = np.sqrt((y[-(len(y) % HOP):]**2).mean()+1.e-14)
    n = len(rms)
    sos = butter(4, (4000, 14000), btype="bandpass", fs=SR, output="sos")
    peaks, power, moments = np.empty((3, n))
    # Bound working memory. 200 ms filter halos; all centroids use the sample grid.
    for a in range(0, n, 2000):
        b = min(n, a+2000)
        left, right = max(a-20, 0), min(b+20, n)
        buf = sosfiltfilt(sos, z[left*HOP:right*HOP])
        hf = buf[(a-left)*HOP:(b-left)*HOP].reshape(-1, HOP)
        peaks[a:b] = np.max(abs(hf), axis=1)
        energy = hf**2
        power[a:b] = energy.mean(1)
        moments[a:b] = energy @ (np.arange(HOP)/HOP**2)
    # Same positive prominence as silk_metrics._transient, then signed differences.
    floor = np.maximum(median_filter(peaks, 9), .02 * median_filter(rms, 9))
    prominence = np.maximum(0., 20*np.log10((peaks+1.e-10)/(floor+1.e-10)))
    return dict(rms=rms, hz=_pitch(y, n), power=power, moments=moments,
                prominence=prominence)


def _anchors(ref, valid):
    # Frozen guide only. A rising level or the onset of F0 near a voiced syllable.
    power = gaussian_filter1d(ref["rms"]**2, 1.)
    db = 10*np.log10(power+1.e-14)
    rise = (db-np.pad(db, (4, 0), mode="edge")[:-4]-3.)/9.
    onset = valid & ~np.r_[False, valid[:-1]]
    active = ref["rms"] > .025*np.percentile(ref["rms"], 97)
    score = np.maximum(onset, np.clip(rise, 0., 1.))*active*maximum_filter1d(valid, 13)
    p = find_peaks(score, height=.38, distance=9)[0]
    return [int(j) for j in p if 15 <= j <= len(valid)-18]


def _window(signal, j, v):
    a, b = j-4, j+8
    p = signal["power"][a:b]
    rms = float(np.sqrt(np.mean(signal["rms"][v:v+3]**2)))
    level = float(10*np.log10(max(1.e-16, p.mean()) / max(1.e-16, rms**2)))
    moment = np.dot(np.arange(-4, 8), p) + signal["moments"][a:b].sum()
    center = float(10*moment/p.sum()) if p.mean() > 1.e-16 else None
    return float(signal["prominence"][a:b].max()), rms, level, center


def _event(j, ref, valid, outputs, scales):
    # A reference-selected 30 ms local anchor 50–180 ms after the candidate attack.
    choices = [i for i in range(j+5, j+16) if valid[i:i+3].all()]
    v = max(choices, key=lambda i: np.sum(ref["rms"][i:i+3]**2)) if choices else j+5
    peak, rms, level, center = _window(ref, j, v)
    eligible = bool(choices and center is not None and level >= -32.)
    row = dict(frame=j, time_s=j/100., anchor_s=v/100., guide_level_db=level,
               guide_peak_db=peak, guide_center_ms=center, eligible=eligible)
    for k, signal in outputs.items():
        p, r, band, c = _window(signal, j, v)
        # A lost vowel must not create a spuriously huge consonant/vowel ratio.
        lost = bool(choices and (r < 1.e-6 or r < rms*scales[k]*10**(-18/20)))
        delta = band-level if eligible and not lost else None
        weak = delta is not None and delta < -6.
        timing = c-center if delta is not None and c is not None and band >= -45 else None
        row[k] = dict(signed_db=p-peak, legacy_db=max(p-peak, 0.), level_delta_db=delta,
                      centroid_delta_ms=timing, anchor_lost=lost, weak_risk=weak,
                      strong_risk=delta is not None and delta > 6.)
    return row


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def _summary(events, key, pitch):
    items = [e[key] for e in events]
    values = np.array([e["signed_db"] for e in items])
    levels = np.array([e["level_delta_db"] for e in items if e["level_delta_db"] is not None])
    times = np.array([e["centroid_delta_ms"] for e in items if e["centroid_delta_ms"] is not None])
    n = int((pitch != 0).sum())
    hit = int((pitch == 1).sum())
    return dict(count=len(items), legacy_p90_db=float(np.percentile(np.maximum(0., values), 90)) if len(items) else None,
                signed_mean_db=_mean(values), abs_mean_db=_mean(abs(values)),
                over_6db=int((values > 6).sum()), under_minus6db=int((values < -6).sum()),
                level_n=len(levels), level_mae_db=_mean(abs(levels)),
                weak_risk_count=int((levels < -6).sum()), strong_risk_count=int((levels > 6).sum()),
                anchor_lost_count=sum(e["anchor_lost"] for e in items),
                timing_n=len(times), timing_mae_ms=_mean(abs(times)), timing_bias_ms=_mean(times),
                reference_frames=n, matched_frames=hit, missed_frames=int((pitch == 3).sum()),
                off_pitch_frames=int((pitch == 2).sum()), pitch_hit_pct=100*hit/n if n else None)


def _paired(events, a="A", b="B"):
    ret = {}
    for name in ("level_delta_db", "centroid_delta_ms", "signed_db"):
        same = [row for row in events if row[a][name] is not None and row[b][name] is not None]
        ret[name] = dict(common_n=len(same), excluded=len(events)-len(same),
                         **{k:_mean([abs(e[k][name]) for e in same]) for k in (a,b)})
    both_zero = [e for e in events if e[a]["legacy_db"] == e[b]["legacy_db"] == 0]
    ret["legacy_both_zero"] = len(both_zero)
    ret["legacy_zero_separated_1db"] = sum(abs(e[a]["signed_db"]-e[b]["signed_db"]) > 1.
                                          for e in both_zero)
    ret["legacy_zero_level_n"] = sum(all(e[k]["level_delta_db"] is not None for k in (a,b))
                                     for e in both_zero)
    return ret


def evaluate(guide, dry, *, other=None, pitch=5, points=None, segment_s=20, include_frames=False,
             legacy_edges=False):
    """Aligned floating point arrays at 44.1 kHz. Optional points are 10 ms frame indices.

    Each event has a signed prominence error, a level delta relative to a common
    following anchor, and a high-band centroid lag. The latter two use None when
    ambiguous. A and B always refer to dry and other respectively.
    """
    tracks = {"guide":_mono(guide), "A":_mono(dry)}
    if other is not None:
        tracks["B"] = _mono(other)
    size = len(tracks["guide"])
    if any(len(y) != size for y in tracks.values()):
        raise ValueError("音轨长度不一致，不允许补齐缺失片段或截短")
    if not np.isfinite(pitch) or abs(pitch) > 24 or not isinstance(segment_s, int) or segment_s <= 0:
        raise ValueError("请指定合理的半音数和正整数分段秒数")
    features = {k:_features(y) for k,y in tracks.items()}
    ref = features.pop("guide")
    valid = (ref["hz"] > 75) & (ref["rms"] > .07*np.percentile(ref["rms"], 97))
    if legacy_edges:
        valid[:10] = valid[-10:] = False
    if not valid.any():
        raise ValueError("没有可测的导唱有声帧")
    n = len(valid)
    point_source = "guide" if points is None else "fixed"
    raw = _anchors(ref, valid) if points is None else list(points)
    if any(not isinstance(j,(int,np.integer)) or j < 15 or j > n-18 for j in raw) or raw != sorted(set(raw)):
        raise ValueError("候选字头需严格递增，且保留分析窗边界")
    points = [int(j) for j in raw]
    scales = {k:float(np.median(v["rms"][valid])/np.median(ref["rms"][valid])) for k,v in features.items()}
    events = [_event(j, ref, valid, features, scales) for j in points]
    codes = {}
    for k, x in features.items():
        err = 1200*np.log2(np.maximum(x["hz"], 1.) / np.maximum(ref["hz"], 1.)) - pitch*100
        codes[k] = np.select([~valid, x["hz"] <= 75, abs(err) <= 50], [0, 3, 1], default=2)
    def stats(events_in, a, b):
        return {k:_summary(events_in, k, p[a:b]) for k,p in codes.items()}
    segments = []
    for left in range(0, n, segment_s*100):
        right = min(n, left+segment_s*100)
        subset = [r for r in events if left <= r["frame"] < right]
        segments.append(dict(start_s=left/100, end_s=min(right/100, size/SR),
                             summary=stats(subset, left, right)))
    result = dict(samples=size, duration_s=size/SR, frames_10ms=n, semitones=float(pitch),
                  point_source=point_source,
                  legacy_edges=legacy_edges,
                  summary=stats(events, 0, n), events=events, segments=segments)
    if other is not None:
        result["paired"] = _paired(events)
    if include_frames:
        result["frames"] = dict(time_s=np.arange(n)/100, guide_hz=ref["hz"],
                                **{k+"_hz":v["hz"] for k,v in features.items()},
                                **{k+"_code":v for k,v in codes.items()})
    return result


def _historic_song(old):
    idx = str(old["index"])
    base = LOG / "架构05-声源与乐句" / "八首对照"
    now = LOG / "架构06-咬字与声源" / "八首对照"
    inputs = (LOG/"饱满度实验"/"work" if old["index"] < 4 else base/"inputs") / idx
    info = _read(now/"work"/idx/"metrics.json")
    if any(info[k] != old[k] for k in ("title", "start", "pitch")):
        raise ValueError("历史音源时标不符")
    check = inputs/"guide_check.json"
    use_checked = check.exists() and _read(check)["choice"] != "original"
    guide = _load(inputs/("checked.wav" if use_checked else "dry.wav"))
    if hashlib.sha256(np.ascontiguousarray(guide)).hexdigest() != info["stems"]["dry"]:
        raise ValueError("历史导唱指纹不符")
    guide = guide[4*SR:20*SR]
    stems = []
    for tag, folder in (("D",base), ("E",now)):
        f = folder / "site" / "audio" / idx / (tag+"_dry.wav")
        if _sha(f) != old["files"][tag]["sha256"]:
            raise ValueError("历史干声音频指纹不符")
        stems.append(_load(f)[:,0])  # Original analysis uses left channel after independent dither.
    r = evaluate(guide, stems[0], other=stems[1], pitch=old["pitch"],
                 points=[round(100*s) for s in old["offsets"]], legacy_edges=True)
    for src, label in (("A","D"),("B","E")):
        prev = old["results"][label]
        peaks = [e[src]["legacy_db"] for e in r["events"]]
        if not np.allclose(peaks, prev["excess_db"], rtol=0, atol=.002) or abs(
                r["summary"][src]["pitch_hit_pct"]-prev["within_50_cents_pct"])>.001:
            raise ValueError(f"无法复现 {old['title']} {label} 的单向突起量或音高测量")
    for e in r["events"]:
        e["song_s"] = old["start"] + e["time_s"]
    return dict(title=old["title"], start_s=old["start"], guide_sha256=info["stems"]["dry"],
                dry_sha256={k:old["files"][k]["sha256"] for k in "DE"}, **r)


def history():
    file = LOG/"架构06-咬字与声源"/"八首对照"/"五版复核.json"
    songs = [_historic_song(old) for old in _read(file)["songs"]]
    events = [e for row in songs for e in row["events"]]
    if len(songs) != 8 or len(events) != 208:
        raise ValueError("历史固定窗口数量不符")
    paired = _paired(events)
    if paired["legacy_both_zero"] != 103:
        raise ValueError("旧版双零计数变化")
    both_zero = [e for e in events if e["A"]["legacy_db"] == e["B"]["legacy_db"] == 0]
    summary = {}
    for k in "AB":
        m = [row["summary"][k] for row in songs]
        def mean_field(key):
            return _mean([v[key] for v in m if v[key] is not None])
        summary[k] = {name:mean_field(name) for name in
                      ("abs_mean_db", "signed_mean_db", "pitch_hit_pct", "level_mae_db", "timing_mae_ms")}
        for name in ("weak_risk_count", "strong_risk_count", "anchor_lost_count",
                     "level_n", "timing_n", "under_minus6db", "over_6db"):
            summary[k][name] = sum(v[name] for v in m)
        summary[k]["legacy_p90_db"] = float(np.percentile([e[k]["legacy_db"] for e in events],90))
        summary[k]["weak_on_both_zero"] = sum(e[k]["weak_risk"] for e in both_zero)
    return dict(labels={"A":"历史 D", "B":"历史 E"}, source_sha256=_sha(file),
                summary=summary, paired=paired, songs=songs)


def whole():
    base = LOG/"制作04-整曲融合"
    shared = base/"共享输入"
    meta = _read(shared/"参数.json")
    guide = shared/"guide.npy"
    dry = shared/"dry.npy"
    reports = list((base/"H").glob("*/处理记录.json"))
    if len(reports) != 1:
        raise ValueError("缺少唯一的整曲 H 制作记录")
    row = _read(reports[0])
    accepted = _read(LOG/"架构06-咬字与声源"/"独立重训"/"权重验收.json")
    if not (row["full_song"] and row["offset_seconds"] == 0 and row["voice_preset"] == "stage06"
            and row["input_sha256"] == _sha(SOURCE) == SOURCE_SHA
            and accepted["ok"] and row["model_sha256"] == accepted["weights"]
            and row["index_sha256"] == accepted["index"] and row["index_rate"] == .52
            and row["auto_guide"] and row["lift"] and row["mix_mode"] == "fusion"
            and row["voice_semitones"] == row["backing_semitones"] == meta["steps"] == 5
            and meta["files"]["guide"] == _sha(guide) and meta["files"]["dry"] == _sha(dry)):
        raise ValueError("整曲导唱、E 版干声或音源不符")
    n = row["samples_per_channel"]
    g, d = _load(guide), _load(dry)
    if g.shape != (n,2) or d.shape != (n,) or n != SOURCE_SAMPLES:
        raise ValueError("须保留《浪漫血液》整曲时间轴")
    r = evaluate(g, d, pitch=5, include_frames=True)
    return dict(title="浪漫血液", labels={"A":"E 版整曲混音前干声"}, source_sha256=SOURCE_SHA,
                production_sha256=_sha(reports[0]), model_sha256=accepted["weights"],
                index_sha256=accepted["index"], guide_sha256=meta["files"]["guide"],
                dry_sha256=meta["files"]["dry"], **r)


def _table(report):
    archive = "songs" in report
    labels = report.get("labels", {})
    lines = ["# "+("历史 D/E 字头复核" if archive else report.get("title", "")+"整曲字头与基频诊断"), "",
             "按导唱定位，所有版本共用时间窗。数值仅用来定位复听，不能直接衡量歌词准确率或自然度。", ""]
    if archive:
        lines += ["8 首已有选段，沿用 208 个原始位置。旧指标中有 103 处两版均为零，不代表两版相同。"
                  "绝对误差和音高命中率逐曲等权，P90 汇总全部候选位置，计数为总数。", ""]
    else:
        how = "从导唱自动检测到" if report["point_source"] == "guide" else "使用预先指定的"
        lines += [f"时长 {report['duration_s']:.4f} 秒，{report['samples']} 个采样点，移调 {report['semitones']:+g} 个半音。"
                  f"{how} {len(report['events'])} 个候选位置。按整曲计算，分段仅做统计。", ""]
    lines += ["| 音轨 | 旧突起 P90 dB | 双向突起平均绝对差 dB | 相对强度平均绝对差 dB | 弱 / 强 / 可测 | 高频重心平均绝对差 ms | 重心可测数 | 音高命中率 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        return "—" if v is None else f"{v:.2f}"
    for k, item in report["summary"].items():
        lines.append(f"| {labels.get(k,k)} | {fmt(item['legacy_p90_db'])} | {fmt(item['abs_mean_db'])} | "
                     f"{fmt(item['level_mae_db'])} | {item['weak_risk_count']} / {item['strong_risk_count']} / {item['level_n']} | "
                     f"{fmt(item['timing_mae_ms'])} | {item['timing_n']} | {fmt(item['pitch_hit_pct'])}% |")
    lines += ["", "双向突起为输出减导唱。下表区分突起误差和相对强度风险，二者采用不同的电平参照。", "",
              "| 音轨 | 平均偏差 dB | 突起低于 −6 dB | 突起高于 +6 dB | 后续参照丢失 |",
              "|---|---:|---:|---:|---:|"]
    for k, item in report["summary"].items():
        lines.append(f"| {labels.get(k,k)} | {fmt(item['signed_mean_db'])} | "
                     f"{item['under_minus6db']} | {item['over_6db']} | {item['anchor_lost_count']} |")
    if "paired" in report:
        p = report["paired"]
        lines += ["", f"旧突起量同时为零的窗口有 {p['legacy_both_zero']} 处，"
                  f"其中 {p['legacy_zero_separated_1db']} 处的双向突起相差超过 1 dB。"
                  f"相对强度可配对 {p['level_delta_db']['common_n']} 处，"
                  f"高频重心可配对 {p['centroid_delta_ms']['common_n']} 处。"
                  "逐位置配对误差见 JSON 的 paired。不可测值保留为空。"]
    if archive:
        d, e = (report["summary"][k]["weak_on_both_zero"] for k in "AB")
        lines += [f"其中 {p['legacy_zero_level_n']} 个双零窗口可比较相对强度，"
                  f"D 有 {d} 处、E 有 {e} 处偏弱，需复听核查。", "",
                  "## 逐曲复核", "",
                  "| 曲目 | 字头数 | 突起绝对差 D / E (dB) | 相对强度绝对差 D / E (dB) | 重心绝对差 D / E (ms) |",
                  "|---|---:|---:|---:|---:|"]
        for song in report["songs"]:
            row = song["summary"]
            cells = [" / ".join(fmt(row[k][field]) for k in "AB")
                     for field in ("abs_mean_db", "level_mae_db", "timing_mae_ms")]
            lines.append(f"| {song['title']} | {row['A']['count']} | " + " | ".join(cells) + " |")
    else:
        lines += ["", "## 全曲分段", "",
                  "| 区间 (秒) | 音轨 | 字头数 | 弱 / 强 / 可测 | 重心绝对差 ms | 音高命中 / 有声帧 |",
                  "|---|---|---:|---:|---:|---:|"]
        for seg in report["segments"]:
            for k, m in seg["summary"].items():
                lines.append(f"| {seg['start_s']:.2f}–{seg['end_s']:.2f} | {labels.get(k,k)} | {m['count']} | "
                             f"{m['weak_risk_count']} / {m['strong_risk_count']} / {m['level_n']} | "
                             f"{fmt(m['timing_mae_ms'])} | {m['matched_frames']} / {m['reference_frames']} |")
    lines += ["", "## 口径", ""]
    if report.get("point_source") == "guide":
        lines += ["- 自动候选为导唱有声起点或邻近有声段的响度上升峰，两次检测至少相距 90 ms。"
                  "自动候选可能覆盖换气、元音或分离残留，不能当作已标注音节。"]
    lines += [
              "- 每 10 ms 取 4–14 kHz 峰值相对局部 90 ms 中位数的突起。字头前 40 ms 至后 80 ms 内，各版最大突起减导唱最大突起，保留正负。旧指标将负数截为零。低于导唱不一定表示辅音缺失。",
              "- 辅助强度取该窗内高频均方根相对后续 50–180 ms 内最强连续 30 ms 导唱有声位置的宽带均方根。全版本沿用同一后续位置。导唱比值至少 −32 dB 才检查。模型相对导唱低于 −6 dB 标记弱风险，高于 +6 dB 标记强风险。对齐全局电平后参照段降低超过 18 dB 单列为锚点丢失。",
              "- 高频能量重心按采样点计，正数表示滞后。模型比值低于 −45 dB 时不计算时差。重心不等于真实音素边界。阈值只用来筛选待复听处，气声、原唱发音、分离残留都可能影响结果。",
              "- 音高按 10 ms Praat 自相关法计算，导唱频率高于 75 Hz 且电平高于第 97 百分位的 7%。"
              + ("历史复核沿用首尾各 100 ms 音高边界保护。" if archive or report.get("legacy_edges") else
                 "首尾完整计帧，字头仅在上下文足够时评估。")
              + "导唱移调后 ±50 音分内命中，漏检计入分母。帧表代码 0 为非参考帧，1 命中，2 偏音，3 未检测到。"]
    return "\n".join(lines)+"\n"


def save(report, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp)
        payload = {k:v for k,v in report.items() if k != "frames"}
        payload["analysis_sha256"] = _sha(Path(__file__))
        (stage/"逐项.json").write_text(json.dumps(payload, allow_nan=False, indent=2, ensure_ascii=False)+"\n","utf8")
        (stage/"说明.md").write_text(_table(payload),"utf8")
        if "frames" in report:
            cols = report["frames"]
            with (stage/"逐帧.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols.keys())
                w.writerows(zip(*cols.values(), strict=True))
        for name in stage.iterdir():
            name.replace(folder/name.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", action="store_true")
    mode.add_argument("--whole", action="store_true")
    mode.add_argument("--guide", type=Path)
    parser.add_argument("--dry", type=Path)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--pitch", type=float, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.guide:
        if not args.dry:
            parser.error("--guide 需同时提供 --dry")
        names = {"guide":args.guide, "A":args.dry}
        if args.other:
            names["B"] = args.other
        r = evaluate(_load(args.guide), _load(args.dry),
                     other=_load(args.other) if args.other else None, pitch=args.pitch, include_frames=True)
        r["labels"] = {k:k for k in r["summary"]}
        r["inputs"] = {k:dict(name=p.name,sha256=_sha(p)) for k,p in names.items()}
        out = "自定义"
    else:
        if args.dry or args.other or args.pitch != 5:
            parser.error("归档和固定基准使用已冻结的配置")
        r = history() if args.history else whole()
        out = "历史八首" if args.history else "浪漫血液"
    folder = args.out or OUT/out
    save(r, folder)
    print(folder)
    print(json.dumps(r["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
