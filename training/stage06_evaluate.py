"""CPU-only, fixed-window diagnostics for the eight archived A–D and new E dry vocals."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1")

import numpy as np
from scipy.ndimage import binary_opening, maximum_filter1d, minimum_filter1d

from assets import ROOT, digest
from cover import audio
from training import harmonic_metrics as hm, onset_ablation as ab, phase4_guide
from training import phase4_metrics as old, silk_metrics as silk
from training.body_inputs import LENGTH, SR, read
from training.longrun import atomic
from training.sep_render import load_wav
from training.verify_ballads import require


BASE = ROOT / "训练记录" / "架构06-咬字与声源" / "八首对照"
OUT = BASE / "五版复核.json"
KEYS = "ABCDE"
ENGLISH = (3.20, 13.60)
WORDS = ("开", "记", "很")


def dry(site, index, key, receipt):
    name = key + "_dry"
    path = site / "audio" / str(index) / (name + ".wav")
    check = receipt["checks"]["files"][name]
    gain = float(receipt["gain_db"][name])
    require(digest(path) == check["sha256"] and np.isfinite(gain), f"{path} 摘要或增益不符")
    y = load_wav(path, SR*LENGTH, "PCM_24")
    # Both channels are the same performance, independently dithered to 24 bits.
    require(np.max(abs(y[:, 0]-y[:, 1])) < 1e-6, f"{name} 不是双声道单声源干声")
    level = audio.loudness(y)
    require(abs(level-check["lufs"]) < .025 and np.isfinite(check["dbtp"]) and check["dbtp"] <= -1,
            f"{path} 响度或峰值异常")
    # Preserve the exact phase4_metrics left-channel convention for the legacy check.
    return y[:, 0].copy(), dict(sha256=check["sha256"], gain_db=gain, lufs=level)


def compare_words(waves, gains, guide):
    """Gain cancels in a within-track ratio. Undo it for between-track vowel levels."""
    scores = {k: ab.measure(y) for k, y in waves.items()}
    result = []
    for i, word in enumerate(WORDS):
        ref = guide[i]
        base = scores["D"][i]["vowel_db"] - gains["D"]
        values = {}
        for k, score in scores.items():
            value = score[i]
            values[k] = dict(excess_db=value["bands"][0]-ref["bands"][0],
                             centroid_delta_ms=value["centroid_ms"]-ref["centroid_ms"],
                             vowel_vs_D_db=value["vowel_db"]-gains[k]-base)
        result.append(dict(word=word, consonant_s=[x/100 for x in ab.STARTS[i]],
                           vowel_s=[x/100 for x in ab.VOWELS[i]], results=values))
    return result


def english(waves, offsets, anchor):
    result = []
    peaks = {k: old.spikes(y) for k, y in waves.items()}
    for t in ENGLISH:
        i = offsets.index(t)
        a = round(t*100)-4
        values = {}
        for key, tr in peaks.items():
            pos = a + int(np.argmax(tr[a:a+12]))
            signed = float(tr[pos]) - anchor[i]
            values[key] = dict(peak_s=pos/100, peak_db=float(tr[pos]), signed_db=signed,
                               excess_db=max(0., signed))
        result.append(dict(offset_s=t, guide_peak_db=anchor[i], results=values))
    return result


def pitch_and_tone(guide, waves, shift):
    """All versions share the guide denominator for pitch and matched frames for spectral ratios."""
    ref_hz = silk._pitch(guide)
    rms = audio.rms10(guide)
    anchor = np.percentile(rms, 97)
    ref = (ref_hz > 75) & (rms > .07*anchor)
    ref[:10] = ref[-10:] = False
    require(ref.sum() >= 100, "有效导唱不足一秒")
    target = ref_hz*2**(shift/12)
    stable = minimum_filter1d(ref, 9) & (rms > .08*anchor)
    stable &= maximum_filter1d(ref_hz, 5) < minimum_filter1d(ref_hz, 5)*2**(1.5/12)
    pitches, errors, levels, rows = {}, {}, {}, {}
    for k, y in waves.items():
        hz = pitches[k] = silk._pitch(y)
        levels[k] = audio.rms10(y)
        cents = errors[k] = 1200*np.log2(np.maximum(hz, 1)/np.maximum(ref_hz, 1))-100*shift
        close = ref & (hz > 75) & (abs(cents) <= 50)
        rows[k] = dict(within_50_cents_pct=round(float(100*close.sum()/ref.sum()), 3),
                       undetected_s=int((ref & (hz <= 75)).sum())/100)
    common = stable.copy()
    for k in waves:
        loud = levels[k] > .06*np.percentile(levels[k], 97)
        ok = (pitches[k] > 75) & loud & (abs(errors[k]) <= 50) & (abs(errors[k]-errors["D"]) <= 25)
        common &= minimum_filter1d(ok, 5)

    # Two distinct proxies: quiet *pitched* inter-harmonic energy, and soft
    # *unpitched* activity near singing. Do not identify either as a known breath.
    quiet = common & (rms <= np.percentile(rms[ref], 25))
    hiss = hm._spectra(guide, ref_hz)[2]
    soft = ((maximum_filter1d(ref_hz, 9) <= 75) & (maximum_filter1d(ref, 101) > 0)
            & (rms > .02*anchor) & (rms < .25*anchor) & (hiss > .03))
    soft[:10] = soft[-10:] = False
    soft = binary_opening(soft, structure=np.ones(6, bool))
    bands = {"low": target < hm.C4, "middle": (target >= hm.C4) & (target < hm.G4),
             "high": target >= hm.G4}
    samples = {}
    for k, y in waves.items():
        harmonics, _, _ = hm._spectra(y, pitches[k])
        body, balance = hm._balances(harmonics)
        metrics = {}
        for name, band in bands.items():
            metrics[name+"_h2_4_vs_h1_db"] = body[common & band]
            metrics[name+"_h1_4_vs_h5_8_db"] = balance[common & band]
        if quiet.any():
            noise = silk._periodic(y, pitches[k], common)[1]
            metrics["quiet_voiced_gap_db"] = noise[quiet]
        else:
            metrics["quiet_voiced_gap_db"] = np.empty(0)
        # Remove each file's gain by referencing its own level at the same voiced times.
        metrics["soft_unvoiced_level_db"] = 20*np.log10(np.maximum(levels[k][soft], 1e-7)
                                                       / np.median(levels[k][ref]))
        samples[k] = metrics
    support = dict(reference_s=int(ref.sum())/100, stable_s=int(stable.sum())/100,
                   common_s=int(common.sum())/100,
                   stable_by_register_s={k: int((stable & v).sum())/100 for k, v in bands.items()})
    return rows, samples, support


def paired(samples):
    """Median of framewise differences on an identical timeline, not difference of medians."""
    out = {}
    for metric, baseline in samples["D"].items():
        valid = len(baseline) >= 10
        out[metric] = dict(seconds=len(baseline)/100, results={})
        for k, series in samples.items():
            x = series[metric]
            require(x.shape == baseline.shape and np.isfinite(x).all(), "配对频谱数据无效")
            out[metric]["results"][k] = dict(median_db=float(np.median(x)) if valid else None,
                                            vs_D_db=float(np.median(x-baseline)) if valid else None)
    return out


def verify_archive(row, previous):
    require(row["title"] == previous["title"] and row["offsets"] == previous["offsets"],
            "历史对照曲目或时标不符")
    for k in "ABCD":
        actual, archived = row["results"][k], previous["results"][k]
        for name in ("excess_db", "contour_error_db", "within_50_cents_pct"):
            require(np.shape(actual[name]) == np.shape(archived[name])
                    and np.allclose(actual[name], archived[name], atol=.002, rtol=0),
                    f"不能复现历史指标 {k} {name}")


def evaluate(i, previous):
    meta, signals = phase4_guide.load(i)
    archive = read(old.BASE / "work" / str(i) / "metrics.json")
    current = read(BASE / "work" / str(i) / "metrics.json")
    require(all(archive[k] == current[k] == meta[k] for k in ("title", "start", "source", "stems", "duration"))
            and archive["pitch"] == current["pitch"] and archive["duration"] == LENGTH,
            "新旧导唱、时间轴或移调不一致")
    waves, files = {}, {}
    for k in KEYS:
        site, receipt = (BASE / "site", current) if k == "E" else (old.SITE, archive)
        waves[k], files[k] = dry(site, i, k, receipt)
    levels = [v["lufs"] for v in files.values()]
    require(max(levels) - min(levels) <= .025, "五版干声未等响")
    guide = signals["dry"][old.CORE].mean(1)
    windows = old.attack_windows(archive["plans"]["D"]["articulation"]["points"])
    require(windows, "缺少导唱起音时标")
    offsets = [(s.start+4)/100 for s in windows]
    peaks, profile = old.spikes(guide), old.outlines(guide)
    anchor = [float(peaks[s].max()) for s in windows]
    pitch, samples, support = pitch_and_tone(guide, waves, archive["pitch"])
    results = {k: dict(**old.measures(y, windows, anchor, profile), **pitch[k]) for k, y in waves.items()}
    row = dict(index=i, title=meta["title"], start=meta["start"], pitch=archive["pitch"], files=files,
               offsets=offsets, results=results, support=support, tone=paired(samples))
    verify_archive(row, previous)
    if i == 3:
        ref = read(ab.OUT / "消融数据.json")
        require(ref["source"] == meta["source"] and ref["consonants"] == list(map(list, ab.STARTS))
                and ref["vowels"] == list(map(list, ab.VOWELS)), "搁浅回归窗口或源文件变化")
        row["words"] = compare_words(waves, {k: v["gain_db"] for k, v in files.items()}, ref["guide"])
        check = read(ab.OUT / "配对复核.json")["archived_db"]
        for k in "ABCD":
            vals = [w["results"][k]["excess_db"] for w in row["words"]]
            require(np.allclose(vals, check[k], atol=.005, rtol=0), f"搁浅历史辅音比例复核失败 {k}")
    if i == 7:
        row["english"] = english(waves, offsets, anchor)
    return row, samples


def summarize(songs):
    table = {}
    for k in KEYS:
        rows = [s["results"][k] for s in songs]
        peaks = np.concatenate([r["excess_db"] for r in rows])
        errors = np.concatenate([r["contour_error_db"] for r in rows])
        table[k] = dict(attack_count=len(peaks), p90_excess_db=float(np.percentile(peaks, 90)),
                        over_6db=int((peaks > 6).sum()), contour_error_db=float(errors.mean()),
                        pitch_pct=float(np.mean([r["within_50_cents_pct"] for r in rows])),
                        undetected_s=round(sum(r["undetected_s"] for r in rows), 2))
    return table


def run(*, write=True):
    archived = read(old.BASE / "字头复核.json")["songs"]
    songs, arrays = [], []
    for i, previous in zip(range(8), archived, strict=True):
        row, samples = evaluate(i, previous)
        row["summary"] = summarize([row])
        songs.append(row)
        arrays.append(samples)
        print(i, row["title"], len(row["offsets"]), flush=True)
    merged = {k: {m: np.concatenate([s[k][m] for s in arrays]) for m in arrays[0][k]} for k in KEYS}
    summary = summarize(songs)
    others = summarize([s for s in songs if s["index"] != 3])
    require(summary["A"]["attack_count"] == 208 and others["A"]["attack_count"] == 185,
            "八首固定窗口数量不符")
    result = dict(code=digest(Path(__file__)), summary=summary, other_seven=others, tone=paired(merged),
                  words=songs[3]["words"], english=songs[7]["english"], songs=songs, notes=[
        "沿用旧导唱和 208 个候选字头。峰值、轮廓按字头合并，音高按歌曲等权。未检出音高计入失败。",
        "批量突起量减去同窗导唱突起量并截断负值。英文另留有符号差。搁浅三字则比较辅音 4–14 kHz 与随后元音宽带能量的比例，保留正负号。",
        "能量重心差为负表示提前。元音电平相对 D 已扣各轨等响增益。搁浅和英文两处均参与过调试。",
        "低音低于 C4，中音 C4 到 G4 以下，高音 G4 起，均按移调目标划分。比较五版均稳定且音高匹配的同帧谐波比例。比例变化不等同于饱满度。",
        "quiet_voiced_gap_db 为导唱较轻的稳定音上，输出 4–10 kHz 谐波间能量占总能量的估计。soft_unvoiced_level_db 为邻近歌声的弱无音高区间相对有声中位电平。",
        "气息代理可能包括擦音、伴奏残留、噪声或分离痕迹。按共享帧合并，少于 100 ms 记为 null。声学指标不能判断歌词、气息或听感优劣。"])
    if write:
        atomic(OUT, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="复算已有报告，不写文件")
    args = parser.parse_args()
    report = run(write=not args.check)
    if args.check:
        require(report == read(OUT), "复算结果与存档不同")
    print(json.dumps({k: report[k] for k in ("summary", "words", "english")}, ensure_ascii=False, indent=2))
    print(OUT)
