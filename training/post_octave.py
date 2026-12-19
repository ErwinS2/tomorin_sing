"""Run python -m training.post_octave, or add --audit for read-only CPU verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import correlate, welch

from assets import ROOT, digest
from cover import audio
from training import mandarin, octave20, thermal
from training.longrun import atomic
from training.verify_ballads import SCOPES, check_song, observations, read, require, summarize

OUT = ROOT / "输出" / "后移调对照"
WORK = ROOT / "训练记录" / "后移调对照"
STEPS = {"direct": 12, "split": "octave", "fixed": "octave9", "post": "post12"}
ARMS = tuple(STEPS)
LABELS = ("模型直升 12", "自动分担", "模型 9 后升 3", "原调生成后升 12")
OLD = {"direct": "directNew", "split": "splitNew"}
EXPECTED = ("59d4c889c0d9279e9ed846054db2b6ff922694f51d95faa574a6e4873f7f5296",
            "214d457225a930c93a7c680c8d5d1bfc2d491c5d361c8deeda5bd11de723b20c")
TITLES = (*octave20.EXCERPTS, *octave20.EXTRA)


def check_plans(plans, ref):
    require(set(plans) == set(ARMS), "四路移调记录不完整")
    for key, plan in plans.items():
        rvc = plan["rvc_semitones"]
        require(plan["voice_semitones"] == 12 and not plan["backing_semitones"]
                and 0 <= rvc <= 12 and rvc + plan["vocal_post_semitones"] == 12,
                f"{key} 人声或伴奏调性不符")
        if key in OLD:
            require(plan == ref["plans"][OLD[key]], f"{key} 移调方案与旧组不符")
        if key != "split":
            require(rvc == {"direct": 12, "fixed": 9, "post": 0}[key], f"{key} 分担比例不符")
    for key in ("direct", "fixed", "post"):
        require(plans["split"] != plans[key], f"split 与 {key} 移调相同，停止发布重复盲听版本")


def convert(session, guide, backing, step):
    mandarin.yield_to_studio()
    thermal.pause_if_hot(block=True)
    result = session.convert(guide.copy(), backing.copy(), step, keys=("pure20",))
    require(result is not None, "指定曲段有效人声不足，禁止改段")
    (mix,), scores, info = result
    require(mix.shape == (mandarin.LENGTH * mandarin.SR, 2), "试听长度或声道数不符")
    return mix, scores["pure20"], info


def render(session, row, ref, guide, backing):
    mixes = []
    row.update(plans={}, praat={})
    for key, step in STEPS.items():
        mix, scores, info = convert(session, guide, backing, step)
        if key == "split" and not info["pitch_plan"]["vocal_post_semitones"]:
            mix, scores, info = convert(session, guide, backing, "octave9")
        row["plans"][key] = info["pitch_plan"]
        row["praat"][key] = scores
        cleanup = {k: v for k, v in info.items() if k != "pitch_plan"}
        require(row.setdefault("guide", cleanup) == cleanup, "四路导唱处理不一致")
        mixes.append(mix)
    check_plans(row["plans"], ref)
    row["target_lufs"] = mandarin.match_loudness(mixes)
    return mixes


def alignment(wav, backing):
    """Room reflections differ, while the stereo backing should stay at sample zero."""
    a, b = wav[:, 0] - wav[:, 1], backing[:, 0] - backing[:, 1]
    center = len(b) - 1
    margin = min(center, mandarin.SR // 10)
    corr = correlate(a, b, method="fft")[center - margin:center + margin + 1]
    lag = int(corr.argmax()) - margin
    strength = float(corr[margin] / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))
    require(lag == 0 and strength > .5, f"伴奏声道差对齐异常，延迟 {lag} 采样，相关系数 {strength:.3f}")
    return dict(lag_samples=lag, side_correlation=strength)


def verify(folder, row, original, ref, backing):
    check_plans(row["plans"], ref)
    for scope in SCOPES:
        observations(row, scope, keys=ARMS)
    spread, peak = check_song(folder, row, {k: EXPECTED for k in ARMS}, keys=ARMS)
    checks = dict(spread_lu=spread, max_dbtp=peak, alignment={}, replay={})
    for key in ARMS:
        wav, _ = sf.read(folder / (key + ".wav"), dtype="float32", always_2d=True)
        checks["alignment"][key] = alignment(wav, backing[mandarin.CORE])
        if key in OLD:
            old = OLD[key]
            path = original / (old + ".wav")
            require(row["praat"][key] == ref["praat"][old], f"{key} 干声音准与旧组不同")
            require(digest(path) == ref["hashes"][old], f"{key} 旧组试听校验失败")
            published, sr = sf.read(path, dtype="float32", always_2d=True)
            require(sr == mandarin.SR and published.shape == wav.shape, "旧组试听格式不符")
            # A new shared peak ceiling can change only the global gain.
            gain = np.sum(wav * published, dtype=np.float64) / np.sum(wav ** 2, dtype=np.float64)
            err = float(np.linalg.norm(published - gain * wav) / np.linalg.norm(published))
            require(gain > 0 and err < .001, f"{key} 对齐增益后波形残差过大，{err:.6g}")
            checks["replay"][key] = dict(praat_equal=True, relative_error=err,
                                         published_sha256=ref["hashes"][old])
    return checks


def fingerprints(guide, backing):
    require(guide.shape == backing.shape == (mandarin.WINDOW * mandarin.SR, 2), "分轨窗口不完整")
    return {k: hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
            for k, x in (("guide", guide), ("backing", backing))}


def song(session, artist, title, start, source, guide, backing):
    name = artist + " - " + title
    original, folder = octave20.OUT / name, OUT / name
    ref = read(original / "对照.json")
    row = dict(artist=artist, title=title, source=source, start=start, duration=mandarin.LENGTH,
               pitch=12, rate=mandarin.RATE, room=.08)
    require(all(ref[k] == v for k, v in row.items()), f"{title} 曲段或设置与原对照不符")
    for key in OLD.values():
        old = ref["models"][key]
        require((old["model"], old["index"]) == EXPECTED, f"{title} 原对照的模型或索引不符")
    row["pcm_sha256"] = fingerprints(guide, backing)
    row["models"] = {key: dict(session.identities["pure20"], label=label)
                     for key, label in zip(ARMS, LABELS, strict=True)}
    row["focus"] = "伴奏原调。留意高音厚度、尾音稳定性、齿音和换气声。"
    record = folder / "对照.json"
    if record.exists():
        try:
            cached = read(record)
            require(all(cached[k] == v for k, v in row.items()), "来源或参数变化")
            require(cached["checks"] == verify(folder, cached, original, ref, backing), "复核记录变化")
            return cached
        except (KeyError, ValueError, OSError) as exc:
            print(title, "重新生成本曲四版", exc, flush=True)

    mixes = render(session, row, ref, guide, backing)
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        row["hashes"] = {}
        for key, mix in zip(ARMS, mixes, strict=True):
            path = stage / (key + ".wav")
            audio.save(path, mix, final=True)
            row["hashes"][key] = digest(path)
        row["checks"] = verify(stage, row, original, ref, backing)
        for key in ARMS:
            (stage / (key + ".wav")).replace(folder / (key + ".wav"))
        atomic(record, row)
    return row


def summary(rows):
    pairs = tuple((key, "post", key) for key in ARMS[:-1])
    stats = summarize(rows, keys=ARMS, pairs=pairs)
    result = {}
    lines = ["# 后移调对照", "",
             f"{len(rows)} 首，每首 16 秒。微调 20+2、净索引、原调伴奏、相同导唱。"
             "四路先后分配给模型和保留共振峰的移调器，总计升 12 半音。",
             "按曲等权统计 Praat 干声落在目标 ±50 音分内的比例，漏检计入分母。"
             "目标 C5 及以上不足 0.5 秒的曲段只排除该项。检测不到音高不等于静音。", "",
             "| 音区 | 版本 | 曲数 | 命中率 | 检出率 | 各曲最长漏检均值 | 最长漏检 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scope, label in SCOPES.items():
        g = stats[scope]
        group = result[scope] = dict(songs=g["n"], seconds=round(g["seconds"], 2), means=g["means"],
                                     arms={}, pairs={a + "-" + b: d for (a, b), d in g["pairs"].items()})
        if not g["n"]:
            continue
        for k, arm in zip(ARMS, LABELS, strict=True):
            entries = [r["praat"][k][scope] for r in rows
                       if scope != "target_c5" or r["praat"][k][scope]["source_seconds"] >= .5]
            detection = float(np.mean([e["detected_pct"] for e in entries]))
            gaps = [e["longest_undetected_ms"] for e in entries]
            group["arms"][k] = dict(detected_pct=detection, mean_longest_ms=float(np.mean(gaps)),
                                    max_longest_ms=max(gaps))
            lines.append(f"| {label} | {arm} | {g['n']} | {g['means'][k]:.2f}% | {detection:.2f}% | "
                         f"{np.mean(gaps):.1f} ms | {max(gaps)} ms |")
    lines += ["", "## 各曲最高一成命中率", "",
              "| 歌名 | 自动分担（模型 + 后移调） | " + " | ".join(LABELS) + " |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        p = r["plans"]["split"]
        values = [f"{r['praat'][k]['upper_decile']['within_50_cents_pct']:.2f}%" for k in ARMS]
        lines.append(f"| {r['title']} | {p['rvc_semitones']} + {p['vocal_post_semitones']} | "
                     + " | ".join(values) + " |")
    lines += ["", "直升与自动分担的干声音准已逐曲复验。四版伴奏声道差互相关峰值均在零延迟。"
              "此项仅验证伴奏对齐。声音是否自然、饱满仍需盲听。", ""]
    return result, "\n".join(lines)


def spectrum(wav, backing):
    """Estimate the reverberant vocal, using only stereo differences to fit backing gain."""
    side = backing[:, 0] - backing[:, 1]
    power = np.sum(side ** 2)
    require(power > 1e-9, "单声道伴奏无法估算混响人声")
    gain = np.sum((wav[:, 0] - wav[:, 1]) * side) / power
    residual = (wav - gain * backing).mean(axis=1)
    hz, psd = welch(residual, fs=mandarin.SR, nperseg=2048)
    high = psd[(hz >= 5000) & (hz <= 12000)].sum()
    mid = psd[(hz > 250) & (hz < 5000)].sum()
    require(high > 0 and mid > 0, "人声频带能量不足")
    return float(10 * np.log10(high / mid)), audio.loudness(residual)


def audit():
    """Verify all existing WAVs and reports. Never call the renderer on a missing file."""
    rows = read(WORK / "实测.json")
    require(len(rows) == len(TITLES), "曲目尚未全部完成")
    stats, _ = summary(rows)
    require(json.loads(json.dumps(stats)) == read(WORK / "汇总.json"), "汇总数据与逐曲实测不符")
    print("估算带混响人声 5–12 kHz 相对 0.25–5 kHz 的能量比（dB）及响度（LUFS）")
    print("顺序为", "、".join(LABELS))
    results = []
    for title, row, item in zip(TITLES, rows, octave20.inputs(), strict=True):
        artist, name, start, source, guide, backing = item
        folder = OUT / (artist + " - " + name)
        original = octave20.OUT / folder.name
        require(row == read(folder / "对照.json") and title == name
                and item[:4] == tuple(row[k] for k in ("artist", "title", "start", "source"))
                and row["pcm_sha256"] == fingerprints(guide, backing), f"{title} 记录或缓存来源变更")
        checks = verify(folder, row, original, read(original / "对照.json"), backing)
        require(row["checks"] == checks, f"{title} 复核结果变化")
        bed = backing[mandarin.CORE].astype(float)
        fade = np.sin(np.linspace(0, np.pi / 2, round(.075 * mandarin.SR))) ** 2
        bed[:len(fade)] *= fade[:, None]
        bed[-len(fade):] *= fade[::-1, None]
        values = [spectrum(sf.read(folder / (k + ".wav"))[0], bed) for k in ARMS]
        results.append(values)
        print(title, " ".join(f"{ratio:.2f}/{level:.2f}" for ratio, level in values), flush=True)
    print(f"{len(rows) * len(ARMS)} 份通过复核。带混响人声的频带能量比仅供参考。")
    print("按曲均值（dB）", np.mean(results, axis=0)[:, 0].round(2))


def run():
    import torch
    from training import ballads

    os.environ.setdefault("RVC_THERMAL_GUARD", "1")
    torch.set_num_threads(4)
    paths, ids = ballads.bundle()
    require((ids["pure20"]["model"], ids["pure20"]["index"]) == EXPECTED, "微调 20+2 或净索引变更")
    session = mandarin.Session(bundle=(paths, ids))
    rows = []
    for i, (title, item) in enumerate(zip(TITLES, octave20.inputs(), strict=True), 1):
        require(item[1] == title, f"缺少既定缓存曲段 {title}")
        print(f"{i}/{len(TITLES)} {title}", flush=True)
        rows.append(song(session, *item))
        atomic(WORK / "实测.json", rows)
        print({k: rows[-1]["praat"][k]["upper_decile"]["within_50_cents_pct"] for k in ARMS}, flush=True)
    stats, report = summary(rows)
    atomic(WORK / "汇总.json", stats)
    (WORK / "后移调对照.md").write_text(report, encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="只读复核试听文件和频带能量，不生成音频")
    if parser.parse_args().audit:
        audit()
        raise SystemExit(0)
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run()
