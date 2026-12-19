"""Paired +5 architecture comparisons. Run with --root DIR [--all] [--audit]."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import soundfile as sf
import soxr
import torch

from assets import ROOT, digest
from cover import audio, conditioner
from training import compare163, mandarin as m, models5, select163, thermal
from training.longrun import atomic
from training.post_octave import alignment, fingerprints
from training.retrieval_similarity import speaker
from training.verify_ballads import SCOPES, check_song, observations, read, require, summarize


LABELS = {"A": "等步数微调基线", "B": "连续音高与清浊", "C": "相对能量", "D": "连续音高、清浊与相对能量"}
KEYS = tuple(LABELS)
MODES = dict(zip(KEYS, ("none", "pitch", "energy", "both")))
PAIRS = (("增加音高", "B", "A"), ("增加能量", "C", "A"), ("两者合用", "D", "A"),
         ("再加能量", "D", "B"), ("再加音高", "D", "C"))
PROFILE = dict(noise_scale=.66666, phrasing=False, synthesis_seed=2026)
INFERENCE = ("cover/voice.py", "cover/conditions.py", "cover/conditioner.py", "vendor/rvc/models.py",
             "cover/audio.py", "cover/guide_auto.py", "cover/mix_compressor.py", "cover/voice_body.py",
             "training/mandarin.py", "training/paired_check.py", "training/retrieval_similarity.py")


def bundle(root):
    index = select163.INDEX
    sha = digest(index)
    require(sha == read(select163.HOME / "训练配置.json")["index"], "163 段索引发生变化")
    if (root / "训练配置.json").exists():
        config = read(root / "训练配置.json")
        require(config["arms"] == MODES and config["index"] == sha, "训练版本或检索索引不符")
        require((root / "训练完成.json").exists(), "四个实验版本尚未训练完成")
        done = read(root / "训练完成.json")
    else:
        done = None  # An exported quartet may contain only the four inference files.
    paths, ids = {}, {}
    for k in KEYS:
        path = root / k / "voice.pth"
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        mode = conditioner.mode_from(ckpt)
        require(mode == MODES[k], f"{k} 的条件模式应为 {MODES[k]}，实际为 {mode}")
        del ckpt
        paths[k] = (path, index)
        ids[k] = dict(label=LABELS[k], model=digest(path), index=sha, conditioning=mode)
        if done is not None:
            result, baseline = done[k]["result"], done["A"]["result"]
            require(result["weights"] == ids[k]["model"] and result["mode"] == mode and
                    result["steps"] == baseline["steps"] and result["windows"] == baseline["windows"],
                    f"{k} 的权重、训练步数或取段不同于本组记录")
    require(len({v["model"] for v in ids.values()}) == 4, "需要四份不同的权重")
    return paths, ids


def playlist(all_songs):
    rows = list(compare163.tracks())
    dev = [(r, ref) for r, ref in rows if r["collection"] == "开发"]
    require(tuple(r["title"] for r, _ in dev) == select163.SOURCES, "开发曲目或顺序不符")
    # Keep the same four at the top even after expanding the playlist.
    return dev + [(r, ref) for r, ref in rows if r["collection"] != "开发"] if all_songs else dev


def relative_path(row, k):
    # Opaque content-addressed names keep version letters out of the player.
    return Path("audio") / row["source"][:16] / (row["hashes"][k][:16] + ".wav")


def listening_rows(rows, labels=LABELS):
    return [dict(title=r["title"], artist=r["artist"], start=r["start"], focus=r["focus"],
                 versions=[dict(name=labels[k], file=relative_path(r, k).as_posix()) for k in KEYS])
            for r in rows]


def validate_metrics(row, ref):
    for k in KEYS:
        require(row["inference"][k] == PROFILE, f"{k} 的推理参数不符")
        require(-1.00001 <= row["speaker"][k] <= 1.00001, f"{k} 的声纹异常")
    for scope in SCOPES:
        observations(row, scope, keys=KEYS)
        for field in ("source_seconds", "source_threshold_hz"):
            require(row["praat"]["A"][scope][field] == ref["praat"]["solo"][scope][field],
                    "导唱的音高参考与上轮不同")


def verify_audio(folder, row, bed):
    # Reuse the 16 s PCM24, SHA-256, loudness and true-peak checks with anonymous filenames.
    names = {k: relative_path(row, k).stem for k in KEYS}
    renamed = dict(row)
    for field in ("models", "hashes", "praat"):
        renamed[field] = {names[k]: row[field][k] for k in KEYS}
    expected = {names[k]: (v["model"], v["index"]) for k, v in row["models"].items()}
    spread, peak = check_song(folder, renamed, expected, keys=tuple(names.values()))
    checks = dict(spread_lu=spread, peak_dbtp=peak)
    waves = {k: sf.read(folder / f"{name}.wav", dtype="float32")[0] for k, name in names.items()}
    a = waves["A"]
    if np.std(a[:, 0] - a[:, 1]) > .0005:
        try:
            checks["alignment"] = {k: alignment(waves[k], a) for k in KEYS[1:]}
        except ValueError:
            pure = audio.shift_stereo(bed, 5)[m.CORE]
            checks["alignment"] = {k: alignment(waves[k], pure) for k in KEYS}
            checks["alignment_ref"] = "shifted_bed"
    return checks


def process(root, track, ref, ids, code, session, cosine, audit):
    folder = root / "audio" / track["source"][:16]
    receipt = folder / "对照.json"
    row = dict(**track, pitch=5, duration=m.LENGTH, rate=m.RATE, room=.08, models=ids,
               code=code, pcm_sha256=ref["pcm_sha256"], guide=ref["guide"])
    if receipt.exists():
        cached = read(receipt)
        require(all(cached[k] == v for k, v in row.items()), "选段、权重或推理代码变化，请使用独立目录")
        validate_metrics(cached, ref)
        require(all(digest(root / relative_path(cached, k)) == cached["hashes"][k] for k in KEYS),
                "已生成的试听音频校验失败")
        if audit:
            vox, bed = models5.sources(ref)
            require(fingerprints(vox, bed) == row["pcm_sha256"], "原始分轨校验失败")
            checks = verify_audio(folder, cached, bed)
            for field in ("spread_lu", "peak_dbtp"):
                require(abs(checks[field] - cached["checks"][field]) < .0001, "实测电平变化")
        return cached
    require(not audit, "尚未生成 " + track["title"])
    m.yield_to_studio()
    thermal.pause_if_hot(block=True)
    vox, bed = models5.sources(ref)  # Original split locates the stems for 可惜没如果.
    require(fingerprints(vox, bed) == row["pcm_sha256"], "原始分轨校验失败")
    dry, details = {}, {}
    result = session.convert(vox, bed, 5, keys=KEYS, dry_out=dry, profiles=dict.fromkeys(KEYS, PROFILE),
                             inference_out=details)
    require(result is not None, "指定选段的导唱不足")
    mixes, scores, guide = result
    require(guide == row["guide"], "导唱前处理发生变化")
    row.update(target_lufs=m.match_loudness(mixes), praat=scores, inference=details, hashes={},
               speaker={k: cosine(soxr.resample(dry[k], m.SR, 16000)) for k in KEYS})
    validate_metrics(row, ref)
    folder.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp)
        for k, wave in zip(KEYS, mixes, strict=True):
            path = stage / f"{k}.wav"
            audio.save(path, wave, final=True)
            row["hashes"][k] = digest(path)
            path.rename(stage / relative_path(row, k).name)
        row["checks"] = verify_audio(stage, row, bed)
        atomic(stage / "对照.json", row)
        stage.rename(folder)  # Publish all four validated renders and their receipt together.
    return row


def group(rows, pairs=PAIRS):
    pitch = summarize(rows, keys=KEYS, pairs=pairs)
    for result in pitch.values():
        result.pop("records")
        result["pairs"] = {a + "-" + b: dict(v, counts=list(v["counts"]))
                           for (a, b), v in result["pairs"].items()}
    return dict(n=len(rows), titles=[r["title"] for r in rows], pitch=pitch,
                speaker={k: float(np.mean([r["speaker"][k] for r in rows])) for k in KEYS},
                missed_pct={k: float(np.mean([100 - r["praat"][k]["all"]["detected_pct"]
                                              for r in rows])) for k in KEYS})


def report(rows, labels=LABELS, pairs=PAIRS):
    groups = {}
    for name, dev in (("evaluation", False), ("development", True)):
        subset = [r for r in rows if (r["collection"] == "开发") == dev]
        if subset:
            groups[name] = group(subset, pairs)
    return dict(songs=len(rows), labels=labels, profile=PROFILE, groups=groups,
                max_spread_lu=max(r["checks"]["spread_lu"] for r in rows),
                max_peak_dbtp=max(r["checks"]["peak_dbtp"] for r in rows))


def markdown(stats):
    n = stats["songs"]
    lines = ["# 歌声转换架构实验", "",
             f"共 {n} 首歌、{4*n} 条 16 秒混音。采用相同分轨，人声与伴奏直接升 5 个半音，"
             "统一使用 163 段索引、52% 检索、8% 混响和标准推理，合成随机种子为 2026。"
             f"同曲最大响度差为 {stats['max_spread_lu']:.7f} LU，最高真峰值 {stats['max_peak_dbtp']:.2f} dBTP。",
             "", "Praat 测量生成干声相对目标音高的误差，±50 音分内计为命中，漏检计作未命中。"
             "各曲等权，C5 及以上音区至少 0.5 秒的歌曲才纳入该列。"
             "声纹为 WeSpeaker 与真人参考中心的余弦相似度，参考素材可能与训练集重叠。"]
    for key, data in stats["groups"].items():
        title = "独立对照曲" if key == "evaluation" else "开发曲"
        n_c5 = data["pitch"]["target_c5"]["n"]
        lines += ["", f"## {title} · {data['n']} 首", "",
                  f"| 版本 | 全音域 | 最高一成 | C5 及以上（{n_c5} 首） | 漏检率 | 声纹相似度 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k in KEYS:
            values = [data["pitch"][s]["means"].get(k) for s in SCOPES]
            cells = " | ".join("—" if x is None else f"{x:.2f}%" for x in values)
            lines.append(f"| {stats['labels'][k]} | {cells} | {data['missed_pct'][k]:.2f}% | {data['speaker'][k]:.4f} |")
    lines += ["", "开发曲为《安静》《搁浅》《可惜没如果》《茜》。四首仅用于开发检查。"
              "音准和声纹不能代替听感，统计未纳入个人投票。",
              "", "[逐曲测量](实测.json) · [各音区同曲配对差及 95% 区间](统计.json)"]
    return "\n".join(lines) + "\n"


def run(root, all_songs=False, audit=False, addons=False):
    started = time.monotonic()
    torch.set_num_threads(4)
    os.environ["RVC_THERMAL_GUARD"] = "1"
    inventory, labels, pairs, inference = bundle, LABELS, PAIRS, INFERENCE
    if addons:
        from training import arch_addons
        inventory, labels = arch_addons.bundle, arch_addons.LABELS
        pairs = tuple((labels[k], k, "A") for k in KEYS[1:])
        inference += arch_addons.INFERENCE
    paths, ids = inventory(root)
    code = {name: digest(ROOT / name) for name in inference}
    if (root / "rows.json").exists() and len(read(root / "rows.json")) > 4:
        all_songs = True  # Never shrink an already published full comparison.
    tracks = playlist(all_songs)
    session, cosine = (None, None) if audit else (m.Session(bundle=(paths, ids)), speaker())
    if addons and not audit:
        arch_addons.populate(session, root)
    rows = []
    for track, ref in tracks:
        rows.append(process(root, track, ref, ids, code, session, cosine, audit))
        print(f"{len(rows)}/{len(tracks)} {track['title']}  累计 {time.monotonic()-started:.1f} 秒", flush=True)
    require(len({sha for r in rows for sha in r["hashes"].values()}) == len(rows)*4, "音频存在重复")
    require(inventory(root)[1] == ids and all(digest(ROOT / k) == v for k, v in code.items()), "生成期间输入有变")
    stats = report(rows, labels, pairs)
    for name, data in (("实测.json", rows), ("统计.json", stats), ("rows.json", listening_rows(rows, labels))):
        if audit:
            require(read(root / name) == data, name + " 与逐曲记录不同")
        else:
            atomic(root / name, data)
    if not audit:
        from training.arch_listen import write_page
        write_page(root, listening_rows(rows, labels))
        tmp = root / "验收.md.tmp"
        tmp.write_text(markdown(stats), encoding="utf8")
        tmp.replace(root / "验收.md")
    print(markdown(stats), flush=True)


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description="从固定 16 秒选段生成架构盲听或复核成品")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--all", action="store_true", help="从四首开发曲扩充到全部 43 首")
    parser.add_argument("--addons", action="store_true", help="第二组独立的轻量模块对照")
    parser.add_argument("--audit", action="store_true", help="只核验已有音频和记录，不加载生成器")
    args = parser.parse_args()
    with (args.root / "arch_eval.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        run(args.root, args.all, args.audit, args.addons)
