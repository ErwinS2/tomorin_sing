"""Independent cache-only Praat check of the high-note experiment.

Run python -m training.verify_focus20 after the four-way ballad batch finishes.
No blind-test assets, per-song reports or votes are written by this module.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf

from assets import digest, local_voice
from training import thermal
from training.longrun import atomic
from training.verify_ballads import (
    COUNT, SCOPES, SECONDS, observations, paired_text, read, require, summarize,
)

KEYS = ("control", "pure20", "focus20")
PAIRS = (
    ("20+6 对 20+2", "focus20", "pure20"),
    ("20+6 对原 20", "focus20", "control"),
)
RESULT = "高音取段实测.json"
REPORT = "高音取段对照.md"


def checked_bundle(paths, models):
    """Use one retrieval object for both renders, even if the index files are copies."""
    pure, index = paths["pure20"]
    focus, copy = local_voice("focus20")
    normal = read(pure.parent.parent / "状态.json")
    experiment = read(focus.parent.parent / "状态.json")
    evaluation = read(focus.parent.parent / "评估-6.json")
    focus_sha, index_sha = digest(focus), digest(index)
    require(normal["best"] == 2 and experiment["status"] == "done"
            and experiment["segment_policy"] == "high" and experiment["best"] == 6,
            "对照需要已选定的常规微调 20+2 和高音取段 20+6")
    require(experiment["base_model"] == normal["base_model"] == models["control"]["model"]
            and experiment["audit"] == normal["audit"], "微调起点或训练素材不一致")
    require(experiment["best_sha"] == focus_sha == evaluation["model_sha256"]
            and focus_sha not in {models[k]["model"] for k in ("pure20", "control")},
            "高音取段权重校验失败")
    require(index_sha == digest(copy) == evaluation["index_sha256"]
            == models["control"]["index"] == models["pure20"]["index"], "净索引校验失败")
    identities = {key: models[key] for key in ("control", "pure20")}
    identities["focus20"] = dict(label="高音取段 20+6 · 净索引", model=focus_sha, index=index_sha)
    return {"pure20": (pure, index), "focus20": (focus, index)}, identities


def validate_sources(items, rows, models, pipeline):
    require(len(items) == len(rows) == COUNT, f"请先完成 {COUNT} 首四版对照，现有 {len(rows)} 首")
    require(len({r["source"] for r in rows}) == COUNT, "存在重复音源")
    for item, row in zip(items, rows, strict=True):
        title = row["title"]
        require((item["sha256"], item["artist"], item["title"])
                == (row["source"], row["artist"], title), f"曲目清单与实测不符，{title}")
        require(row["models"] == models, f"四路权重或索引变更，{title}")
        require(row["duration"] == pipeline.LENGTH == SECONDS and row["rate"] == pipeline.RATE
                and row["room"] == .08 and row["pitch"] == row["guide"]["pitch_plan"]["voice_semitones"],
                f"试听设置不符，{title}")
        start = row["start"] - pipeline.MARGIN
        require(0 <= start and start + pipeline.WINDOW <= item["duration"]
                and row["separation"]["start_frame"] == round(start * pipeline.SR),
                f"分轨窗口不符，{title}")


def check_replay(path, reference, scores, mix, pipeline):
    """Verify the first control's dry-vocal metrics and its rendered waveform in memory."""
    require(scores == reference["praat"]["pure20"], "首曲 20+2 干声 Praat 复测与原记录不同")
    require(digest(path) == reference["hashes"]["pure20"], "首曲 20+2 试听文件发生变化")
    published, sr = sf.read(path, dtype="float32", always_2d=True)
    require(sr == pipeline.SR and published.shape == mix.shape, "首曲试听格式不符")
    # One clip may have been attenuated by the shared four-way peak ceiling.
    # Apply identical fades, then fit only the overall gain (no shift or time warping).
    pipeline.match_loudness([mix])
    gain = float(np.sum(mix * published, dtype=np.float64) / max(1e-12, np.sum(mix**2, dtype=np.float64)))
    error = float(np.linalg.norm(published - gain * mix) / max(1e-12, np.linalg.norm(published)))
    require(gain > 0 and error < .001, f"首曲 20+2 对齐增益后残差过大，{error:.6g}")
    return dict(praat_equal=True, relative_error=error, published_sha256=reference["hashes"]["pure20"])


def check_result(row, reference, first):
    for field in ("source", "artist", "title", "start", "duration", "pitch", "guide"):
        require(row[field] == reference[field], f"{reference['title']} 的 {field} 与原记录不符")
    cache = row["separation"]
    require(cache["hit"] and cache["computed"] == 0 and
            all(cache[k] == reference["separation"][k] for k in ("source", "recipe", "start_frame")),
            "缓存来源或分轨窗口不符")
    for key in ("control", "pure20"):
        require(row["praat"][key] == reference["praat"][key], "原对照音准记录发生变化")
    if first:
        replay = row["recheck"]
        require(replay["praat_equal"] and 0 <= replay["relative_error"] < .001
                and replay["published_sha256"] == reference["hashes"]["pure20"], "首曲复核记录失效")
    for scope in SCOPES:
        observations(row, scope, keys=KEYS)


def measure(session, path, reference, first, pipeline):
    pipeline.yield_to_studio()
    thermal.pause_if_hot()
    start = reference["start"] - pipeline.MARGIN
    song, vocals, _, cache = pipeline.stem_library.extract(
        path, start, pipeline.WINDOW, False, "cpu", lambda *_: None,
        pool=session.pool, cache_only=True,
    )
    require(cache["hit"] and cache["computed"] == 0, "只允许复用现成分轨")
    require(len(song) == pipeline.WINDOW * pipeline.SR, "缓存窗口不完整")
    pipeline.yield_to_studio()
    thermal.pause_if_hot()
    keys = ("pure20", "focus20") if first else ("focus20",)
    result = session.convert(vocals, song - vocals, reference["pitch"], keys=keys)
    require(result is not None, "既定曲段无法复测，禁止重新选段")
    mixes, scores, guide = result
    row = {k: reference[k] for k in ("source", "artist", "title", "start", "duration", "pitch")}
    row.update(guide=guide, separation=cache, praat={
        "control": reference["praat"]["control"],
        "pure20": reference["praat"]["pure20"],
        "focus20": scores["focus20"],
    })
    if first:
        original = session.out / path.stem / "pure20.wav"
        row["recheck"] = check_replay(original, reference, scores["pure20"], mixes[0], pipeline)
    check_result(row, reference, first)
    return row


def summary(rows):
    stats = summarize(rows, keys=KEYS, pairs=PAIRS)
    lines = [
        "# 慢情歌高音取段对照", "",
        f"{len(rows)} 首，每首 {SECONDS} 秒。三组共用净索引、既定导唱和移调。"
        f"仅使用缓存分轨，首曲《{rows[0]['title']}》复算 20+2 的干声音准与原记录一致，"
        f"混音对齐增益后相对残差为 {rows[0]['recheck']['relative_error']:.2g}。",
        "",
        "按曲等权计算 Praat 干声在目标音高 ±50 音分内的帧占比，漏检计为未命中。"
        "目标 C5 及以上累计不足 0.5 秒的歌曲只排除该项。",
        "",
        "| 音区 | 曲数 | 有效秒数 | 原 20 | 常规 20+2 | 取段 20+6 | 20+6 减 20+2 | 20+6 减原 20 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    groups = {}
    for scope, label in SCOPES.items():
        g = stats[scope]
        means = g["means"]
        cells = [f"{means[k]:.2f}%" if means else "—" for k in KEYS]
        cells.extend(paired_text(g["pairs"].get((a, b))) for _, a, b in PAIRS)
        lines.append(f"| {label} | {g['n']} | {g['seconds']:.2f} | " + " | ".join(cells) + " |")
        groups[scope] = dict(songs=g["n"], seconds=round(g["seconds"], 2), means=means,
                             pairs={a + "-" + b: v for (a, b), v in g["pairs"].items()})
    lines += [
        "",
        "配对差以百分点计。方括号为按曲重采样 10,000 次的 95% 百分位区间，"
        "其后为改善、持平、下降的曲数。",
        "",
        "两次微调的取段方式和轮数同时变化，无法独立归因。音准差异不能证明音色或听感改善。"
        "本实验未进入四路盲听。", "",
    ]
    return groups, "\n".join(lines)


def evaluate(session, items, references, paths, work, pipeline):
    destination = work / RESULT
    fingerprint = hashlib.sha256(json.dumps(
        [session.identities, references], sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()).hexdigest()
    state = read(destination) if destination.exists() else dict(
        signature=fingerprint, models=session.identities, rate=pipeline.RATE,
        room=.08, total=len(references), rows=[], status="running",
    )
    done = state["rows"]
    require(state["signature"] == fingerprint and state["models"] == session.identities
            and len(done) <= len(references), "续跑检查失败，原测量、模型或索引已改变")
    for i, (item, reference, path) in enumerate(zip(items, references, paths, strict=True)):
        if i < len(done):
            check_result(done[i], reference, i == 0)
            continue
        print(f"{i+1}/{len(references)} {item['title']}，仅复用缓存分轨", flush=True)
        done.append(measure(session, path, reference, i == 0, pipeline))
        state["completed"] = len(done)
        atomic(destination, state)
    state["summary"], report = summary(done)
    state["status"] = "done"
    atomic(destination, state)
    with NamedTemporaryFile("w", encoding="utf-8", dir=work, delete_on_close=False) as tmp:
        tmp.write(report)
        tmp.close()
        Path(tmp.name).replace(work / REPORT)
    print(report, flush=True)


def main():
    import msvcrt
    import torch
    from training import ballads, mandarin

    os.environ.setdefault("RVC_THERMAL_GUARD", "1")
    torch.set_num_threads(4)
    work = ballads.WORK
    with (work / "batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        items = read(ballads.MUSIC / "曲目.json")
        rows = read(work / "实测.json")
        paths, models = ballads.bundle()
        validate_sources(items, rows, models, mandarin)
        files = [mandarin.path_for(item, ballads.MUSIC) for item in items]
        session = mandarin.Session(bundle=checked_bundle(paths, models), music=ballads.MUSIC,
                                   out=ballads.OUT, state=work / RESULT)
        evaluate(session, items, rows, files, work, mandarin)


if __name__ == "__main__":
    main()
