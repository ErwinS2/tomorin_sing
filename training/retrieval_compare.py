"""Matched listening study. python -B -m training.retrieval_compare [--audit]"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

from assets import ROOT, digest, local_voice
from cover import audio, retrieval, stem_library, voice
from training import ballads, mandarin as m, thermal
from training.longrun import atomic
from training.post_octave import EXPECTED, alignment, fingerprints
from training.retrieval_bank import BANK
from training.verify_ballads import check_song, observations, read, require, SCOPES

WORK = BANK.parent
OUT = ROOT / "输出" / WORK.name
DRY = WORK / "干声"
KEYS = retrieval.MODES
LABELS = retrieval.LABELS


def sources():
    # The original 28-row report is a historical snapshot. The seven octave
    # trials have been retired and must not be rendered on a normal rerun.
    items = read(ballads.MUSIC / "曲目.json")
    require(len(items) == len({s["sha256"] for s in items}) == 20, "慢情歌曲目数量或摘要异常")
    for item in items:
        path = m.path_for(item, ballads.MUSIC)
        ref = read(ballads.OUT / path.stem / "对照.json")
        require(ref["pitch"] == 5 and ref["title"] == item["title"], "慢情歌基准不一致")
        start = ref["start"]
        mixture, lead, _, meta = stem_library.extract(
            path, start - m.MARGIN, m.WINDOW, False, "cuda", lambda *_: None, cache_only=True)
        require(meta["hit"] and not meta["computed"], "禁止重新分轨")
        yield (item["artist"], item["title"], start, item["sha256"], lead, mixture-lead), 5, ref, "pure20"
    from training.retrieval_akane import inputs
    yield inputs(), 0, None, None


def baseline(ref, key, row):
    if ref is not None:
        src = ref["models"][key]
        require((src["model"], src["index"]) == EXPECTED and
                all(ref[k] == row[k] for k in ("artist","source","start","duration","room","rate")),
                f"{row['title']} 旧基准身份或设置不一致")
        require(ref["praat"][key] == row["praat"]["base"], f"{row['title']} 原版干声音准未复现")


def audit(folder, drydir, row, backing):
    for scope in SCOPES:
        observations(row, scope, keys=KEYS)
    spread, peak = check_song(folder, row, dict.fromkeys(KEYS, EXPECTED), keys=KEYS)
    # RVC's +5 semitone examples include a transposed accompaniment. Compare
    # against the actual pitch-shifted 24 s bed, cropped after transformation.
    bed = audio.shift_stereo(backing, row["guide"]["pitch_plan"]["backing_semitones"])[m.CORE]
    for key in KEYS:
        path = drydir / (key + ".wav")
        require(digest(path) == row["dry_hashes"][key], "干声摘要异常")
        y, sr = sf.read(path, dtype="float32")
        require(sr == m.SR and y.shape == (m.LENGTH*m.SR,) and np.isfinite(y).all(), "干声异常")
        stereo, _ = sf.read(folder / (key + ".wav"), dtype="float32")
        if np.any(bed):
            alignment(stereo, bed)
    return dict(spread_lu=spread, peak_dbtp=peak)


def load_session():
    model, index = local_voice("pure20")
    require((digest(model), digest(index)) == EXPECTED, "20+2 权重或净索引发生变化")
    m.yield_to_studio()
    thermal.pause_if_hot(block=True)
    hubert = voice.load_hubert("cuda")
    net, sr = voice.load_synth(model, "cuda")
    session = m.Session(bundle=({}, {}))
    session.voices = {k: (hubert, net, sr, r) for k, r in retrieval.variants(index).items()}
    return session


def process(session, entry, step, ref, key, version, audit_only):
    artist, title, start, sha, guide, backing = entry
    require(step in (0, 5), "仅保留原调验证与升 5 检索实验")
    name = artist + " - " + title
    folder, drydir = OUT / name, DRY / name
    record = folder / "对照.json"
    row = dict(artist=artist, title=title, source=sha, start=start, pitch=step,
               duration=m.LENGTH, rate=m.RATE, room=.08, version=version,
               pcm_sha256=fingerprints(guide, backing),
               models={k: dict(label=LABELS[k], model=EXPECTED[0], index=EXPECTED[1]) for k in KEYS},
               focus={5: "同一乐句升 5 半音。听字头、换气和音色是否自然。",
                      0: "日语原调。留意咬字、声音厚度和长音的稳定性。"}[step])
    if record.exists():
        old = read(record)
        require(all(old[k] == v for k,v in row.items()), f"{name} 版本不一致，保留原投票和音频")
        baseline(ref, key, old)
        if audit_only:
            audit(folder, drydir, old, backing)
        else:
            for k in KEYS:
                require(digest(folder / (k + ".wav")) == old["hashes"][k] and
                        digest(drydir / (k + ".wav")) == old["dry_hashes"][k], "已生成音频校验失败")
        return old
    require(not audit_only, f"{name} 缺失")
    m.yield_to_studio()
    thermal.pause_if_hot(block=True)
    for k in KEYS[1:]:
        session.voices[k][-1].stats.clear()
    dry = {}
    result = session.convert(guide, backing, step, keys=KEYS, dry_out=dry)
    require(result is not None, f"{title} 有效人声不足")
    mixes, scores, info = result
    require(info["pitch_plan"]["rvc_semitones"] == step and not info["pitch_plan"]["vocal_post_semitones"],
            "发生额外移调")
    row.update(praat=scores, guide=info, target_lufs=m.match_loudness(mixes), hashes={}, dry_hashes={},
               retrieval={k:session.voices[k][-1].stats.copy() for k in KEYS[1:]})
    baseline(ref, key, row)
    with TemporaryDirectory(dir=WORK) as tmp:
        stage = Path(tmp)
        (stage / "dry").mkdir()
        for k, mix in zip(KEYS, mixes, strict=True):
            wav = stage / (k + ".wav")
            raw = stage / "dry" / wav.name
            audio.save(wav, mix, final=True)
            audio.save(raw, dry[k])
            row["hashes"][k], row["dry_hashes"][k] = digest(wav), digest(raw)
        row["checks"] = audit(stage, stage / "dry", row, backing)
        for dest, src in [(folder, stage), (drydir, stage / "dry")]:
            dest.mkdir(exist_ok=True, parents=True)
            for k in KEYS:
                (src / (k + ".wav")).replace(dest / (k + ".wav"))
        atomic(record, row)
    return row


def run(audit_only=False):
    torch.set_num_threads(4)
    os.environ.setdefault("RVC_THERMAL_GUARD", "1")
    version = dict(engine=digest(Path(retrieval.__file__)), bank=digest(BANK))
    if audit_only:
        require(tuple(map(digest, local_voice("pure20"))) == EXPECTED, "权重或索引已更改")
    session = None if audit_only else load_session()
    rows = []
    for entry, step, ref, key in sources():
        row = process(session, entry, step, ref, key, version, audit_only)
        rows.append(row)
        print(len(rows), row["title"], [row["praat"][k]["all"]["within_50_cents_pct"] for k in KEYS],
              flush=True)
    require(len(rows) == len({r["title"] for r in rows}) == 21, "必须完成保留的 21 组")
    current = WORK / "保留实测.json"
    if audit_only:
        snapshot = read(current if current.exists() else WORK / "实测.json")
        require([r for r in snapshot if r["pitch"] != 12] == rows, "总表与逐曲记录不一致")
    else:
        atomic(current, rows)
    print("验收完成", len(rows)*4, "个盲听文件及对应干声", flush=True)


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        run(True)
    else:
        with (WORK / "batch.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            run()
