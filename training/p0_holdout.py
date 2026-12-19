"""Offline P0 holdout audit. This module never renders, extracts features or fits a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from assets import ROOT, digest


MEDIA = ROOT / "训练素材"
RECORDS = ROOT / "训练记录"
BASE = RECORDS / "新训163"
E = RECORDS / "架构06-咬字与声源" / "独立重训"
DEST = RECORDS / "P0审查" / "独立留出"
MANIFEST = DEST / "冻结清单.json"
SONG = ROOT / "输入" / "整曲对照" / "林俊杰 - 浪漫血液.m4a"
SONG_SHA = "a74b99107c6c43e620fdf94f6d973bd4afd8d3530f1c089168d8488273798e01"
OFFICIAL = "BV1Ti42197N8"
SOURCE = MEDIA / "持续寻声" / "来源" / (OFFICIAL + ".m4a")
SOURCE_SHA = "a2500def073531f712c5ab9a527b3114b0986802d9caee6f04ada62d1dd1667a"
LABELS = MEDIA / "发声分类" / "分类结果.json"
LOW = MEDIA / "低音寻声" / "低音清单.json"
APPROVED = MEDIA / "持续寻声" / "第二轮精选" / "试听清单.json"
PROBE = RECORDS / "架构05-声源与乐句" / "候选音高检查.json"
REVIEW = RECORDS / "重训预审" / "候选预审-第二轮.json"
TARGETS = {"S217": (37.77, 42.07), "S204": (109.99, 111.45)}
SR = 4000
THRESHOLD = .80
FROZEN = "0d170d15bfacb1fcd27aa5861ed38810f403a1ef6b41e61308ab347219c6a722"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def inside(root, value):
    path = (root / value).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), f"无效素材路径 {value}")
    return path


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()


def song_key(title):
    """Recognize release/edition labels seen in the local catalog."""
    title = unicodedata.normalize("NFKC", title).casefold().strip()
    title = re.sub(r"^【[^】]*】|^林俊杰\s*[-–—]\s*", "", title)
    title = re.split(r"\s*·|\s*(?:-|–)?\s*(?:from )?the first take|vocal only|"
                     r"\s*\((?:cover|live|现场)|\s+(?:live|cover|现场)|/\s*mygo", title)[0]
    title = title.split("(少女rei)")[0]
    key = "".join(c for c in title if c.isalnum())
    if "僕は" in key or key in {"我", "bokuwa", "bokuha"}:
        return "僕は"
    if "浪漫血液" in key or key == "langmanxueye":
        return "浪漫血液"
    require(key, "曲名为空")
    return key


def identifiers(r):
    """Reserve every hash across stages, not just matching file extensions or page numbers."""
    text = " ".join(str(r.get(k, "")) for k in ("bvid", "url", "song_source", "path", "file"))
    bvs = {v.casefold() for v in re.findall(r"BV[A-Za-z0-9]{10}", text, flags=re.I)}
    require(len(bvs) == 1, f"缺失或矛盾的 BV {r.get('title')}")
    hashes = {r[k].lower() for k in ("sha256", "source_sha256", "input_sha256", "stem_sha256")
              if r.get(k)}
    require(hashes and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes), "缺失或无效的文件摘要")
    return {("同曲", song_key(r["title"])), ("同BV", bvs.pop())} | {("同源或同文件", h) for h in hashes}


def occupied(rows):
    return {key for r in rows for key in identifiers(r)}


def exclusions(r, groups):
    keys = identifiers(r)
    reasons = [group + kind for group, reserved in groups.items()
               for kind in sorted({k for k, _ in keys & reserved})]
    if r.get("duplicate_of"):
        reasons.append("已有同段")
    if not r.get("reviewed") or r.get("group") != "selected" or r.get("status") not in ("补充备选", "对照保留"):
        reasons.append("未通过独唱与用途筛选")
    if (r.get("origin") != "MyGO_AveMujica 官方混音" or r.get("source_sha256") != SOURCE_SHA
            or ("同BV", OFFICIAL.casefold()) not in keys or song_key(r["title"]) != "僕は"):
        reasons.append("不在核准真人原录音内")
    if r.get("id") not in TARGETS or TARGETS[r["id"]] != (r.get("start"), r.get("end")):
        reasons.append("未核准的片段或时段")
    return reasons


def mono(x, rate):
    require(x.ndim == 1 and len(x) >= rate and np.isfinite(x).all() and x.std() > 1e-6,
            "查重输入静音、过短或非有限")
    return signal.resample_poly(x.astype(np.float64), SR, rate)


def correlation(a, b):
    """Maximum absolute centered correlation of 1 s windows at any lag in b."""
    require(min(len(a), len(b)) >= SR, "可比时长不足 1 秒")
    prefix = np.r_[0., np.cumsum(b)]
    power = np.r_[0., np.cumsum(b * b)]
    variance = (power[SR:] - power[:-SR]) - (prefix[SR:] - prefix[:-SR]) ** 2 / SR
    scale = np.sqrt(np.maximum(variance, 1e-12))
    peak = 0.
    for t in sorted(set(range(0, len(a)-SR+1, SR//2)) | {len(a)-SR}):
        x = a[t:t+SR]
        x = x - x.mean()
        dot = signal.correlate(b, x, mode="valid", method="fft")
        peak = max(peak, float(np.max(np.abs(dot) / scale)) / max(float(np.linalg.norm(x)), 1e-6))
    return peak


def check_plan(rows, reserved):
    """Fail before training/indexing when plan metadata aliases a reserved song or take."""
    protected = occupied(reserved)
    require(isinstance(rows, list) and rows, "训练计划为空")
    scanned = {r["sha256"] for r in read(BASE / "特征" / "plan.json")}
    for r in rows:
        hits = sorted({kind for kind, _ in identifiers(r) & protected})
        require(not hits, f"留出冲突 {r['title']} {'、'.join(hits)}")
        require(r.get("origin") == "真人歌曲分轨" and r.get("split") == "train", "非真人训练计划")
        path = inside(MEDIA, r["file"])
        require(r.get("sha256") == digest(path), "训练文件摘要不符")
        require(path.suffix.lower() == ".m4a" or r.get("source_sha256"), "切片缺失源录音摘要")
        if r["sha256"] not in scanned:
            # An edited/re-encoded WAV can share neither a byte digest nor a filename with its parent.
            audio = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                                             "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
                                             "-f", "f32le", "-"])
            decoded = mono(np.frombuffer(audio, "<f4"), SR)
            for ref in reserved:
                if ref.get("split") != "reference_only":
                    continue
                x, rate = sf.read(inside(ROOT, ref["path"]), always_2d=True)
                require(correlation(mono(x.mean(axis=1), rate), decoded) < THRESHOLD,
                        f"训练音频与留出片段疑似重合 {ref['id']}")
            scanned.add(r["sha256"])


def whole_song():
    meta = read(SONG.with_suffix(".json"))
    require(meta["part"] == "浪漫血液" and digest(SONG) == meta["sha256"] == SONG_SHA,
            "整曲音源变化")
    report = subprocess.check_output(["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "a:0",
                                      "-show_entries", "stream=sample_rate,channels,duration", "-of", "json", str(SONG)])
    stream, = json.loads(report)["streams"]
    require(stream["sample_rate"] == "48000" and stream["channels"] == 2
            and stream["duration"] == meta["stream"]["duration"] == "272.532833", "整曲流信息变化")
    return dict(title=meta["part"], file=relative(SONG), url=meta["url"], sha256=SONG_SHA,
                stream=stream, full_song=True, offset_seconds=0, end_seconds=float(stream["duration"]),
                voice_semitones=5, backing_semitones=5, loudness="整曲等响", split="comparison_only",
                usage="仅供本机实用对照。不能用作未见曲目的独立泛化证据。")


def reference(r, items, reviewed):
    uid = r["id"]
    c, = [c for c in items if c["sha256"] == r["sha256"]]
    pre, = [c for c in reviewed if c["sha256"] == r["sha256"]]
    meta = read(SOURCE.with_suffix(".json"))
    clip = inside(MEDIA, c["file"])
    stem = inside(MEDIA, c["stem_file"].removeprefix("训练素材/"))
    window = read(stem.with_suffix(".json"))
    require(meta["uploader"] == c["uploader"] == "MyGO_AveMujica"
            and c["reference"] == "https://www.youtube.com/watch?v=xMyMt9UJaN4"
            and c["url"] == window["url"] == meta["url"] == r["song_source"]
            and c["source_sha256"] == window["source"] == meta["sha256"] == digest(SOURCE) == SOURCE_SHA
            and c["stem_sha256"] == pre["stem_sha256"] == window["sha256"] == digest(stem)
            and digest(clip) == r["sha256"] and relative(clip) == r["path"] == r["listen"]
            and c["offset_s"] == r["start"] and c["source_end_s"] == r["end"]
            and not pre["normalized"]["reject"] and not pre["raw_metrics"]["reject"], f"真人来源核验失败 {uid}")
    x, sr = sf.read(clip, always_2d=True)
    y, stem_sr = sf.read(stem, always_2d=True)
    pos = round((r["start"] - window["start"]) * sr)
    require(sr == stem_sr == 44100 and x.shape == (round((r["end"]-r["start"]) * sr), 2)
            and pos >= 0 and pos + len(x) <= len(y), f"切片时段异常 {uid}")
    # Local WAVs have a 5 ms fade at each edge.
    corr = np.corrcoef(x[441:-441].ravel(), y[pos+441:pos+len(x)-441].ravel())[0, 1]
    require(corr > .9999, f"片段与原分轨无法对齐 {uid}")
    entry = {k: r[k] for k in ("id", "title", "path", "sha256", "source_sha256", "song_source", "start", "end",
                               "duration", "reason", "tags", "spots", "status")}
    entry.update(split="reference_only", bvid=OFFICIAL, source_file=relative(SOURCE), uploader=meta["uploader"],
                 reference=c["reference"], stem_file=relative(stem), stem_sha256=c["stem_sha256"],
                 stem_start=window["start"], samples=len(x), sample_rate=sr, stem_correlation=round(float(corr), 8),
                 side_db=c["metrics"]["side_db"], voiced_s=c["metrics"]["voiced_s"])
    return entry, mono(x.mean(axis=1), sr)


def training_evidence(training):
    from training.dataset163 import verify_index

    receipt = read(BASE / "数据核验.json")
    e = read(E / "训练完成.json")
    folder = BASE / "特征"
    index = BASE / "模型" / "voice.index"
    require(digest(folder / "plan.json") == receipt["plan_sha256"]
            and digest(folder / "audit.json") == receipt["audit_sha256"]
            and digest(E / "模型" / "voice.pth") == e["weights"]
            and digest(index) == e["index"] == receipt["index_sha256"]
            and len(training) == len(receipt["feature_sha256"]) == 163
            and e["coverage"]["clips"] == 163, "163 基线、E 权重或索引不符")
    actual = {p.name: digest(p) for p in (folder / "train").glob("*.npz")}
    require(actual == receipt["feature_sha256"], "163 训练特征有增删或变化")
    for r in training:
        path = folder / "train" / Path(r["path"]).name
        require(r["path"] == relative(path) and r["sha256"] == actual[path.name], "训练标注与实物不一致")
    require(len({r["path"] for r in training}) == 163, "训练标注有缺漏")
    n = verify_index(folder, index)
    require(n == receipt["vectors"] == 24214, "检索向量数不符")
    return dict(clips=len(training), vectors=n, index_sha256=e["index"], weights_sha256=e["weights"],
                index_check="逐个还原并与按路径排序的 163 份 phone[::2] 原值比对，含末尾数量核验。")


def archive_plans():
    """Only the first freeze discovers archives. Later runs use the signed-off scope."""
    if not MANIFEST.is_file():
        return sorted(RECORDS.glob("*/特征/plan.json"))
    require(digest(MANIFEST) == FROZEN, "冻结清单被修改")
    return sorted(ROOT / p for p in read(MANIFEST)["history"]["plans"])


def archive_files(plans):
    return sorted(p for plan in plans for split in ("train", "holdout")
                  for p in (plan.parent / split).glob("*.npz"))


def history(archives):
    plans, hashes, old = {}, {}, []
    for file in archives:
        rows = read(file)
        plans[relative(file)] = digest(file)
        for r in rows:
            path = inside(MEDIA, r["file"])
            if path not in hashes:
                hashes[path] = digest(path)
            require(r.get("sha256", hashes[path]) == hashes[path], f"历史输入变化 {path}")
            old.append(dict(r, sha256=hashes[path]))
    require(len(plans) >= 11, "历史训练记录缺失")
    return old, dict(plans=plans, distinct_input_paths=len(hashes),
                     inputs_sha256=hashlib.sha256(encode({relative(k): v for k, v in hashes.items()})).hexdigest())


def wave_audit(refs, waves, archives):
    """Read all archived train/holdout waveforms once per unique NPZ, including old AI data."""
    paths = archive_files(archives)
    paths.sort(key=lambda p: p.is_relative_to(BASE), reverse=True)
    inventory, seen = {}, set()
    peaks = {r["id"]: {} for r in refs}
    for path in paths:
        h = inventory[relative(path)] = digest(path)
        if h in seen:
            continue
        seen.add(h)
        group = "163" if path.is_relative_to(BASE) else "other"
        with np.load(path, allow_pickle=False) as z:
            wave = mono(z["audio"], 40000)
        for uid, query in waves.items():
            score = correlation(query, wave)
            require(score < THRESHOLD, f"参考片段疑似重合 {uid} {path}")
            if score > peaks[uid].get(group, {}).get("peak", -1):
                peaks[uid][group] = dict(peak=score, closest=relative(path))
    for r in refs:
        r["nearest"] = peaks[r["id"]]
        for hit in r["nearest"].values():
            hit["peak"] = round(hit["peak"], 5)
    a, b = refs
    require(a["end"] <= b["start"], "参考时间重合")
    score = max(correlation(waves[i], waves[j]) for i, j in [(a["id"], b["id"]), (b["id"], a["id"])])
    require(score < THRESHOLD, "参考片段彼此重复")
    return dict(files=len(paths), unique_npz=len(seen), inventory_sha256=hashlib.sha256(encode(inventory)).hexdigest(),
                sample_rate=SR, window_s=1, hop_s=.5, threshold=THRESHOLD, reference_pair_peak=round(score, 5))


def build():
    labels, low = read(LABELS), read(LOW)
    training = [r for r in labels if r["group"] == "train"]
    evidence = training_evidence(training)
    archives = archive_plans()
    recorded, historical = history(archives)
    candidates = {r["id"]: r for r in labels}
    for r in low:
        if r["id"] in candidates:
            require(candidates[r["id"]]["sha256"] == r["sha256"], "低音目录复用编号不一致")
        candidates.setdefault(r["id"], r)
    probes = [candidates[r["id"]] for r in read(PROBE)["results"]]
    candidates = {k: r for k, r in candidates.items() if r["group"] != "train"}
    baseline = read(BASE / "特征" / "plan.json")
    groups = {"新训163": occupied(training + baseline), "历史计划": occupied(recorded),
              "架构05音高开发检查": occupied(probes)}
    song = whole_song()
    require(not identifiers(song) & set.union(*groups.values()), "实用对照音源与训练或开发候选重合")
    excluded = {}
    approved = []
    for uid, r in candidates.items():
        reasons = exclusions(r, groups)
        if reasons:
            excluded[uid] = dict(title=r["title"], reasons=reasons)
        else:
            approved.append(r)
    require(set(r["id"] for r in approved) == set(TARGETS), "真人留出发生泄漏或核准片段缺失")
    refs, waves = [], {}
    for r in sorted(approved, key=lambda r: r["start"]):
        item, wave = reference(r, read(APPROVED), read(REVIEW)["clips"])
        refs.append(item)
        waves[item["id"]] = wave
    check_plan(baseline, refs + [song])
    scan = wave_audit(refs, waves, archives)
    files = (LABELS, LOW, PROBE, APPROVED, REVIEW, BASE / "数据核验.json", E / "训练完成.json",
             SONG.with_suffix(".json"), SOURCE.with_suffix(".json"))
    return dict(schema=1, practical_comparison=song, references=refs, independent_recordings=1,
                reference_seconds=round(sum(r["duration"] for r in refs), 2),
                usage="同一录音的两个原调参考片段。禁止训练、建索引、调参、选轮和公开分发。两段不可当作两个独立样本。",
                training=evidence, history=historical, wave_check=scan,
                inputs={relative(p): digest(p) for p in files}, candidate_count=len(candidates),
                development_ids=sorted(r["id"] for r in probes), quarantine=excluded,
                exclusions=dict(Counter(reason for item in excluded.values() for reason in item["reasons"])))


def verify():
    require(digest(MANIFEST) == FROZEN, "冻结清单被修改")
    data = build()
    require(hashlib.sha256(encode(data)).hexdigest() == FROZEN, "现场复核与冻结结果不一致")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="仅首次写入，不覆盖旧清单")
    mode.add_argument("--verify", action="store_true", help="只读复核所有输入及冻结结果，默认执行")
    mode.add_argument("--check-plan", type=Path, help="复核冻结结果并检查指定训练计划的来源冲突")
    args = parser.parse_args()
    if args.freeze:
        content = encode(build())
        sha = hashlib.sha256(content).hexdigest()
        require(sha == FROZEN, "与初次冻结结果不一致")
        DEST.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("xb") as f:
            f.write(content)
        print(sha)
        return
    data = verify()
    if args.check_plan:
        check_plan(read(args.check_plan), data["references"] + [data["practical_comparison"]])
        print("计划来源无冲突")
    print("独立参考", data["independent_recordings"], "份录音", data["reference_seconds"], "秒",
          "实用对照仅用《浪漫血液》整曲 +5", "索引向量", data["training"]["vectors"])


if __name__ == "__main__":
    main()
