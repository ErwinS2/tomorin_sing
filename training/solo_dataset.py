"""Combine verified real-only features. CPU checks only, no extraction or training."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                      OMP_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")

import numpy as np
import soundfile as sf
from scipy import signal

from assets import ROOT, digest
from cover import audio
from train import require_features
from training.expand_high import _feature, _inside, _near_copy, _normalized, _Sources, _totals, read

MATERIALS = ROOT / "训练素材"
RECORDS = ROOT / "训练记录"
BASE = RECORDS / "纯净微调" / "特征"
STAGE = RECORDS / "独唱筛选" / "提取"
CANDIDATES = MATERIALS / "真人新候选"
WAVS = CANDIDATES / "入选"
INPUT = MATERIALS / "独唱增补片段.json"
OUTPUT = RECORDS / "独唱增补"
MANIFEST = MATERIALS / "独唱增补.json"
BASE_COUNT = 139
BASE_ANCHORS = {
    "特征/plan.json": "01281c27bd29554659395ee7de2abbcdc71fc433687146e038cf1acb23193b0a",
    "特征/audit.json": "040c0b1818201758132d9376cc01cbe16b81d2c7cb1fef2716cb8acaede5e370",
    "逐段复核.json": "1c3f62358b4434941d5801cd254aa9a12be3ea3778280c403a1c60097659b1c5",
}


def _sources():
    # Existing holdouts include 茜, the main comparison songs and all 20 华语对照 titles.
    sources = _Sources()
    folder = ROOT / "输入" / "慢情歌对照"
    songs = read(_inside(folder, "曲目.json"))
    if not songs:
        raise ValueError("慢情歌对照曲目清单为空")
    for song in songs:
        if digest(_inside(folder, song["file"])) != song["sha256"]:
            raise ValueError("慢情歌对照音频已变化 " + song["file"])
        sources.test_titles.add(_normalized(song["title"]))
        sources.test_ids.update(re.findall(r"BV[A-Za-z0-9]{10}", song["url"]))
        sources.test_hashes.add(song["sha256"])
    return sources


def _corpus(folder):
    for name in ("READY", "plan.json", "audit.json"):
        _inside(folder, name)
    require_features(folder)
    if (folder / "train").resolve() != folder / "train" or (folder / "holdout").resolve() != folder / "holdout":
        raise ValueError("特征目录重定向")
    if any((folder / "holdout").glob("*.npz")):
        raise ValueError("本次不接受验证特征")
    return read(folder / "plan.json"), read(folder / "audit.json")


def _source_info(q):
    """Attach a raw signature to each cut. Two cuts of one source share its time axis."""
    bv = q["bvid"]
    if not re.fullmatch(r"BV[A-Za-z0-9]{10}", bv):
        raise ValueError("无效视频编号")
    matches = [p for p in CANDIDATES.glob(bv + "*.json")
               if re.fullmatch(bv + r"(?:-P[1-9][0-9]*)?", p.stem)]
    if len(matches) != 1:
        raise ValueError("无法唯一定位原音 " + bv)
    meta = read(_inside(CANDIDATES, matches[0].name))
    raw = _inside(CANDIDATES, matches[0].with_suffix(".m4a").name)
    page = raw.stem.partition("-P")[2] or "1"
    url = f"https://www.bilibili.com/video/{bv}/?p={page}"
    valid = {url}
    if page == "1":
        valid.add(url.split("?")[0])
    sha = digest(raw)
    if (meta["url"] not in valid or q.get("url", url) not in valid or
            meta["sha256"] != sha or q.get("source_sha256", sha) != sha):
        raise ValueError("原音校验或分 P 不符 " + bv)
    if re.search(r"(?i)(?<![a-z])ai(?![a-z])|合成翻唱|模型翻唱", meta["title"]):
        raise ValueError("不接受 AI 来源 " + bv)
    duration = float(meta["stream"]["duration"])
    if not 0 < duration < math.inf:
        raise ValueError("原音时长异常")
    return url, sha, duration


def _cut(q, originals):
    path = _inside(MATERIALS, q["file"])
    if (path.parent != WAVS or path.suffix.lower() != ".wav" or not isinstance(q.get("metadata"), dict)
            or len(q["regions"]) != 1 or q["regions"][0][0] != 0):
        raise ValueError("增量必须是入选目录内的单段 WAV " + path.name)
    start = q["offset_s"]
    duration = q["regions"][0][1]
    info = sf.info(path)
    if (not math.isfinite(start) or start < 0 or not 1.2 <= duration <= 4.3 or
            abs(info.frames - duration * info.samplerate) > 1 or
            not math.isclose(duration * 100, round(duration * 100), abs_tol=1e-7)):
        raise ValueError("增量时长、偏移或窗口不完整 " + path.name)
    if q["bvid"] not in originals:
        originals[q["bvid"]] = _source_info(q)
    url, sha, seconds = originals[q["bvid"]]
    if (q.get("url", url) != url and not (url.endswith("?p=1") and q["url"] == url.split("?")[0])
            or q.get("source_sha256", sha) != sha or start + duration > seconds + .015):
        raise ValueError("同源片段的分 P、哈希或时间不符 " + path.name)
    return dict(q, url=url, source_sha256=sha, source_end_s=q.get("source_end_s", round(start + duration, 6)))


def _wave_match(wav, npz, frames):
    """Reproduce prepare()'s CPU waveform normalization; catch swapped, equal-length NPZs."""
    stereo = audio.decode(wav, 0, None)
    y = audio.resample(stereo.mean(1), audio.SR, 40000)
    filt = signal.butter(5, 48, "high", fs=40000, output="sos")
    y = signal.sosfiltfilt(filt, y).astype("f")[:frames * 400]
    y *= .9 * .95 / max(float(np.max(np.abs(y))), 1e-6) + .05
    y = np.clip(y, -.99, .99)
    with np.load(npz, allow_pickle=False) as z:
        if (any(z[k].dtype != np.float32 for k in ("f0", "phone", "audio")) or
                np.max(z["f0"]) >= 20000 or y.shape != z["audio"].shape or
                not np.allclose(z["audio"], y, rtol=0, atol=3e-6)):
            raise ValueError("NPZ 与原始 WAV 或训练精度不符 " + npz.name)


def _check_row(q, row, sources):
    if q.get("origin") != "真人歌曲分轨" or q.get("split") != "train":
        raise ValueError("只允许已复核的真人训练片段")
    reasons = sources.check(q)
    if re.search(r"周杰[伦倫]|林俊[杰傑]|陶[喆哲]|茜|搁浅|擱淺|安静|安靜|花海", q["title"]):
        reasons.append("保留歌手或测试曲")
    if reasons:
        raise ValueError("、".join(reasons) + " " + q["file"])
    items = row["fragments"]
    if (row["sha256"] != q["sha256"] or row["name"] != Path(q["file"]).name or
            row["split"] != "train" or not items or row["clips"] != len(items) or
            row["candidates"] != len(items) or any(f["flags"] or not f.get("clip") for f in items) or
            [[f["start"], f["end"]] for f in items] != q["regions"]):
        raise ValueError("存在漏片、标记或切点错误 " + q["file"])
    if (row["seconds"] != round(sum(f["end"] - f["start"] for f in items), 2) or
            any(row[k] != round(sum(f[k] for f in items), 2) for k in ("voiced_s", "g4_s", "c5_s"))):
        raise ValueError("片段汇总不一致 " + q["file"])


def _inspect():
    for name, sha in BASE_ANCHORS.items():
        if digest(_inside(BASE.parent, name)) != sha:
            raise ValueError("纯净微调基线版本变更 " + name)
    expected = read(BASE.parent / "逐段复核.json")["feature_sha256"]
    base, rows = _corpus(BASE)
    extra, additions = _corpus(STAGE)
    if not extra or read(_inside(MATERIALS, INPUT.name)) != extra:
        raise ValueError("独唱片段计划为空或与提取时不一致")
    if {p for p in WAVS.glob("*.wav")} != {MATERIALS / q["file"] for q in extra}:
        raise ValueError("入选 WAV 与计划清单不符")
    sources, originals = _sources(), {}
    files, bank, peaks = {}, {}, {}
    for folder, items, reports, prefix in ((BASE, base, rows, ""), (STAGE, extra, additions, "solo_")):
        for idx, (src, row) in enumerate(zip(items, reports, strict=True)):
            if prefix:
                src = items[idx] = _cut(src, originals)
            _check_row(src, row, sources)
            for f in row["fragments"]:
                path, sha, pcm = _feature(folder, f)
                name = prefix + path.name
                if name in files or not re.fullmatch(r"[A-Za-z0-9_-]+\.npz", name):
                    raise ValueError("特征名异常或重复 " + name)
                if not prefix and expected.get(name) != sha:
                    raise ValueError("基线 NPZ 哈希变化 " + name)
                if prefix:
                    _wave_match(MATERIALS / src["file"], path, round(f["end"] * 100))
                    peak, match = _near_copy(pcm, bank)
                    if peak >= .95:
                        raise ValueError(f"存在近重复波形 {name} 与 {match}")
                    peaks[name] = dict(peak=round(peak, 6), closest=match)
                    f["clip"] = name
                bank[name] = pcm
                files[name] = (path, sha)
        if not prefix and (len(files) != BASE_COUNT or files.keys() != expected.keys()):
            raise ValueError("基线片段数量或清单不符")
    if len(files) != BASE_COUNT + len(extra) or len({sha for _, sha in files.values()}) != len(files):
        raise ValueError("片段重复或缺失")
    plan, audit = base + extra, rows + additions
    hashes = {k: v[1] for k, v in files.items()}
    checksum = hashlib.sha256()
    for key, value in sorted(hashes.items()):
        checksum.update(key.encode("utf8"))
        checksum.update(bytes.fromhex(value))
    report = dict(base=_totals(base, rows), added=_totals(extra, additions), merged=_totals(plan, audit),
                  source_plan_sha256=digest(INPUT), stage_audit_sha256=digest(STAGE / "audit.json"),
                  base_anchors=BASE_ANCHORS, signature=checksum.hexdigest(),
                  feature_sha256=hashes, correlations=peaks)
    return plan, audit, files, report


def _absent(p):
    if p.exists() or p.is_symlink() or p.resolve() != p:
        raise FileExistsError("保留已有文件或重定向路径 " + str(p))


def _write(path, data, cleanup):
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf8", newline="") as f:
        cleanup.callback(path.unlink, missing_ok=True)
        f.write(payload)


def _copy(src, dest, cleanup):
    try:
        os.link(src, dest)
    except OSError:
        with src.open("rb") as f, dest.open("xb") as out:
            cleanup.callback(dest.unlink, missing_ok=True)
            shutil.copyfileobj(f, out)
        return False
    cleanup.callback(dest.unlink, missing_ok=True)
    return True


def _verify(plan, audit, files, report, ready=True):
    target = OUTPUT / "特征"
    record = read(_inside(OUTPUT, "筛查记录.json"))
    if (record["report"] != report or read(_inside(MATERIALS, MANIFEST.name)) != plan or
            read(_inside(target, "plan.json")) != plan or read(_inside(target, "audit.json")) != audit or
            digest(MANIFEST) != digest(target / "plan.json")):
        raise ValueError("合并清单与复核结果不符")
    for name, (src, sha) in files.items():
        if digest(src) != sha or digest(_inside(target / "train", name)) != sha:
            raise ValueError("原件或导出特征校验失败 " + name)
    if ready:
        require_features(target)
    return record["hard_links"]


def build(*, check=False, verify=False):
    if check and verify:
        raise ValueError("只能指定一种核查模式")
    if not check and not verify:
        _absent(OUTPUT)
        _absent(MANIFEST)
    plan, audit, files, report = _inspect()
    if verify:
        links = _verify(plan, audit, files, report)
    elif check:
        links = None
    else:
        target = OUTPUT / "特征"
        # Roll back only files we exclusively created, never pre-existing material.
        with ExitStack() as cleanup:
            for folder in (OUTPUT, target, target / "train", target / "holdout"):
                folder.mkdir()
                cleanup.callback(folder.rmdir)
            links = sum(_copy(src, target / "train" / name, cleanup)
                        for name, (src, _) in files.items())
            _write(target / "plan.json", plan, cleanup)
            _write(target / "audit.json", audit, cleanup)
            _write(MANIFEST, plan, cleanup)
            _write(OUTPUT / "筛查记录.json", dict(report=report, hard_links=links), cleanup)
            _verify(plan, audit, files, report, ready=False)
            _write(target / "READY", digest(target / "audit.json"), cleanup)
            require_features(target)
            cleanup.pop_all()
    return dict(hard_links=links, signature=report["signature"], added=report["added"]["全部"],
                merged=report["merged"]["全部"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只检查待合并数据")
    mode.add_argument("--verify", action="store_true", help="对照输入复查已有结果")
    print(json.dumps(build(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
