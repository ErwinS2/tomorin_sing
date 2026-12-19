"""Build a fresh 163-clip real-only corpus without modifying previous datasets.

Run python -B -m training.dataset163 to extract ten reviewed cuts, merge and index.
Use --verify for a CPU-only full check of the frozen inputs and published dataset.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from assets import ROOT, digest
from train import require_features, index_features
from training.expand_high import _inside, _feature, _near_copy, _totals, read
from training.solo_dataset import MATERIALS, RECORDS, _check_row, _corpus, _sources, _wave_match
from training.retrain_preflight import BASE, DEST, FIRST, check_base

PLAN = DEST / "首试10段.json"
FROZEN = "f156cabe9c2163f3d3f1cdb4f918a7447e463de4267618b7977747cf12ef43eb"
OUT = RECORDS / "新训163"
STAGE = OUT / "增量特征"
TARGET = OUT / "特征"
MODEL = OUT / "模型"
RAW = Path("持续寻声/来源")


def checked(root, name, expected):
    path = _inside(root, name)
    if digest(path) != expected:
        raise ValueError("文件摘要不符 " + str(path))
    return path


def selection():
    plan = read(checked(DEST, PLAN.name, FROZEN))
    report = read(checked(ROOT, plan["audit_path"], plan["audit_sha256"]))
    for path, sha in report["inputs"].items():
        # The collector may continue working. No use of its mutable Python code.
        if Path(path).suffix == ".json":
            checked(ROOT, path, sha)
    accepted = [r for r in report["clips"] if r["group"] == FIRST]
    if len(accepted) != 10 or len({r["sha256"] for r in accepted}) != 10:
        raise ValueError("优先组数量或原片哈希异常")
    result = []
    for cut, r in zip(plan["new_clips"], accepted, strict=True):
        if (any(v != r[k] for k, v in cut.items()) or r["overlap_s"]
                or r["normalized"]["reject"] or r["raw_metrics"]["reject"]):
            raise ValueError("复听片段与通过预审的原片不一致")
        checked(MATERIALS, r["file"], r["sha256"])
        checked(ROOT, r["stem_file"], r["stem_sha256"])
        checked(MATERIALS, RAW / (r["bvid"] + ".m4a"), r["source_sha256"])
        q = {k: r[k] for k in ("title", "file", "bvid", "url", "sha256", "offset_s",
                                "source_sha256", "source_end_s", "stem_file", "stem_sha256")}
        result.append(dict(q, split="train", origin="真人歌曲分轨", regions=[[0, r["seconds"]]],
                           max_side_db=-12, metadata=dict(r["normalized"], review=r["review"],
                           double_c5_s=r["c5"], double_e5_s=r["e5"], double_f5_s=r["f5"])))
    return result


def stage_plan(items):
    return [dict(q, file=Path(os.path.relpath(MATERIALS / q["file"], OUT)).as_posix()) for q in items]


def write(path, data):
    with path.open("x", encoding="utf8", newline="") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def extract():
    from training.prepare import prepare
    import torch
    torch.set_num_threads(3)
    selected = selection()
    if OUT.resolve() != OUT:
        raise ValueError("数据准备目录重定向")
    OUT.mkdir(exist_ok=True)
    src = OUT / "提取计划.json"
    if src.exists():
        if read(_inside(OUT, src.name)) != stage_plan(selected):
            raise ValueError("提取计划变更")
    else:
        write(src, stage_plan(selected))
    if not STAGE.exists():
        prepare(src, STAGE, "cuda")
    plan, rows = _corpus(STAGE)
    if plan != stage_plan(selected) or len(rows) != 10 or any(row["clips"] != 1 for row in rows):
        raise ValueError("增量片段未完整提取")
    print("已验证 10 段 HuBERT、RMVPE 特征", flush=True)


def inspect():
    selected = selection()
    src_plan, new = _corpus(STAGE)
    if src_plan != stage_plan(selected) or len(new) != 10:
        raise ValueError("增量与预审文件不同")
    sources = _sources()
    bank, stats = check_base(sources)
    base, old = _corpus(BASE)
    files = {f: BASE / "train" / f for f in bank}
    peaks = {}
    for q, row in zip(selected, new, strict=True):
        _check_row(q, row, sources)
        frag, = row["fragments"]
        path, _, pcm = _feature(STAGE, frag)
        _wave_match(MATERIALS / q["file"], path, round(frag["end"] * 100))
        peak, other = _near_copy(pcm, bank)
        name = "new_" + path.name
        if peak >= .95 or name in files:
            raise ValueError("新增特征重复 " + name)
        peaks[name] = dict(peak=round(peak, 6), closest=other)
        files[name] = path
        bank[name] = pcm
        frag["clip"] = name
    full, rows = base + selected, old + new
    hashes = {k: digest(v) for k, v in files.items()}
    if len(files) != 163 or len(set(hashes.values())) != 163:
        raise ValueError("特征总数或哈希异常")
    report = dict(base=stats, selection=FROZEN, added=_totals(selected,new)["全部"],
                  merged=_totals(full,rows)["全部"], feature_sha256=hashes, correlations=peaks,
                  simultaneous_c5_s=round(stats["c5"] + sum(s["metadata"]["double_c5_s"] for s in selected),2),
                  simultaneous_e5_s=round(stats["e5"] + sum(s["metadata"]["double_e5_s"] for s in selected),2),
                  excluded_titles=sorted(sources.test_titles))
    return full, rows, files, report


def verify_index(folder, path):
    import faiss
    import numpy as np
    idx = faiss.deserialize_index(np.fromfile(path, dtype="uint8"))
    if not isinstance(idx, faiss.IndexFlatL2) or idx.d != 768:
        raise ValueError("索引类型或维度不正确")
    pos = 0
    for src in sorted((folder / "train").glob("*.npz")):
        with np.load(src, allow_pickle=False) as archive:
            expected = archive["phone"][::2]
        if pos + len(expected) > idx.ntotal or not np.array_equal(
                idx.reconstruct_n(pos, len(expected)), expected):
            raise ValueError("索引向量与训练特征不一致 " + src.name)
        pos += len(expected)
    if pos != idx.ntotal:
        raise ValueError("索引多出向量")
    return pos


def build(verify=False):
    import shutil
    from tempfile import TemporaryDirectory
    if OUT.resolve() != OUT or MODEL.resolve() != MODEL or TARGET.resolve() != TARGET:
        raise ValueError("检测到数据目录重定向")
    if not verify:
        extract()
    plan, rows, files, report = inspect()
    entry = MODEL / "voice.index"
    receipt = OUT / "数据核验.json"
    if not verify:
        if any(p.exists() or p.is_symlink() for p in (entry, receipt, TARGET)):
            raise FileExistsError("已有正式输出，请使用 --verify")
        with TemporaryDirectory(dir=OUT) as tmp:
            stage = Path(tmp)
            features = stage / "特征"
            (features / "train").mkdir(parents=True)
            (features / "holdout").mkdir()
            for name, source in files.items():
                shutil.copyfile(source, features / "train" / name)
                checked(features / "train", name, report["feature_sha256"][name])
            write(features / "plan.json", plan)
            write(features / "audit.json", rows)
            (features / "READY").write_text(digest(features / "audit.json"), "ascii")
            require_features(features)
            index_features(features, stage)
            verify_index(features, stage / "voice.index")
            MODEL.mkdir(exist_ok=True)
            (stage / "voice.index").rename(entry)
            features.rename(TARGET)
    if _corpus(TARGET) != (plan, rows):
        raise ValueError("正式特征清单发生变化")
    for name, sha in report["feature_sha256"].items():
        checked(TARGET / "train", name, sha)
    report.update(vectors=verify_index(TARGET, _inside(MODEL, entry.name)),
                  index_sha256=digest(entry), plan_sha256=digest(TARGET / "plan.json"),
                  audit_sha256=digest(TARGET / "audit.json"))
    if not verify:
        write(receipt, report)
    if read(_inside(OUT, receipt.name)) != report:
        raise ValueError("正式特征与索引复核失败")
    print(json.dumps({k:v for k,v in report.items()
                      if k not in ("feature_sha256", "correlations","excluded_titles")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    build(parser.parse_args().verify)
