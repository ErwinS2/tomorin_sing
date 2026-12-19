"""Prepare CPU-only leave-one-video-out RVC features for the frozen 163 clips.

python -m training.arch_retrieval --root DIR [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")

import faiss
import numpy as np
import torch

from assets import ROOT, digest
from cover.voice import Retrieval
from training.longrun import atomic
from training.verify_ballads import read, require

HOME = ROOT / "训练记录" / "新训163"
RECEIPT = "84bca25104537826a7326c740d1012eb4a37f9e8ac9c2e40c1759b91d96d5870"
RATE = .52
K = 8


def source_map(plan, audit):
    """A BV identifies the whole video, including all of its parts and cuts."""
    result = {}
    for source, row in zip(plan, audit, strict=True):
        bv = source["bvid"]
        require(re.fullmatch(r"BV[A-Za-z0-9]{10}", bv) and "/video/" + bv in source["url"],
                "来源 BV 编号不符")
        require(row["sha256"] == source["sha256"] and row["split"] == source["split"] == "train",
                "来源与训练记录不一致")
        accepted = [f for f in row["fragments"] if "clip" in f]
        require(len(accepted) == row["clips"], "通过筛选的片段数量不符")
        for f in accepted:
            name = f["clip"]
            start = round(f["start"] * 100)
            require(Path(name).name == name and name.endswith(".npz") and name not in result and
                    not f["flags"], "文件名、筛选结果或来源重复")
            # prepare.features preserves up to 50 leading frames before the crop.
            require(min(start, 50) % 2 == 0, "训练片段未从 HuBERT 帧边界开始 " + name)
            result[name] = (bv, round(f["end"] * 100) - start)
    return result


def check_frames(phone, f0, frames):
    require(phone.shape == (frames, 768) and f0.shape == (frames,) and frames > 0 and
            phone.dtype == f0.dtype == np.float32 and np.isfinite(phone).all() and
            np.isfinite(f0).all() and f0.min() >= 0, "特征帧数、精度或数值异常")
    require(np.array_equal(phone[1::2], phone[::2][:frames//2]), "HuBERT 奇偶帧未对齐")


def corpus():
    receipt = HOME / "数据核验.json"
    require(digest(receipt) == RECEIPT, "163 段核验记录发生变化")
    cfg = read(receipt)
    base = HOME / "特征"
    index_path = HOME / "模型" / "voice.index"
    for key, path in (("index", index_path), ("plan", base / "plan.json"), ("audit", base / "audit.json")):
        require(digest(path) == cfg[key + "_sha256"], key + " 摘要不符")
    records = source_map(read(base / "plan.json"), read(base / "audit.json"))
    paths = sorted((base / "train").glob("*.npz"))
    require(len(records) == len(paths) == 163 and set(records) == {p.name for p in paths}
            == set(cfg["feature_sha256"]), "163 段训练库文件列表不符")
    index = faiss.deserialize_index(np.fromfile(index_path, dtype=np.uint8))
    require(isinstance(index, faiss.IndexFlatL2) and index.d == 768 and index.ntotal == cfg["vectors"],
            "163 段原始索引与预期不符")
    vectors = index.reconstruct_n(0, index.ntotal)
    del index
    clips, owners = {}, []
    for path in paths:
        bv, frames = records[path.name]
        require(digest(path) == cfg["feature_sha256"][path.name], "训练特征发生变化 " + path.name)
        with np.load(path, allow_pickle=False) as z:
            phone, f0 = z["phone"], z["f0"]
        check_frames(phone, f0, frames)
        offset = len(owners)
        owners.extend([bv] * len(phone[::2]))
        span = slice(offset, len(owners))
        require(np.array_equal(vectors[span], phone[::2]), "索引与训练帧不一致 " + path.name)
        clips[path.name] = (bv, span, f0)
    require(len(owners) == len(vectors) and len(set(owners)) == 29, "索引行数或来源数不符")
    return vectors, np.asarray(owners), clips


class OtherVideos:
    """Use an exact reduced index and map every hit back to the original row ID."""

    def __init__(self, vectors, owners, video):
        self.mapping = np.flatnonzero(owners != video)
        require(len(self.mapping) >= K, "同一 BV 以外的候选不足 8 帧")
        self.index = faiss.IndexFlatL2(vectors.shape[1])
        self.index.add(vectors[self.mapping])
        self.vectors = vectors

    def search(self, query, k):
        distances, local = self.index.search(query, k)
        require(k == K and np.isfinite(distances).all() and (local >= 0).all(), "检索不完整")
        self.ids = self.mapping[local]
        return distances, self.ids

    def mix(self, span, f0):
        query = self.vectors[span]
        require(len(query) == len(f0[::2]), "检索帧数与基频不符")
        # Exactly the inference code, including the 0.28 factor for unvoiced frames.
        bank = SimpleNamespace(vectors=self.vectors, idx=self)
        mixed = Retrieval.blend(bank, torch.from_numpy(query[None]), f0, RATE)[0].numpy()
        phone = np.repeat(mixed, 2, axis=0)[:len(f0)]
        check_frames(phone, f0, len(f0))
        return phone, self.ids


def save_phone(folder, name, phone):
    path = folder / name
    if path.exists():
        # A stopped job may have published the NPZ just before its group receipt.
        with np.load(path, allow_pickle=False) as z:
            require(z.files == ["phone"] and z["phone"].dtype == np.float32 and
                    np.array_equal(z["phone"], phone), "已存在不同的训练检索特征 " + name)
    else:
        with TemporaryDirectory(dir=folder) as tmp:
            new = Path(tmp) / name
            np.savez(new, phone=phone)
            new.rename(path)
    return digest(path)


def check_group(folder, receipt, owners, video, clips):
    require(set(receipt["files"]) == set(receipt["neighbors"]) == set(clips), "检索缓存片段错配")
    for name, (_, span, _) in clips.items():
        require(digest(folder / name) == receipt["files"][name], "缓存摘要不符 " + name)
        ids = np.asarray(receipt["neighbors"][name])
        require(ids.shape == (span.stop - span.start, K) and ids.dtype.kind in "iu" and
                ids.min() >= 0 and ids.max() < len(owners) and
                (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "近邻行号无效 " + name)
        require((owners[span] == video).all() and (owners[ids] != video).all(), "命中同一 BV " + name)


def build_group(folder, vectors, owners, video, clips, config, verify):
    path = folder / "evidence" / (video + ".json")
    if path.exists() and not verify:
        cached = read(path)
        require(cached["config"] == config, "缓存输入或算法已变化，请换用独立实验目录")
        check_group(folder, cached, owners, video, clips)
        return cached
    bank = OtherVideos(vectors, owners, video)
    files, neighbors = {}, {}
    changed = 0
    relative_sum = 0.
    for name, (_, span, f0) in clips.items():
        phone, ids = bank.mix(span, f0)
        if verify:
            require((folder / name).is_file(), "缺少特征 " + name)
        files[name] = save_phone(folder, name, phone)
        neighbors[name] = ids.tolist()
        difference = np.linalg.norm(phone[::2] - vectors[span], axis=1)
        changed += int(np.count_nonzero(difference))
        relative_sum += float(np.sum(difference / np.maximum(np.linalg.norm(vectors[span], axis=1), 1e-8),
                                     dtype=np.float64))
    result = dict(config=config, files=files, neighbors=neighbors, candidates=len(bank.mapping),
                  changed_rows=changed, relative_l2_sum=relative_sum)
    check_group(folder, result, owners, video, clips)
    if verify:
        require(read(path) == result, "重算与原检索记录不同 " + video)
    else:
        atomic(path, result)
    return result


def build(root, verify=False):
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    vectors, owners, clips = corpus()
    folder = root / "retrieval"
    manifest = folder / "manifest.json"
    complete = manifest.exists()
    require(not verify or complete, "检索尚未完成")
    if not verify:
        (folder / "evidence").mkdir(parents=True, exist_ok=True)
    config = dict(receipt=RECEIPT, rate=RATE, neighbors=K, exclusion="bvid",
                  algorithm=digest(Path(__file__)),
                  blend=hashlib.sha256(inspect.getsource(Retrieval.blend).encode()).hexdigest())
    files, evidence, candidate_counts = {}, {}, []
    changed, total = 0, 0.
    videos = np.unique(owners).tolist()
    for i, bv in enumerate(videos, 1):
        group = {name: spec for name, spec in clips.items() if spec[0] == bv}
        path = folder / "evidence" / (bv + ".json")
        require(not complete or path.is_file(), "缺少检索记录 " + bv)
        result = build_group(folder, vectors, owners, bv, group, config, verify)
        files.update(result["files"])
        evidence[bv] = digest(path)
        candidate_counts.append(result["candidates"])
        changed += result["changed_rows"]
        total += result["relative_l2_sum"]
        print(f"[{i}/{len(videos)}] {bv}  {len(group)} 段，候选 {result['candidates']} 帧", flush=True)
    require(set(files) == set(clips) == {p.name for p in folder.glob("*.npz")}, "检索输出文件列表不符")
    counts = [len(f0) for _, _, f0 in clips.values()]
    summary = dict(clips=len(clips), videos=len(videos), frames=sum(counts), odd_clips=sum(n%2 for n in counts),
                   index_rows=len(vectors), neighbors_checked=len(vectors)*K, same_video=0,
                   min_candidates=min(candidate_counts), max_candidates=max(candidate_counts),
                   changed_rows=changed, mean_relative_l2=total/len(vectors))
    report = dict(config=config, summary=summary, files=files, evidence=evidence)
    if complete:
        require(read(manifest) == report, "检索缓存与完整核验记录不同")
    else:
        atomic(manifest, report)
    print("已核验", summary, flush=True)
    return report


if __name__ == "__main__":
    import msvcrt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--verify", action="store_true", help="逐帧重算近邻与混合结果")
    args = parser.parse_args()
    if not args.verify:
        args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "retrieval.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        build(args.root, args.verify)
