"""Freeze two held-out live a cappella passages, without source separation."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "3"

import numpy as np
import torch
from assets import ROOT, digest
from cover import audio, voice
from training import selected11, voc13_cache as frozen
from training.guard11 import read, write, require, stamp

CACHE = ROOT / ".cache/air14/raw"
LIB = ROOT / "训练素材/持续寻声/发声专项"
LABELS = LIB / "有效区间.json"
GROUPS = (("Z01",), ("Z13", "Z14"))
TITLES = ("名無声", "焚音打")


def source(i):
    selected = {r["编号"]: r for r in read(LABELS)["片段"]}
    clips = [selected[k] for k in GROUPS[i]]
    start, end = clips[0]["原音秒"][0], clips[-1]["原音秒"][1]
    url = clips[0]["链接"]
    bv = url.split("/video/")[1].split("/")[0]
    path = LIB / "来源" / (bv + ".m4a")
    sha = digest(path)
    require(sha == read(path.with_suffix(".json"))["sha256"], "现场原始音频变化")
    # Keep both performances completely out of the selected voice's training set.
    train = read(frozen.train11.data11.PLAN)
    require(all(r.get("bvid") != bv and r.get("source_sha256") != sha for r in train),
            "清唱探针与 G 训练来源重叠")
    spots = []
    t = start
    for clip in clips:
        a, b = clip["原音秒"]
        require(a == t and clip["链接"] == url and clip["曲名"] == TITLES[i], "来源或时间轴异常")
        for tag in clip["标签"]:
            u, v = tag["原音"]
            intervals = [[round(a + x - start, 4), round(a + y - start, 4)]
                         for x, y in tag["有效区间"]]
            require(a <= u < v <= b, "标注越界")
            spots.append(dict(id=clip["编号"], label=tag["标记"], start=round(u-start, 4),
                              end=round(v-start, 4), effective=intervals))
        t = b
    return path, dict(title=TITLES[i], ids=list(GROUPS[i]), url=url, source_sha256=sha,
                      source_file=path.relative_to(ROOT).as_posix(), labels_sha256=digest(LABELS),
                      start_s=start, end_s=end, seconds=round(end-start, 4), spots=spots,
                      sr=audio.SR, shift=7, separation=False)


def load(i):
    folder = CACHE / str(i)
    row = read(folder / "meta.json")
    receipt = read(folder / "cache.json")
    require(receipt["identity"] == row["identity"] and receipt["cuts"] == row["cuts"]
            and receipt["files"] == row["chunks"], "清唱声码器缓存来源不一致")
    data = {}
    for name, sha in row["files"].items():
        path = folder / (name + ".npy")
        require(digest(path) == sha, "清唱缓存变化 " + name)
        data[name] = np.load(path, allow_pickle=False)
    return data, row


def chunks(i, identity, device):
    folder = CACHE / str(i)
    receipt = read(folder / "cache.json")
    require(receipt["identity"] == identity, "清唱来源不一致")
    cuts = receipt["cuts"]
    for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
        path = folder / f"{j}.pt"
        require(digest(path) == receipt["files"][path.name], "清唱分块变化")
        yield j, a, b, torch.load(path, map_location=device, weights_only=True)


def collect(i):
    import faiss
    path, row = source(i)
    model, index, spec = selected11.resolve()
    require(index == frozen.train11.data11.INDEX, "G 索引不同")
    folder = CACHE / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    # Seeking into AAC before resampling can shift the window by a fraction of
    # a millisecond. Decode from zero and slice the 44.1 kHz timeline once.
    ffmpeg = audio.ffmpeg
    with patch.object(audio, "ffmpeg", lambda args: ffmpeg(["-threads", "1", "-filter_threads", "1", *args])):
        timeline = audio.decode(path, 0, row["end_s"] + 1)
    guide = timeline[round(row["start_s"]*audio.SR):round(row["end_s"]*audio.SR)].copy()
    del timeline
    require(guide.shape == (round(row["seconds"]*audio.SR), 2), "清唱解码长度异常")
    x, hz, cuts, plan = voice.analyze(guide, "cpu", 7)
    plan.update(retrieval_mode="base", phrasing=False, noise_scale=.66666, synthesis_seed=2026)
    require(plan["rvc_semitones"] == 7 and plan["vocal_post_semitones"] == 0, "移调错误")
    data = dict(guide=guide, x=x, hz=hz)
    identity = dict(input=row["source_sha256"], guide=stamp(guide), pitch=stamp(hz), x=stamp(x),
                    seed=2026, model_sha256=spec["weights"], index_sha256=spec["index"],
                    epoch=spec["epoch"], steps=spec["steps"], selection=spec["selection"],
                    device="cpu", cache_code=digest(Path(frozen.__file__)), raw_code=digest(Path(__file__)))
    row.update(cuts=list(map(int,cuts)), plan=plan, identity=identity, n=len(guide))
    # Reuse the original capture itself. Patching is scoped to this single CPU process.
    limit = faiss.omp_set_num_threads
    with TemporaryDirectory(dir=CACHE) as staging:
        with patch.object(frozen, "CACHE", Path(staging)), patch.object(frozen, "TITLES", TITLES), \
             patch.object(frozen, "inputs", return_value=(model, folder, data, row, identity)), \
             patch.object(faiss, "omp_set_num_threads", lambda n: limit(min(n, 3))):
            frozen.collect(i)
        staged = Path(staging) / str(i)
        for name in [*read(staged / "cache.json")["files"], "cache.json"]:
            (staged / name).replace(folder / name)
    row["files"] = {}
    for name, arr in data.items():
        target = folder / (name + ".npy")
        np.save(target, arr, allow_pickle=False)
        row["files"][name] = digest(target)
    row["chunks"] = read(folder / "cache.json")["files"]
    write(folder / "meta.json", row)
    load(i)
    for j, a, b, d in chunks(i, identity, "cpu"):
        require(all(v.device.type == "cpu" and torch.isfinite(v).all() for v in d.values()),
                "清唱缓存有无效输入")
        print(i, TITLES[i], j, a, b, tuple(d["z"].shape), tuple(d["osc"].shape), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    for idx in map(int, sys.argv[1:] or ("0", "1")):
        collect(idx)
