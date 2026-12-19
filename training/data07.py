"""Frozen, local-only singer extension and cross-song retrieval rehearsal for F.

Prepare once with python -m training.data07 --prepare, audit with --audit.
Do not change E's feature store, P0, its historical labels, or its FAISS index.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal
import soundfile as sf
import torch

from assets import ROOT, digest, verified
from cover import audio, articulation, voice
from cover.phrase_plan import plan
from training import engine, performance_train as pt, prepare, p0_holdout as p0
from training.p0_holdout import require, read, relative
from training.retrain163 import FEATURES


HOME = ROOT/"训练记录/架构07/数据"
INDEX = HOME/"voice.index"
MANIFEST = HOME/"核验.json"
MEDIA = ROOT/"训练素材"
A = MEDIA/"持续寻声/发声专项"
REAL = A/"01真人/核验.json"
REVIEW = A/"01真人/听评.json"
THIRD = A.parent/"第三轮精选/试听清单.json"
RISK = ROOT/"训练记录/纯度核查/高风险.json"
LOCKS = {
    REAL: "839fe148d1c3a74635c9f349e7481e829ac6266b2341c5792b2c7e0476ca8456",
    REVIEW: "a031cc67b81039da59c6f71000d3beb65d37d12d80fdc7e603c5e03748dbd5c8",
    THIRD: "c378afab50158719d125c333f9c93584acb5fd51ea4ccbd83a588de042e62781",
    RISK: "45d8dd57e548cf30262ee770f120b86706e6b1f82623a57a2aac9363de09d5cc",
    p0.MANIFEST: p0.FROZEN,
    p0.LABELS: "a377822142ca85c94c33f7e0a8b41378187e88457f8506a9558ced1c359deb1b",
}
RATE, BYPASS, K = .52, .15, 8


def screening(row):
    """Additional conservative limits on top of reviewed source + normalized audio."""
    raw, norm = row["metrics"], row["normalized_check"]
    reasons = []
    if row["duplicates_flagged"] or row["near_copy"]["part_peak"] >= .8:
        reasons.append("疑似重叠")
    if raw["flags"] or raw["reject"] or norm["reject"]:
        reasons.append("原片或归一化复检异常")
    if min(raw["speaker"], norm["speaker"]) < .45:
        reasons.append("常规声纹相似度低于 0.45")
    if raw["side_db"] > -14.:
        reasons.append("侧声强于 −14 dB")
    if max(raw["harmonic_peak"], norm["harmonic_peak"]) >= .014:
        reasons.append("二基频风险偏高")
    if max(raw["weak"], norm["weak"]) > .10 or raw["periodicity"] < .90:
        reasons.append("周期证据弱")
    return reasons


def lock():
    for path, expected in LOCKS.items():
        require(digest(path) == expected, "审核依据已改变 "+str(path))


def reserved():
    d = read(p0.MANIFEST)
    black, = [x for x in read(ROOT/"输入/慢情歌对照/曲目.json") if x["title"] == "黑色幽默"]
    require(black["sha256"] == digest(ROOT/"输入/慢情歌对照"/black["file"]) ==
            "ef138493ae599a73fc4bc9aa3903b0866ba2c390aeae785d3566d361178ddb47", "对照曲发生变化")
    require(digest(p0.SONG) == p0.SONG_SHA, "对照曲发生变化")
    refs = list(d["references"])
    # A different performance from any approved training track. Reserve the
    # *whole title*, including all other versions, even beyond these two clips.
    for item in read(THIRD):
        if item["bvid"] == "BV1xzcuewEKT" and item["offset_s"] in (167.31, 176.81):
            require(not item["metrics"]["reject"] and not item["normalized_check"]["reject"]
                    and item["metrics"]["speaker"] >= .50 and item["metrics"]["harmonic_peak"] < .01
                    and digest(A.parent/"来源/BV1xzcuewEKT.m4a") == item["source_sha256"]
                    and digest(ROOT/item["stem_file"]) == item["stem_sha256"], "额外真人参考异常")
            refs.append(dict(item, id="R"+str(round(100*item["offset_s"])), split="reference_only",
                             path=relative(MEDIA/item["file"]), duration=item["metrics"]["seconds"]))
    require(len(refs) == 4 and len({x["source_sha256"] for x in refs}) == 2, "真人参考分组异常")
    for row in refs:
        require(digest(ROOT/row["path"]) == row["sha256"], "留出波形已改变")
    return refs, [dict(d["practical_comparison"], voice_semitones=7, backing_semitones=7),
                  dict(black, split="comparison_only", voice_semitones=7, backing_semitones=7)]


def check_provenance(base):
    """Do not silently include a disputed past clip in a new run."""
    lock()
    risks = read(RISK)
    for x in base.rows.values():
        require(x["reviewed"] and x["origin"] == "真人歌曲分轨", "未通过历史听评")
        for y in risks:
            overlap = (x["song_source"] == y["url"] and
                       max(x["start"], y["start"]) < min(x["end"], y["end"]))
            require(x["sha256"] != y["sha256"] and not overlap, "命中已知高风险片段 "+x["id"])
    refs, songs = reserved()
    old = read(FEATURES/"plan.json")
    picked, rejected = [], {}
    for x in read(REAL):
        reason = screening(x)
        if reason:
            rejected[x["id"]] = reason
            continue
        require(x["source_sha256"] == digest(ROOT/x["source_file"]) and
                x["stem_sha256"] == digest(ROOT/x["stem_file"]) and
                digest(MEDIA/x["file"]) == x["sha256"], "专项片源异常")
        hits = p0.identifiers(x) & p0.occupied(old)
        require(not any(k != "同曲" for k, _ in hits), "旧来源重复")
        picked.append(dict(x, split="train", origin="真人歌曲分轨"))
    p0.check_plan(old + picked, refs + songs)
    return refs, songs, picked, rejected


def waveform(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return p0.mono(data.mean(1), sr)


def nearest(x, others):
    peak, tag = max((p0.correlation(x, wave), name) for name, wave in others.items())
    require(peak < p0.THRESHOLD, f"存在重复波形 {tag} {peak}")
    return dict(id=tag, peak=round(peak, 6))


def overlaps(base, refs, additions):
    old = {base.rows[p]["id"]:p0.mono(base.clips.get(p)[0], 40000) for p in base.files}
    for row in additions:
        x = waveform(MEDIA/row["file"])
        row["nearest07"] = nearest(x, old)
        old[row["id"]] = x
    for r in refs:
        r["nearest07"] = nearest(waveform(ROOT/r["path"]), old)


def annotation(review, n):
    # A soft note is not necessarily breathy. Assign pitched breath only
    # where the listening note explicitly identified an airy beginning.
    uid, _, *labels = review
    spots = []
    for key, start, end in labels:
        kind = {"气转实":"气实转换", "实转气":"气实转换", "尾":"实声转轻",
                "吸":"换气", "低":"中低音浊音", "高":"高音延音",
                "强弱":"强弱交替", "轻":"轻声"}[key]
        if key == "轻" and uid in ("P01", "P04", "P07", "P09", "P13"):
            kind = "带音高气声"
        a, b = round(start*100), min(n, round(end*100))
        if b <= a:
            continue
        # Fit each supervised interval into a decoder window with a margin.
        count = (b-a+69)//70
        bounds = np.linspace(a, b, count+1).round().astype(int).tolist()
        for lo, hi in zip(bounds, bounds[1:]):
            spots.append(dict(label=kind, start=lo/100, end=hi/100, source=key))
    return spots


def extract(out, additions):
    from vendor.rvc.rmvpe import RMVPE
    hubert = voice.load_hubert("cpu")
    rmvpe = RMVPE(str(verified("rmvpe.pt")), False, device="cpu")
    reviews = {r[0]:r for r in read(REVIEW)}
    sos = signal.butter(5, 48, "high", fs=40000, output="sos")
    labels = []
    for j, item in enumerate(additions, 164):
        stem = ROOT/item["stem_file"]
        m = read(stem.with_suffix(".json"))
        require(m["source"] == item["source_sha256"] and m["url"] == item["url"]
                and m["sha256"] == item["stem_sha256"], "分轨元数据不符")
        stereo, sr = sf.read(stem, dtype="float32", always_2d=True)
        clip, cr = sf.read(MEDIA/item["file"], dtype="float32", always_2d=True)
        i = round(100*(item["offset_s"]-m["start"]))
        j_end = round(100*(item["source_end_s"]-m["start"]))
        orig = stereo[i*441:j_end*441]
        require(sr == cr == audio.SR and i >= 0 and orig.shape == clip.shape and
                np.corrcoef(orig[441:-441].ravel(), clip[441:-441].ravel())[0, 1] > .999,
                "专项切片位置不符")
        # Exclude the next word heard at the end of P04. Keep context outside
        # the supervised interval for RMVPE, HuBERT and the phrase planner.
        end = j_end - (13 if item["id"] == "P04" else 0)
        left, right = max(0, i-600), min(len(stereo)//441, end+600)
        stereo = stereo[left*441:right*441]
        i, end = i-left, end-left
        x, hz, _, _ = voice.analyze(stereo, "cpu", 0, pitch_model=rmvpe)
        hz = hz[:right-left]
        mono, diff = stereo.mean(1), (stereo[:, 0]-stereo[:, 1])*.5
        level = audio.rms10(mono)
        stats = prepare.assess(hz[i:end], level[i:end], audio.rms10(diff)[i:end],
                               prepare.periodicity(x, hz)[i:end], .068*np.percentile(level, 97), -14.)
        require(not stats["flags"], f"专项训练特征复测异常 {item['id']} {stats}")
        wave = signal.sosfiltfilt(sos, audio.resample(mono, sr, 40000)).astype("f")[i*400:end*400].copy()
        wave *= .855 / max(float(np.max(abs(wave))), 1.e-6) + .05
        phone = prepare.features(hubert, x, i, end, "cpu")
        cues = plan(hz, vibrato=0.)[1][i:end]
        name = "F07_"+item["id"]+".npz"
        file = out/name
        np.savez(file, audio=wave.clip(-.99, .99), f0=hz[i:end], phone=phone, cues=cues)
        engine._read_clip(file)
        note = reviews[item["id"]]
        labels.append(dict(id=f"T{j:03d}", group="train", status="已入训", origin=item["origin"],
                           source_id=item["id"], title=item["title"], start=item["offset_s"],
                           end=round(item["offset_s"]+(end-i)/100, 2), frames=end-i, context=[i, len(hz)-end],
                           song_source=item["url"], source_sha256=item["source_sha256"],
                           path=relative(HOME/name), sha256=digest(file), duplicate_of="", reviewed=True,
                           statistics=stats, reason=note[1], spots=annotation(note, end-i)))
        print(name, stats, flush=True)
    return labels


def _layout(files, rows, clips):
    vectors, anchors, ranges = [], [], {}
    start = 0
    for path in files:
        wave, hz, phone = clips.get(path)
        bank = phone[::2]
        keep, _ = articulation.boundaries(audio.resample(wave, 40000, 16000), hz)
        keep = np.pad(keep, (0, len(keep)%2), mode="edge").reshape(-1, 2).mean(1)
        anchors.append(keep*np.where(hz[::2] > 0, RATE, RATE*.28).astype("f"))
        vectors.append(bank)
        ranges[path] = slice(start, start+len(bank))
        start += len(bank)
    owner = np.repeat(np.arange(len(files)), [len(bank) for bank in vectors])
    keys = [p0.identifiers(rows[p]) for p in files]
    # Exclude the entire BV (all pages), all known hashes and each title.
    allowed = np.array([[not bool(a & b) for b in keys] for a in keys], dtype=bool)
    return np.concatenate(vectors), np.concatenate(anchors), ranges, owner, allowed


def _neighbors(bank, owner, allowed):
    """Exact squared L2 top-8 in batches. Apply the exclusions before ranking."""
    require(np.all(allowed[:, owner].sum(axis=1) >= K), "跨录音检索库不足")
    vectors = torch.from_numpy(bank)
    norm = vectors.square().sum(1)
    owner = torch.from_numpy(owner)
    permit = torch.from_numpy(allowed)
    items = []
    for a in range(0, len(bank), 256):
        sl = slice(a, a+256)
        distances = torch.addmm(norm[sl, None]+norm[None, :], vectors[sl], vectors.T, alpha=-2.)
        distances.masked_fill_(~permit[owner[sl]][:, owner], torch.inf)
        ids = distances.topk(K, dim=1, largest=False).indices
        items.append(ids.numpy().astype("i"))
    return np.concatenate(items)


def _match(bank, ids, owner, allowed):
    require(ids.shape == (len(bank), K) and ids.dtype == np.int32 and
            ids.min() >= 0 and ids.max() < len(bank) and
            np.all(allowed[owner[:, None], owner[ids]]) and
            np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0), "跨曲检索混入重复或同源邻居")
    out = np.empty_like(bank)
    for a in range(0, len(bank), 512):
        sl = slice(a, a+512)
        neighbors = bank[ids[sl]]
        delta = neighbors-bank[sl, None, :]
        distance = np.einsum("nkd,nkd->nk", delta, delta)
        weights = np.maximum(distance, 1.e-5)**-2
        weights /= weights.sum(1, keepdims=True)
        out[sl] = np.einsum("nk,nkd->nd", weights, delta)
    return out


def compile_features(out, base, labels, refs, songs, picked, rejected):
    import faiss
    rows = dict(base.rows)
    for row in labels:
        path = out/Path(row["path"]).name
        require(digest(path) == row["sha256"], "专项特征发生变化")
        rows[path] = row
    files = sorted(rows, key=lambda p:p.name)
    bank, strength, spans, owner, allowed = _layout(files, rows, base.clips)
    print("准备跨曲检索", bank.shape, flush=True)
    idx = faiss.IndexFlatL2(768)
    idx.add(bank)
    faiss.serialize_index(idx).tofile(out/INDEX.name)
    ids = _neighbors(bank, owner, allowed)
    np.save(out/"跨曲.npy", ids, allow_pickle=False)
    manifest = dict(approved=picked, excluded=rejected, labels=labels,
                    references=refs, comparison=songs, old_signature=pt.FROZEN,
                    worklist=[p.name for p in files], signature=engine._signature(files),
                    audit={relative(k):h for k,h in LOCKS.items()},
                    retrieval=dict(rate=RATE, bypass=BYPASS, k=K, vectors=len(bank),
                                   neighbors=digest(out/"跨曲.npy"), index=digest(out/INDEX.name),
                                   pairs=int(len(bank)*K), allowed_clip_pairs=int(allowed.sum()),
                                   min_rate=round(float(strength.min()), 6),
                                   mean_rate=round(float(strength.mean()), 6)))
    (out/MANIFEST.name).write_bytes(p0.encode(manifest))
    (out/"READY").write_text(digest(out/MANIFEST.name), "ascii")
    print(manifest["retrieval"], flush=True)


class _Context:
    def __init__(self, old, new):
        self.old, self.new = old, new

    def get(self, path):
        if path not in self.new:
            return self.old.get(path)
        return self.new[path][0]

    def summary(self):
        result = self.old.summary()
        for _, (left, right) in self.new.values():
            result["clips"] += 1
            result["left_frames"] += left
            result["right_frames"] += right
            result["extended" if left or right else "local"] += 1
        result["tracks"] += len({v["source_sha256"] for v in read(MANIFEST)["approved"]})
        return result


class Corpus(pt.Corpus):
    """Same example, batch and AttackSampler interfaces as E, with audited additions."""
    def __init__(self):
        super().__init__(cache=True)
        import faiss
        require(digest(MANIFEST) == (HOME/"READY").read_text("ascii"), "F 版数据清单发生变化")
        info = read(MANIFEST)
        refs, songs, picked, rejected = check_provenance(self)
        strip = lambda rows: [{k:v for k,v in r.items() if k != "nearest07"} for r in rows]
        require(refs == strip(info["references"]) and songs == info["comparison"] and
                picked == strip(info["approved"]) and rejected == info["excluded"], "训练资格或留出变更")
        require(len(info["labels"]) == len(picked), "专项标签数量不一致")
        context = {}
        for row, source in zip(info["labels"], picked, strict=True):
            p = HOME/("F07_"+source["id"]+".npz")
            require(row["path"] == relative(p) and digest(p) == row["sha256"]
                    and row["source_id"] == source["id"] and row["title"] == source["title"]
                    and row["source_sha256"] == source["source_sha256"] and row["song_source"] == source["url"]
                    and row["origin"] == "真人歌曲分轨", "未经批准的专项特征")
            with np.load(p, allow_pickle=False) as f:
                cues = f["cues"]
            require(cues.shape == (row["frames"], 4) and cues.dtype == np.float32
                    and np.isfinite(cues).all(), "上下文无效")
            context[p] = cues, row["context"]
            self.rows[p] = row
        self.files = sorted(self.rows, key=lambda p:p.name)
        require(info["worklist"] == [p.name for p in self.files] and
                engine._signature(self.files) == info["signature"], "训练序列或特征摘要不符")
        self.context = _Context(self.context, context)
        self.label_sha = digest(MANIFEST)
        self.groups = {p:r["source_sha256"] for p,r in self.rows.items()}
        self.songs = {p:p0.song_key(r["title"]) for p,r in self.rows.items()}
        self.retrieval = info["retrieval"]
        require(digest(INDEX) == self.retrieval["index"] and digest(HOME/"跨曲.npy") == self.retrieval["neighbors"],
                "检索库或跨曲邻居摘要不符")
        bank, strength, spans, owner, allowed = _layout(self.files, self.rows, self.clips)
        idx = faiss.deserialize_index(np.fromfile(INDEX, dtype="uint8"))
        require(isinstance(idx, faiss.IndexFlatL2) and idx.d == bank.shape[1] and idx.ntotal == len(bank)
                and np.array_equal(idx.reconstruct_n(0, idx.ntotal), bank), "索引并非仅来自本轮入训人声")
        ids = np.load(HOME/"跨曲.npy", allow_pickle=False)
        correction = _match(bank, ids, owner, allowed) * strength[:, None]
        self.delta = {p:torch.from_numpy(correction[sl]) for p,sl in spans.items()}


def configuration(data):
    for p in data.files:
        data.context.get(p)
    return dict(signature=engine._signature(data.files), index=digest(INDEX), labels=data.label_sha,
                context=data.context.summary(), audit=digest(MANIFEST), clips=len(data.files),
                retrieval07=data.retrieval)


def _bypass(name, step):
    seed = hashlib.sha256(f"F07:{step}:{name}".encode("utf8")).digest()
    return int.from_bytes(seed[:8], "big") < BYPASS*2**64


def augment(batch, paths, data, step):
    """Rehearse retrieval without advancing global RNG or modifying labels or source features."""
    require(isinstance(step, int) and step >= 0 and len(paths) == len(batch.phone), "增强步数或批次无效")
    deltas = []
    for p in paths:
        delta = data.delta[p]
        deltas.append(torch.zeros_like(delta) if _bypass(p.name, step) else delta)
    pad = torch.nn.utils.rnn.pad_sequence(deltas, batch_first=True)
    change = pad.to(batch.phone).repeat_interleave(2, dim=1)[:, :batch.phone.shape[1]]
    require(change.shape == batch.phone.shape, "检索增强特征网格不符")
    valid = torch.arange(change.shape[1], device=change.device)[None, :] < batch.lengths[:, None]
    return replace(batch, phone=batch.phone+change*valid.unsqueeze(-1))


def build():
    require(not HOME.exists(), "已有架构 07 特征，请改用 --audit")
    HOME.parent.mkdir(exist_ok=True, parents=True)
    base = pt.Corpus(cache=True)
    refs, songs, picked, rejected = check_provenance(base)
    overlaps(base, refs, picked)
    with TemporaryDirectory(dir=HOME.parent) as tmp:
        out = Path(tmp)/"数据"
        out.mkdir()
        labels = extract(out, picked)
        compile_features(out, base, labels, refs, songs, picked, rejected)
        out.rename(HOME)


if __name__ == "__main__":
    from training.attack_sampler import AttackSampler
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.prepare:
        build()
    dataset = Corpus()
    AttackSampler(dataset)
    print(json.dumps(configuration(dataset), ensure_ascii=False, indent=2))
