"""Rebuild dataset 10 on CPU. Use --all --watch during clean-up, or --finalize later.

Incoming JSON and audio paths are relative to the project root. Feature extraction
is independent per clip. Only 入选.json can promote a cache entry to train/.
Only the approved real subset supplies retrieval vectors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "4")

import numpy as np
from scipy import signal
import soundfile as sf
import torch

from assets import ROOT, ASSETS, digest, verified
from cover import audio, voice, phrase_plan
from training import engine, prepare


HOME = ROOT/"训练记录"/"数据集10"
KINDS = ("real", "ai", "synthetic")
FIELDS = ("id", "kind", "title", "file", "sha256", "frames")
MODEL_KEYS = ("rmvpe.pt", "hubert_base/config.json", "hubert_base/pytorch_model.bin")
RECIPE = dict(version=1, models={k: ASSETS[k][1] for k in MODEL_KEYS},
              code={k: digest(ROOT/k) for k in (
                  "training/features10.py", "cover/phrase_plan.py", "training/prepare.py",
                  "cover/voice.py", "cover/audio.py", "vendor/rvc/rmvpe.py")},
              rate=40000, hz_hop=400, encoder_hop=320, context_frames=100,
              threshold=.03, highpass=48, dtype="float32", torch_version=str(torch.__version__))


def check(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2, ensure_ascii=False)+"\n", "utf8")


def source(row):
    uid = row["id"]
    check(isinstance(uid, str) and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,63}", uid), "片段 ID 无效")
    check(row["kind"] in KINDS and (row["kind"] == "real") == uid.upper().startswith("T"),
          f"片段来源和编号不匹配 {uid}")
    check(row.get("split", "train") == "train", "留出片段不可入训 "+uid)
    check(type(row["frames"]) is int and row["frames"] >= 100, "单段需至少 100 帧 "+uid)
    check(isinstance(row["title"], str) and row["title"].strip(), "曲名缺失 "+uid)
    file = Path(row["file"])
    path = (ROOT/file).resolve()
    check(not file.is_absolute() and path.is_relative_to(ROOT.resolve()) and path.suffix.lower()==".wav",
          "净化 WAV 需位于项目内 "+uid)
    check(digest(path) == row["sha256"], "音频摘要不匹配 "+uid)
    return path


def waveform(row):
    path = source(row)
    y, sr = sf.read(path, dtype="float32")
    check(sr == 40000 and y.shape == (400*row["frames"],) and np.isfinite(y).all()
          and 1.e-5 < np.max(abs(y)) <= 1., "净化音频时标、声道或数据异常 "+row["id"])
    return y


def selected():
    rows = read(HOME/"入选.json")
    check(isinstance(rows, list) and rows, "入选清单为空")
    ids, hashes = set(), set()
    for row in rows:
        source(row)
        uid = row["id"]
        check(uid.casefold() not in ids and row["sha256"] not in hashes, "入选编号或音频重复 "+uid)
        ids.add(uid.casefold())
        hashes.add(row["sha256"])
        raw = read(HOME/"净化"/(uid+".json"))
        check(all(row[k] == raw[k] for k in FIELDS), "入选清单与净化记录不匹配 "+uid)
    check(any(r["kind"] == "real" for r in rows), "缺少真人训练片段")
    return sorted(rows, key=lambda r: r["id"])


def incoming(kind):
    for path in sorted((HOME/"净化").glob("*.json")):
        if path.stem.startswith(".") or path.stem.endswith(".part"):
            continue
        row = read(path)
        if not isinstance(row, dict) or "id" not in row:
            continue
        check(path.stem == row["id"], f"净化记录命名异常 {path.name}")
        if kind is None or row["kind"] == kind:
            yield row


class Extractor:
    def __init__(self):
        from vendor.rvc.rmvpe import RMVPE
        self.hubert = voice.load_hubert("cpu")
        self.pitch = RMVPE(str(verified("rmvpe.pt")), False, device="cpu")

    @torch.inference_mode()
    def __call__(self, wave):
        n = len(wave)//400
        x = audio.resample(wave, 40000, 16000)
        check(len(x) == n*160, "重采样时标偏移")
        sos = signal.butter(5, RECIPE["highpass"], "highpass", fs=16000, output="sos")
        x = signal.sosfiltfilt(sos, x).astype("f")
        peak = np.max(abs(x))
        check(peak > 1.e-6, "有效频带接近静音")
        x *= .88/peak
        # A 100-frame left margin preserves the paired HuBERT frame alignment.
        # Use only this clip's own reflection. Never read neighbouring material.
        pad = RECIPE["context_frames"]
        padded = np.pad(x, 160*pad, mode="reflect")
        track = self.pitch.infer_from_audio(padded, thred=RECIPE["threshold"])
        hz = np.ascontiguousarray(track[pad:pad+n], dtype="f")
        check(hz.shape == (n,), "音高帧数不足")
        phone = prepare.features(self.hubert, padded, pad, pad+n, "cpu")
        cues = phrase_plan.plan(hz, vibrato=0.)[1]
        return dict(audio=wave, f0=hz, phone=phone, cues=cues)


def verify_clip(path, row, wave=None):
    y, hz, phone = engine._read_clip(path)
    n = row["frames"]
    check(len(hz) == n and np.array_equal(y, waveform(row) if wave is None else wave),
          "目标音频与净化输入不一致 "+row["id"])
    check(np.array_equal(phone[::2][:n//2], phone[1::2]), "HuBERT 时间网格异常")
    with np.load(path, allow_pickle=False) as z:
        cues = z["cues"]
    check(cues.shape == (n, 4) and cues.dtype == np.float32 and np.isfinite(cues).all()
          and np.array_equal(cues, phrase_plan.plan(hz, vibrato=0.)[1]), "乐句特征异常")
    return hz, np.ascontiguousarray(phone[::2])


def stats(hz):
    voiced = hz[hz>0]
    return dict(voiced_s=len(voiced)/100, g4_s=int((hz>=392).sum())/100,
                c5_s=int((hz>=523.25).sum())/100, d5_s=int((hz>=587.33).sum())/100,
                above_1000_s=int((hz>1000).sum())/100, peak_hz=round(float(hz.max()),2),
                median_hz=round(float(np.median(voiced)),2) if voiced.size else 0.)


def locations(row):
    folder = HOME/"特征"
    return (folder/"缓存"/(row["id"]+".npz"), folder/"收据"/(row["id"]+".json"))


def provenance(row):
    return dict(source={k: row[k] for k in FIELDS}, recipe=RECIPE)


def ensure(row, get_extractor):
    dest, receipt = locations(row)
    wave = waveform(row)
    meta = provenance(row)
    if dest.exists() and receipt.exists():
        record = read(receipt)
        if record["input"] == meta and record["sha256"] == digest(dest):
            return False
    for folder in (dest.parent, receipt.parent):
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        f = Path(tmp)/dest.name
        r = Path(tmp)/receipt.name
        np.savez(f, **get_extractor()(wave))
        hz, _ = verify_clip(f, row, wave)
        write(r, dict(input=meta, sha256=digest(f), statistics=stats(hz)))
        f.replace(dest)
        r.replace(receipt)
    return True


def review(rows, path, index, create=False):
    import faiss
    faiss.omp_set_num_threads(min(4, torch.get_num_threads()))
    bank = faiss.IndexFlatL2(768) if create else voice.Retrieval(index).idx
    audit, plan, trace, offset = [], [], [], 0
    by_kind = {}
    for row in rows:
        src, r = locations(row)
        note = read(r)
        name = src.name
        file = path/"train"/name
        if create:
            shutil.copyfile(src, file)
        check(note["input"] == provenance(row) and note["sha256"] == digest(file),
              "缓存过期或发布文件损坏 "+name)
        hz, vectors = verify_clip(file, row)
        quality = stats(hz)
        check(note["statistics"] == quality, "特征测量不一致 "+name)
        kind, n = row["kind"], row["frames"]
        start = end = None
        if kind == "real":
            start, end = offset, offset+len(vectors)
            if create:
                bank.add(vectors)
            else:
                check(end <= bank.ntotal and np.array_equal(bank.reconstruct_n(start, len(vectors)), vectors),
                      "真人检索向量未逐条对齐 "+name)
            offset = end
        summary = by_kind.setdefault(kind, dict(clips=0, frames=0, voiced_frames=0, c5_frames=0))
        summary["clips"] += 1
        summary["frames"] += n
        summary["voiced_frames"] += int((hz>0).sum())
        summary["c5_frames"] += int((hz>=523.25).sum())
        trace.append(dict(id=row["id"], kind=kind, frames=n, sha256=note["sha256"],
                          receipt_sha256=digest(r), index_range=[start,end] if start is not None else None))
        plan.append(dict(row, split="train", regions=[[0., n/100]], clip=name,
                         retrieval=(kind=="real"), feature_sha256=note["sha256"]))
        fragment = dict(quality, start=0., end=n/100, clip=name, flags=[] if np.any(hz) else ["无有声帧"])
        audit.append(dict(quality, name=Path(row["file"]).name, id=row["id"], kind=kind,
                          sha256=row["sha256"], split="train", clips=1, candidates=1,
                          seconds=n/100, fragments=[fragment]))
    check(offset == bank.ntotal and offset >= 8, "检索库包含额外向量或过短")
    if create:
        faiss.serialize_index(bank).tofile(index)
        write(path/"plan.json", plan)
        write(path/"audit.json", audit)
    else:
        check(read(path/"plan.json") == plan and read(path/"audit.json") == audit, "训练计划或统计已变更")
    return dict(recipe=RECIPE, selection_sha256=digest(HOME/"入选.json"), clips=len(rows),
                frames=sum(r["frames"] for r in rows), by_kind=by_kind,
                index_sha256=digest(index), vectors=offset, retrieval="real_only",
                plan_sha256=digest(path/"plan.json"), audit_sha256=digest(path/"audit.json"),
                entries=trace)


def verify():
    from train import require_features
    path = HOME/"特征"
    require_features(path)
    record = review(selected(), path, HOME/"voice.index")
    check(record == read(path/"核验.json"), "核验报告与当前内容不匹配")
    return record


def publish(rows):
    from train import require_features
    path = HOME/"特征"
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as tmp:
        stage = Path(tmp)
        (stage/"train").mkdir()
        index = stage/"voice.index"
        record = review(rows, stage, index, True)
        check(record == review(selected(), stage, index), "发布前复核失败")
        write(stage/"核验.json", record)
        (stage/"READY").write_text(record["audit_sha256"], "ascii")
        require_features(stage)
        # Refuse untracked files. Preserve an earlier signed publication on a
        # changed selection instead of mixing stale examples into the next run.
        targets = [path/"READY", path/"train", path/"plan.json", path/"audit.json",
                   path/"核验.json", HOME/"voice.index"]
        if any(p.exists() for p in targets):
            if all(p.exists() for p in targets) and read(path/"核验.json") == record:
                try:
                    return verify()
                except (ValueError, OSError):
                    pass
            check((path/"核验.json").is_file(), "旧发布目录无核验记录，已停止覆盖")
            archive = path/("历史-"+uuid4().hex)
            archive.mkdir()
            for p in targets:
                if p.exists():
                    check(p.resolve().parent in (path.resolve(), HOME.resolve()), "旧路径越界")
                    p.rename(archive/p.name)
        for p in targets[1:]+targets[:1]:
            (stage/p.name).rename(p)
    return verify()


def run(args):
    model = None
    def extractor():
        nonlocal model
        if model is None:
            model = Extractor()
        return model

    until = time.monotonic()+args.timeout
    seen = {}
    while True:
        final = args.finalize or (args.watch and (HOME/"入选.json").is_file())
        rows = selected() if final else list(incoming(args.kind))
        for row in rows:
            key = tuple(row[k] for k in FIELDS)
            if not final and seen.get(row["id"]) == key:
                continue
            fresh = ensure(row, extractor)
            seen[row["id"]] = key
            if fresh:
                print(f"{row['id']}  {row['frames']} 帧  已重新提取", flush=True)
        if final:
            model = None
            return publish(rows)
        if not args.watch:
            check(rows, "没有可用净化记录")
            return dict(cached=len(rows))
        if time.monotonic()>until:
            raise TimeoutError("等待入选清单超时，已提取的缓存可继续使用")
        time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kind", choices=KINDS)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--finalize", action="store_true")
    mode.add_argument("--verify", action="store_true")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--timeout", type=int, default=3600, help="监听总时长上限，秒")
    args = p.parse_args()
    if args.watch and not args.all:
        p.error("监听模式使用 --all --watch")
    torch.set_num_threads(args.threads)
    result = verify() if args.verify else run(args)
    print(json.dumps({k:v for k,v in result.items() if k not in ("entries", "recipe")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
