"""Audited 16 s listening excerpts for all eight songs, with 4 s margins.

Keep the historical first four inputs read-only. The new excerpts never enter
the training corpus. Preparation only decodes original recordings. Rendering
uses the production separation chain, resuming from each verified input.json.
"""
import argparse
import os

import numpy as np
import soundfile as sf

from assets import ROOT, digest
from cover import audio, full_separation
from training import body_inputs as original
from training.body_inputs import LENGTH, MARGIN, SR, WINDOW, check, pcm, read, record, save
from training.sep_post import DRY, LEAD


WORK = ROOT / "训练记录" / "架构05-声源与乐句" / "八首对照" / "inputs"
TITLES = original.TITLES + ("晴天", "十年", "King of Carrot Flowers Pt. 1",
                            "In the Aeroplane Over the Sea")
NEW = (4, 5, 6, 7)
KEYS = ("title", "artist", "start", "duration", "source")
PREVIEWS = {6: ("King of Carrot Flowers, Pt. 1", 1839077561, 9.6),
            7: ("In the Aeroplane Over the Sea", 1839077573, 8.0)}


def folder(i):
    if i not in range(len(TITLES)):
        raise ValueError("曲目编号越界")
    return (original.WORK if i < 4 else WORK) / str(i)


def source(i):
    """Return (row, original path), validating the current source digest."""
    if i in range(4):
        return original.source(i)
    if i in (4, 5):
        rows = read(original.BASE.parent / "模型对照升5" / "实测.json")
        row, = (r for r in rows if r["title"] == TITLES[i])
        path = ROOT / "输入" / row["collection"] / row["file"]
    elif i in PREVIEWS:
        name, track, start = PREVIEWS[i]
        path = ROOT / "输入" / "英语对照" / (name + ".m4a")
        info = read(path.with_suffix(".json"))
        if (info["artistName"] != "Neutral Milk Hotel" or info["trackName"] != name or
                info["trackId"] != track):
            raise ValueError("英文试听音源与曲目不符")
        row = dict(title=TITLES[i], artist=info["artistName"], duration=LENGTH,
                   source=info["sha256"], start=start)
    else:
        raise ValueError("曲目编号越界")
    if (row["title"] != TITLES[i] or row["duration"] != LENGTH or
            row["start"] < MARGIN or digest(path) != row["source"]):
        raise ValueError("选段或音源变化")
    return row, path


def _song(path, row):
    # Full-file decoding keeps AAC/MP3 priming identical to full_separation.
    x = audio.decode(path, 0, None)
    start = round((row["start"] - MARGIN) * SR)
    song = x[start:start + WINDOW * SR].copy()
    check(song, WINDOW)
    if digest(path) != row["source"]:
        raise ValueError("解码期间音源发生变化")
    return song


def _read_wav(path):
    info = sf.info(path)
    if info.samplerate != SR or info.subtype != "FLOAT":
        raise ValueError("需要 44.1 kHz 浮点分轨")
    x = sf.read(path, dtype="float32", always_2d=True)[0]
    check(x, WINDOW)
    return x


def prepare(i):
    if i not in NEW:
        raise ValueError("原四首只允许读取")
    w = folder(i)
    row, path = source(i)
    song = _song(path, row)
    receipt = dict({k: row[k] for k in KEYS}, margin=MARGIN, song=pcm(song),
                   file=str(path.relative_to(ROOT)))
    w.mkdir(exist_ok=True, parents=True)
    if (w / "source.json").exists() and read(w / "source.json") != receipt:
        raise ValueError("输入清单已经冻结，拒绝更换音源或时间轴")
    if (w / "song.wav").exists():
        if not np.array_equal(song, _read_wav(w / "song.wav")):
            raise ValueError("原曲截取窗口已改变")
    else:
        save(w / "song.wav", song)
    if not (w / "source.json").exists():
        record(w / "source.json", **receipt)
    print(i, row["title"], row["start"], "source verified", flush=True)


def _check_recipe(meta):
    chain = meta["chain"]
    device = chain["device"]
    ids = {name: full_separation.recipe(lead, dry, device)
           for name, lead, dry in (("seven", False, False), (LEAD, True, False), (DRY, True, True))}
    if (device not in ("cpu", "cuda") or chain["source"] != meta["source"] or
            chain["recipe"] != ids[DRY] or
            chain["start_frame"] != round((meta["start"] - MARGIN) * SR) or
            {k: v["recipe"] for k, v in chain["stages"].items()} != ids):
        raise ValueError("分离参数与完整链路不符")


def load(i):
    """Return (metadata, {'song': stereo, 'lead': stereo, 'dry': stereo})."""
    w = folder(i)
    row, path = source(i)
    meta = read(w / "input.json")
    if meta["margin"] != MARGIN or any(meta[k] != row[k] for k in KEYS):
        raise ValueError("原曲或窗口不一致")
    signals = {k: _read_wav(w / (k + ".wav")) for k in ("song", "lead", "dry")}
    if meta["stems"] != {k: pcm(v) for k, v in signals.items()}:
        raise ValueError("分轨内容已变化")
    if i in NEW:
        receipt = read(w / "source.json")
        if (any(receipt[k] != meta[k] for k in (*KEYS, "margin")) or
                receipt["song"] != meta["stems"]["song"] or
                ROOT / receipt["file"] != path or not np.array_equal(signals["song"], _song(path, row))):
            raise ValueError("分离输入与原曲未对齐")
        _check_recipe(meta)
    return meta, signals


def render(i, device):
    if i not in NEW:
        raise ValueError("原四首只允许读取")
    w = folder(i)
    if (w / "input.json").is_file():
        meta, _ = load(i)
        if meta["chain"]["device"] != device:
            raise ValueError("已有分离结果设备不同")
        print(i, TITLES[i], "reused", flush=True)
        return
    prepare(i)
    row, path = source(i)
    song, _, lead, dry, stats = full_separation.extract(
        path, row["start"] - MARGIN, WINDOW, True, device,
        lambda pct, msg: print(i, round(pct, 1), msg, flush=True), dereverb=True, cache=False)
    if stats["source"] != row["source"] or not np.array_equal(song, _read_wav(w / "song.wav")):
        raise ValueError("生产分离输入与冻结原曲不一致")
    for name, x in (("lead", lead), ("dry", dry)):
        check(x, WINDOW)
        save(w / (name + ".wav"), x)
    meta = dict({k: row[k] for k in KEYS}, margin=MARGIN, chain=dict(stats, device=device),
                stems=dict(song=pcm(song), lead=pcm(lead), dry=pcm(dry)))
    _check_recipe(meta)
    record(w / "input.json", **meta)
    load(i)
    print(i, TITLES[i], "stems verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "render", "audit"))
    parser.add_argument("songs", nargs="*", type=int, choices=range(len(TITLES)))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if args.action == "render":
        os.environ["RVC_THERMAL_GUARD"] = "1"
        import torch
        torch.set_num_threads(2)
    for index in args.songs or (range(len(TITLES)) if args.action == "audit" else NEW):
        if args.action == "prepare":
            prepare(index)
        elif args.action == "render":
            render(index, args.device)
        else:
            load(index)
            print(index, TITLES[index], "verified", flush=True)
