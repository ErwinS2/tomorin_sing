"""Single-clip dry stem estimates. One forward per excerpt, never splice other songs into context."""
import argparse
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import soundfile as sf
import soxr

from assets import ROOT, digest
from training import sep_post, thermal

HOME = ROOT / "训练记录/数据集10"
CACHE = HOME / "去混响估计"
MANIFESTS = {"ai": "AI候选/清单.json", "real": "真人候选/manifest.json", "synthetic": "假声合成/清单.json"}
SR = 44100
VERSION = 1


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n", "utf8")
    temp.replace(path)


def rows(kind, manifest=None):
    path = Path(manifest) if manifest else HOME / MANIFESTS[kind]
    data = json.loads(path.read_text("utf8"))
    items = data if isinstance(data, list) else data["clips"]
    keys = set()
    for r in items:
        name = r["id"]
        if name in keys or not re.fullmatch(r"[A-Z]+[0-9]+", name):
            raise ValueError(f"Bad clip id {name}")
        keys.add(name)
        if not (ROOT/r["file"]).resolve().is_relative_to(HOME.resolve()):
            raise ValueError("path outside local pool")
    return items


def read(row):
    path = ROOT / row["file"]
    if digest(path) != row["sha256"]:
        raise ValueError("source checksum mismatch "+row["id"])
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    n = round(len(x)*100/rate)
    if not 100 <= n <= 1500 or not np.isfinite(x).all() or x.shape[1] not in (1,2) or abs(x).max() < 1e-5:
        raise ValueError("invalid signal "+row["id"])
    if rate != SR:
        x = soxr.resample(x, rate, SR, quality="VHQ")
    if len(x) != n*441:
        x = np.pad(x[:n*441],((0,max(0,n*441-len(x))),(0,0)),mode="reflect")
    if x.shape[1] == 1:
        x = x.repeat(2,axis=1)
    return np.ascontiguousarray(x, dtype="f")


def cached(r):
    file = CACHE / (r["id"]+".wav")
    info = file.with_suffix(".json")
    if not info.is_file():
        return False
    data = json.loads(info.read_text("utf8"))
    if data["source"] != r["sha256"]:
        raise ValueError("conflicting clip identity "+r["id"])
    return data["version"] == VERSION and file.is_file() and data["sha256"] == digest(file)


def padded(x):
    # Keep a small amount of within-take context at the margins. The centre of
    # every frame remains aligned. Do not concatenate independent excerpts.
    pad = 24*441
    z = np.pad(x, ((pad,pad),(0,0)), mode="reflect")
    fade = np.sin(np.linspace(0,np.pi/2,pad,dtype="f"))[:,None]**2
    z[:pad] *= fade
    z[-pad:] *= fade[::-1]
    return z, pad


def run(kind, manifest, device, batch=1, first=0, limit=0):
    import torch
    from cover.separate import predict_fp32, overlap_add
    records = rows(kind, manifest)[first:first+limit if limit else None]
    todo = [r for r in records if not cached(r) and not r.get("prior_dereverb", False)]
    if not todo or kind == "synthetic":
        print("No new wet excerpts", kind)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    cuda = device == "cuda"
    if cuda:
        os.environ["RVC_THERMAL_GUARD"] = "1"
        thermal.pause_if_hot(block=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    net, size, overlap = sep_post._load(sep_post.DRY, device)
    net.match_input_audio_length = True
    print(kind, len(todo), "clips", device, flush=True)
    if batch > 1:
        if not 2 <= batch <= 6 or not cuda:
            raise ValueError("CUDA batch must be 2–6")
        run_batch(net, todo, batch)
        return
    for i,row in enumerate(todo,1):
        x = read(row)
        if cuda:
            thermal.pause_if_hot(block=True)
        z,pad = padded(x)
        t = time.monotonic()
        def predict(a):
            return predict_fp32(net, a, device)
        if len(z) > size:
            y = overlap_add(z, size, overlap, predict, lambda *_: None)
        else:
            y = predict(z)
        y = y[pad:pad+len(x)]
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("bad dry estimate "+row["id"])
        file = CACHE/(row["id"]+".wav")
        sf.write(file,y,SR,subtype="FLOAT")
        save_json(file.with_suffix(".json"),dict(id=row["id"],version=VERSION,source=row["sha256"],
                  sha256=digest(file), model=sep_post.DRY,weights=sep_post.FILES[sep_post.DRY][1],
                  samples=len(x), pad=pad, device=device, rate=SR))
        if i%5==0 or i in (1,len(todo)):
            print(f"{i}/{len(todo)} {row['id']} {time.monotonic()-t:.2f}s",flush=True)


def run_batch(net, todo, batch):
    import torch
    # Length-sort and pad only at the outer edges. Each example uses its own
    # context, running independently in the network's batch dimension.
    todo.sort(key=lambda r: sf.info(ROOT / r["file"]).duration)
    net.half()
    done = 0
    for start in range(0,len(todo),batch):
        items = todo[start:start+batch]
        inputs = [read(r) for r in items]
        arrays = [padded(x)[0] for x in inputs]
        span = max(map(len,arrays))
        if span > 8*SR:
            raise ValueError("long track requires single-example mode")
        pads = [(span-len(a))//882*441 for a in arrays]
        group = np.stack([np.pad(a, ((p,span-len(a)-p),(0,0))) for a,p in zip(arrays,pads)])
        thermal.pause_if_hot(block=True)
        t = time.monotonic()
        with torch.inference_mode():
            # Complex STFT stays fp32; the vendor explicitly converts at band
            # split and again before complex masking and overlap synthesis.
            data = torch.from_numpy(group.transpose(0,2,1).copy()).to("cuda")
            result = net(data).transpose(1,2).float().cpu().numpy()
            del data
        torch.cuda.empty_cache()
        if result.shape != group.shape or not np.isfinite(result).all():
            raise ValueError("invalid batch prediction")
        for row,x,off,y in zip(items,inputs,pads,result,strict=True):
            pad=off+24*441
            dry = y[pad:pad+len(x)]
            file = CACHE/(row["id"]+".wav")
            sf.write(file,dry,SR,subtype="FLOAT")
            save_json(file.with_suffix(".json"),dict(id=row["id"],version=VERSION,source=row["sha256"],
                      sha256=digest(file), model=sep_post.DRY,weights=sep_post.FILES[sep_post.DRY][1],
                      samples=len(x), pad=pad, span=span, batch=len(items), device="cuda",
                      precision="fp32_stft_fp16_transformer", rate=SR))
            done += 1
        print(f"{done}/{len(todo)} {items[-1]['id']} {time.monotonic()-t:.2f}s",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=list(MANIFESTS))
    parser.add_argument("--manifest")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    args=parser.parse_args()
    run(args.kind, args.manifest, args.device, args.batch, args.first, args.limit)
