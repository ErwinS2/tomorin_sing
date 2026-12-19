"""Prepare reference-checked excerpts, run the two extractions and audit the cascade."""
import argparse
import hashlib
import gc
import json
import logging
import os
import shutil
import sys
import time

import numpy as np
import soundfile as sf

from training.sep_fetch import ROOT, COMMIT, UPSTREAM, CHECKPOINTS, valid

BASE = ROOT / "训练记录" / "分离三方案"
WORK = BASE / "work"
SR, LENGTH, MARGIN, CONTEXT = 44100, 16, 4, 20
WINDOW = LENGTH + 2 * MARGIN
TITLES = ("可惜没如果", "说好的幸福呢")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def record(p, **data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(p)


def pcm(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def check(x, seconds):
    if x.shape != (seconds * SR, 2) or x.dtype != np.float32 or not np.isfinite(x).all() or np.max(abs(x)) < 1e-4:
        raise ValueError(f"invalid stereo signal {x.shape}, {x.dtype}, expected {seconds}s")


def save(p, x):
    tmp = p.with_suffix(".part.wav")
    sf.write(tmp, x, SR, subtype="FLOAT")
    if not np.array_equal(sf.read(tmp, dtype="float32")[0], x):
        raise ValueError(f"{p} PCM changed")
    tmp.replace(p)


def prepare(i):
    from cover import audio, stem_library
    from assets import digest
    folder = WORK / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    row, = (r for r in read(BASE.parent / "模型对照升5" / "实测.json") if r["title"] == TITLES[i])
    path = ROOT / "输入" / row["collection"] / row["file"]
    if digest(path) != row["source"] or row["duration"] != LENGTH:
        raise ValueError("原始录音或选段发生变化")
    start = row["start"] - MARGIN
    song, a, _, meta = stem_library.extract(path, start, WINDOW, False, "cpu", lambda *_: None,
                                            cache_only=True)
    if {"guide": pcm(a), "backing": pcm(song - a)} != row["pcm_sha256"]:
        raise ValueError("与原架构试听分轨不匹配")
    extended = audio.decode(path, 0, None)[(start-CONTEXT)*SR:(start+WINDOW+CONTEXT)*SR]
    check(extended, WINDOW+2*CONTEXT)
    if not np.array_equal(extended[CONTEXT*SR:-CONTEXT*SR], song):
        raise ValueError("七模型的输入与原方案不匹配")
    for name, x in (("input", extended), ("song", song), ("A", a)):
        p = folder / (name + ".wav")
        if p.exists() and not np.array_equal(sf.read(p, dtype="float32")[0], x):
            raise ValueError(f"旧实验输入已变动，请使用独立目录 {p}")
        if not p.exists():
            save(p, x)
    record(folder / "meta.json", title=row["title"], artist=row["artist"], start=row["start"],
           duration=LENGTH, margin=MARGIN, context=CONTEXT, source=row["source"], reference=row["pcm_sha256"],
           recipe=meta["recipe"], input=pcm(extended))
    print(row["title"], row["start"], "A: identical to original, verified", meta)


def read_extended(p):
    signal, sr = sf.read(p, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(p)
    check(signal, WINDOW + 2*CONTEXT)
    return signal


def core(x):
    return x[CONTEXT*SR:-CONTEXT*SR]


def seven(i, available=False, *, work=WORK, titles=TITLES):
    """Use Ugamii's MSST inference and original complex 7 x 1025 weights.

    Read demix() directly so every intermediate stays float32 (no PCM16
    export/normalization). Cache only complete validated model predictions.
    """
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path[:0] = [str(UPSTREAM), str(ROOT / ".cache" / "sep3pkgs")]
    import torch
    import cli as ug
    from audio_separator.separator import Separator
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
    from training import thermal
    ug.patch_audio_separator()
    ug.install_offline_patch()
    if not MDXCSeparator._ugamii_msst_demix or len(ug.MODELS) != 7:
        raise RuntimeError("Ugamii 推理配置未生效")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    folder = work / str(i)
    tmp = folder / "seven"
    tmp.mkdir(exist_ok=True)
    cache = CHECKPOINTS.parent / "runtime"
    cache.mkdir(exist_ok=True)
    ug.register_models_in_audio_separator(cache, tmp, offline=True)
    sep = Separator(output_dir=str(tmp), model_file_dir=str(cache), output_format="WAV",
                    normalization_threshold=1., amplification_threshold=0., use_soundfile=True,
                    use_native_fp16=True, log_level=logging.WARNING)
    original = read_extended(folder / "input.wav")
    fingerprint = pcm(original)
    if fingerprint != read(folder / "meta.json")["input"]:
        raise ValueError("七模型输入变动")
    paths, timings = [], []
    for n, spec in enumerate(ug.MODELS):
        model, cfg = (CHECKPOINTS / spec[k] for k in ("filename", "yaml"))
        if not model.exists() and available:
            continue
        if not valid(model, spec["ckpt_sha256"]) or not valid(cfg, spec["yaml_sha256"]):
            raise ValueError(f"需下载校验 {model.name} 和配置")
        shutil.copyfile(cfg, cache / cfg.name)
        ug.sanitize_roformer_yaml(cache / cfg.name)
        out = tmp / f"{n}.wav"
        info = tmp / f"{n}.json"
        key = dict(input=fingerprint, checkpoint=spec["ckpt_sha256"], config=spec["yaml_sha256"],
                   commit=COMMIT, overlap=2, precision="native_fp16")
        if not (out.exists() and info.exists() and read(info)["key"] == key
                and read(info)["pcm"] == pcm(read_extended(out))):
            thermal.pause_if_hot(block=True)
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            print(titles[i], n+1, spec["label"], flush=True)
            # The upstream loader requires configs and weights together. Keep
            # its sanitized config separate from the signed source YAML.
            dest = cache / model.name
            if not dest.exists():
                shutil.copyfile(model, dest)
            if not valid(dest, spec["ckpt_sha256"]):
                raise ValueError(f"缓存模型路径不符 {dest}")
            sep.load_model(model.name)
            dest.unlink()
            inst = sep.model_instance
            inst.roformer_overlap_override = 2
            inst.roformer_tta_mode, inst.enable_roformer_tta, inst.roformer_bigshifts = 0, False, 1
            if hasattr(inst.model_run, "match_input_audio_length"):
                inst.model_run.match_input_audio_length = True
            if inst.torch_device.type != "cuda":
                raise ValueError("未启用 GPU")
            split = inst.demix(original.T.copy())
            if isinstance(split, dict):
                vocals, = (v for k, v in split.items() if k.lower() in ("vocal", "vocals"))
            else:
                if inst.model_data_cfgdict.training.target_instrument.lower() not in ("vocal", "vocals"):
                    raise ValueError("推理输出不是人声")
                vocals = split
            x = np.ascontiguousarray(vocals.T, dtype="float32")
            check(x, WINDOW+2*CONTEXT)
            save(out, x)
            record(info, key=key, label=spec["label"], pcm=pcm(x), seconds=time.monotonic()-t,
                   peak_MiB=torch.cuda.max_memory_allocated()/2**20, fp16=bool(inst.is_native_fp16))
            sep.model_instance = None
            del inst, split, vocals, x
            gc.collect()
            torch.cuda.empty_cache()
        paths.append(out)
        timings.append(read(info))
        print(spec["label"], round(timings[-1]["seconds"], 2), "s", flush=True)
    if len(paths) < 7:
        print(f"已完成 {len(paths)}/7，尚未融合")
        return
    x, rate = ug.blend_vocals(paths, folder / "C_full.wav")
    check(x, WINDOW+2*CONTEXT)
    if rate != SR or not np.array_equal(read_extended(folder / "C_full.wav"), x):
        raise ValueError("七模型融合输出异常")
    save(folder / "C.wav", core(x))
    record(folder / "seven.json", models=timings, output=pcm(x), core=pcm(core(x)))
    print(titles[i], "C: seven OK")


def post(i, *, work=WORK, titles=TITLES):
    import torch
    from training import sep_post, thermal
    folder = work / str(i)
    c = read_extended(folder / "C_full.wav")
    if pcm(c) != read(folder / "seven.json")["output"]:
        raise ValueError("七模型输出校验失败")
    thermal.pause_if_hot(block=True)
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    lead, b = sep_post.run_post(c, device="cuda")
    for name, data in (("lead", lead), ("B", b)):
        check(data, WINDOW+2*CONTEXT)
        save(folder / (name + ".wav"), core(data))
    if not np.array_equal(sf.read(folder / "C.wav", dtype="float32")[0], core(c)):
        raise ValueError("B 和 C 必须共享七模型输出")
    record(folder / "post.json", seconds=time.monotonic()-t, peak_MiB=torch.cuda.max_memory_allocated()/2**20,
           input=pcm(c), lead=pcm(core(lead)), dry=pcm(core(b)))
    print(titles[i], read(folder / "post.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "seven", "post"])
    ap.add_argument("--song", type=int, choices=[0,1])
    ap.add_argument("--available", action="store_true", help="预计算已下载的模型，七份齐全才能融合")
    args = ap.parse_args()
    os.environ.setdefault("RVC_THERMAL_GUARD", "1")
    for number in ((args.song,) if args.song is not None else (0,1)):
        if args.stage == "seven":
            seven(number, args.available)
        else:
            {"prepare": prepare, "post": post}[args.stage](number)
