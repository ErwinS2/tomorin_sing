"""Cache HuBERT 6/9 on the original 163 training cuts; check layer 12 against phone.

python -m training.arch_layers --root <experiment> --device cuda
python -m training.arch_layers --root <experiment> --verify

Original features span CPU and CUDA runs. A CUDA extraction outside the
1% relative L2 tolerance gets one retry on CPU. A CPU-only run never starts
CUDA, and can be resumed with --device cuda if the CPU result is rejected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy import signal

from assets import ASSETS, ROOT, digest
from cover import audio, voice

FEATURES = ROOT / "训练记录" / "新训163" / "特征"
MATERIALS = ROOT / "训练素材"
RECIPE = dict(version=1, layers=[6, 9], context_frames=50,
              hubert={k: ASSETS["hubert_base/" + k][1] for k in ("config.json", "pytorch_model.bin")})


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _source_audio(path):
    # Repeat voice.analyze up to RMVPE; the original F0 is already in the NPZ.
    stereo = audio.decode(path, 0, None)
    x = audio.resample(stereo.mean(axis=1), audio.SR, 16000)
    filt = signal.butter(5, 48, "high", fs=16000, output="sos")
    return _normalize(signal.sosfiltfilt(filt, x).astype("f"))


def _normalize(x):
    peak = float(np.max(np.abs(x)))
    if not np.isfinite(peak) or peak < 1e-5:
        raise ValueError("HuBERT 输入无效或静音")
    x *= .88 / peak
    return audio.fit(x, (len(x) + 319) // 320 * 320)


@torch.inference_mode()
def extract(hubert, x, start, end, device):
    """Exactly the context, offset, frame repetition and tail fill of prepare.features."""
    if not 0 <= start < end <= len(x) // 160:
        raise ValueError("HuBERT 特征切点越界")
    left, right = max(0, start - 50), min(len(x) // 160, end + 50)
    chunk = torch.from_numpy(x[left*160:right*160].copy()).to(device)
    states = hubert(chunk[None], output_hidden_states=True).hidden_states
    if len(states) != 13:
        raise ValueError("需要 12 层 HuBERT 编码器")
    result = []
    for layer in (6, 9, 12):
        h = states[layer][0].repeat_interleave(2, dim=0)
        y = h[start-left:end-left].float().cpu().numpy()
        if len(y) < end-start:
            y = np.pad(y, ((0, end-start-len(y)), (0, 0)), mode="edge")
        if y.shape != (end-start, 768) or not np.isfinite(y).all():
            raise ValueError(f"HuBERT 第 {layer} 层提取异常")
        result.append(y)
    return tuple(result)


def load_layers(path, frames):
    with np.load(path, allow_pickle=False) as archive:
        layers = archive["mid6"], archive["mid9"]
    if any(x.shape != (frames, 768) or x.dtype != np.float16 or
           not np.isfinite(x).all() for x in layers):
        raise ValueError(f"HuBERT 中间层数据无效 {path.name}")
    return layers


def _save(dest, write):
    # Publish only closed files; a crash leaves the previous manifest usable.
    with NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(dest)


def _publish(folder, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode("utf8")
    _save(folder / "manifest.json", lambda stream: stream.write(payload))


def _compare(last, original):
    # Float64 reductions make very small CPU/GPU differences visible.
    a, b = last.astype("d"), original.astype("d")
    norm = np.linalg.norm(b)
    if not np.isfinite(norm) or not norm or not np.linalg.norm(a):
        raise ValueError("HuBERT 末层特征无效")
    delta = a - b
    return dict(cosine=float(np.sum(a*b) / (np.linalg.norm(a)*norm)),
                relative_l2=float(np.linalg.norm(delta)/norm),
                max_abs=float(np.max(np.abs(delta))))


def _inventory():
    plan = _read(FEATURES / "plan.json")
    audit = _read(FEATURES / "audit.json")
    receipt = _read(FEATURES.parent / "数据核验.json")
    hashes = receipt["feature_sha256"]
    if (digest(FEATURES / "plan.json") != receipt["plan_sha256"] or
            digest(FEATURES / "audit.json") != receipt["audit_sha256"]):
        raise ValueError("训练集清单或切点摘要不符")
    clips = {}
    for src, row in zip(plan, audit, strict=True):
        source = (MATERIALS / src["file"]).resolve()
        if (not source.is_relative_to(MATERIALS) or src["sha256"] != row["sha256"] or
                src["split"] != "train" or row["split"] != "train"):
            raise ValueError("训练来源不符")
        exists = source.is_file()
        if exists and digest(source) != src["sha256"]:
            raise ValueError("训练原片摘要不符 " + source.name)
        for frag in row["fragments"]:
            name = frag["clip"]
            if (name in clips or name != Path(name).name or not name.endswith(".npz") or
                    digest(FEATURES / "train" / name) != hashes[name]):
                raise ValueError("训练特征名或摘要不符 " + name)
            start, end = round(frag["start"]*100), round(frag["end"]*100)
            clips[name] = dict(file=src["file"], source_sha256=src["sha256"],
                               feature_sha256=hashes[name], input="source" if exists else "npz",
                               start=start, frames=end-start)
    if not clips or clips.keys() != hashes.keys():
        raise ValueError("训练特征清单不完整")
    return clips


def _summary(records):
    rows = list(records.values())
    fallback = [key for key, row in records.items() if row["info"]["input"] == "npz"]
    return dict(clips=len(rows), frames=sum(r["info"]["frames"] for r in rows),
                from_source=len(rows)-len(fallback), fallback=fallback,
                fallback_note="原片缺失时从 40 kHz 训练片段重采样，无法恢复片外上下文或原始归一化。",
                last_cosine_min=min(r["last"]["cosine"] for r in rows),
                last_relative_l2_max=max(r["last"]["relative_l2"] for r in rows),
                last_max_abs=max(r["last"]["max_abs"] for r in rows))


def build(root, device="cpu", *, verify=False):
    folder = Path(root).resolve() / "layers"
    if folder.resolve() != folder:
        raise ValueError("多层特征目录重定向")
    clips = _inventory()
    manifest = folder / "manifest.json"
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    data = _read(manifest) if manifest.exists() else {}
    if data.get("recipe") != RECIPE:
        if verify:
            raise ValueError("多层特征清单缺失或提取方式变更")
        data = dict(recipe=RECIPE, files={}, records={})
    records, files = data["records"], data["files"]
    hubert = cpu_retry = previous = source_audio = None
    for i, (name, info) in enumerate(clips.items(), 1):
        dest = folder / name
        frames = info["frames"]
        saved = records.get(name, {})
        if (saved.get("info") == info and dest.is_file()
                and (info["input"] == "npz" or 0 <= saved["last"]["relative_l2"] <= .01)
                and files.get(name) == digest(dest)):
            load_layers(dest, frames)
            continue
        if verify:
            raise ValueError("多层特征缺失或摘要不符 " + name)
        if hubert is None:
            hubert = voice.load_hubert(device)
        with np.load(FEATURES / "train" / name, allow_pickle=False) as archive:
            phone = archive["phone"]
            if phone.shape != (frames, 768):
                raise ValueError("原始内容特征长度不符 " + name)
            if info["input"] == "source":
                if info["file"] != previous:
                    source_audio = _source_audio(MATERIALS / info["file"])
                    previous = info["file"]
                x, start = source_audio, info["start"]
            else:
                x = _normalize(audio.resample(archive["audio"], 40000, 16000))
                start = 0
        six, nine, last = extract(hubert, x, start, start+frames, device)
        check = _compare(last, phone)
        backend = device
        if device == "cuda" and info["input"] == "source" and check["relative_l2"] > .01:
            print(f"{name} CUDA rel_L2={check['relative_l2']:.6g}, retrying on CPU", flush=True)
            if cpu_retry is None:
                cpu_retry = voice.load_hubert("cpu")
            backend = "cpu"
            six, nine, last = extract(cpu_retry, x, start, start+frames, backend)
            check = _compare(last, phone)
        if info["input"] == "source" and check["relative_l2"] > .01:
            hint = "，可用 --device cuda 接续" if device == "cpu" else ""
            raise ValueError(f"HuBERT 末层相对误差超过 1% {name} {check}{hint}")
        with np.errstate(over="raise"):
            six, nine = six.astype("f2"), nine.astype("f2")
        _save(dest, lambda stream: np.savez(stream, mid6=six, mid9=nine))
        load_layers(dest, frames)
        files[name] = digest(dest)
        records[name] = dict(info=info, last=check, device=backend)
        data.pop("summary", None)
        _publish(folder, data)
        print(f"[{i}/{len(clips)}] {name} {info['input']} rel_L2={check['relative_l2']:.6g}", flush=True)

    if records.keys() != clips.keys() or files.keys() != clips.keys() or (
            {p.name for p in folder.glob("*.npz")} != clips.keys()):
        raise ValueError("多层特征目录与训练集不匹配")
    summary = _summary(records)
    if verify and data.get("summary") != summary:
        raise ValueError("多层特征复核报告不完整")
    if not verify and data.get("summary") != summary:
        data["summary"] = summary
        _publish(folder, data)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--verify", action="store_true", help="只读核对输入、缓存和复核报告")
    args = parser.parse_args()
    torch.set_num_threads(3)
    build(args.root, args.device, verify=args.verify)
