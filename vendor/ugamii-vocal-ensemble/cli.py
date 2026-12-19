#!/usr/bin/env python3
"""
ugamii-vocal-ensemble
=====================
Lightweight CLI runner for the per-frequency complex STFT vocal & residual
instrumental separation ensemble.

Usage:
    python cli.py song.flac
    python cli.py song.mp3 -o output/ --overlap 2 --tta 0 --bigshifts 1
    python cli.py --download-only --models-dir models_cache
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

from ensemble import (
    atomic_save_stereo,
    blend_vocals,
    compute_residual_instrumental,
    prepare_working_input,
)
from msst_patch import install_offline_patch, patch_audio_separator, sanitize_roformer_yaml


# Pinned ensemble model list in canonical weight-matrix order.
# Every checkpoint & YAML is pinned to an immutable commit + SHA-256 hash.
MODELS: tuple[dict[str, object], ...] = (
    {
        "label": "Resurrection v1",
        "filename": "bs_roformer_vocals_resurrection_unwa.ckpt",
        "yaml": "config_bs_roformer_vocals_resurrection_unwa.yaml",
        "friendly_name": "Roformer Model: BS Roformer | Vocals Resurrection v1 by unwa",
        "ckpt_url": "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/bs_roformer_vocals_resurrection_unwa.ckpt",
        "ckpt_sha256": "9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5",
        "ckpt_bytes": 204510749,
        "yaml_url": "https://huggingface.co/pcunwa/BS-Roformer-Resurrection/raw/8fc1a62f765e3e738db8394d7e87e379acc4c675/BS-Roformer-Resurrection-Config.yaml",
        "yaml_sha256": "79c65b6158c8e9236c9f02247cbb2fb6eb0007c42c47799e9de8e86f474556c6",
    },
    {
        "label": "Resurrection v2",
        "filename": "bs_resurrection2_quality_test_unwa.ckpt",
        "yaml": "bs_resurrection2_quality_test_unwa_config.yaml",
        "friendly_name": "Roformer Model: BS Roformer | Vocals Resurrection 2 by unwa",
        "ckpt_url": "https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/283025218e6447db47da1ad18df3c2f67ca8d66d/bs_roformer/bs_resurrection2_quality_test_unwa.ckpt",
        "ckpt_sha256": "02b935058ce77d3ed36d3834afcd8cc150a0c7dba1c27d3b1a35a92157b913ae",
        "ckpt_bytes": 238197672,
        "yaml_url": "https://huggingface.co/noblebarkrr/mvsepless_resources/raw/283025218e6447db47da1ad18df3c2f67ca8d66d/bs_roformer/bs_resurrection2_quality_test_unwa_config.yaml",
        "yaml_sha256": "fb4238cd1e0cd6e6620b3f4e70bbea0dc5b1f1bdcf51f96b5091d2ee6794b8c8",
    },
    {
        "label": "Leap v1",
        "filename": "bs_roformer_leap_voc.ckpt",
        "yaml": "bs_leap_voc_conf.yaml",
        "friendly_name": "Roformer Model: BS Roformer | Leap v1 Vocals by unwa",
        "ckpt_url": "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/bs_roformer_leap_voc.ckpt",
        "ckpt_sha256": "8c0e4bfff6be150a12582a7c236379aa42102b7f43831900df5b2addf924da7c",
        "ckpt_bytes": 238220459,
        "yaml_url": "https://huggingface.co/pcunwa/BS-Roformer-Leap/raw/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/bs_leap_voc_conf.yaml",
        "yaml_sha256": "fb4238cd1e0cd6e6620b3f4e70bbea0dc5b1f1bdcf51f96b5091d2ee6794b8c8",
    },
    {
        "label": "Leap Xe",
        "filename": "bs_leap_xe_voc.ckpt",
        "yaml": "leap_xe_config_voc.yaml",
        "friendly_name": "Roformer Model: BS Roformer | Leap Xe Vocals by unwa",
        "ckpt_url": "https://huggingface.co/pcunwa/BS-Roformer-Leap/resolve/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/bs_leap_xe_voc.ckpt",
        "ckpt_sha256": "b739c1d2d87a81cd3dd3844ed9ad0bd678708c7a0a761a03a1aaff9af79a096d",
        "ckpt_bytes": 267796851,
        "yaml_url": "https://huggingface.co/pcunwa/BS-Roformer-Leap/raw/4e47d6662ae82eaa8b4ac4329fe66099a843b48e/Xe/leap_xe_config_voc.yaml",
        "yaml_sha256": "d3cb8c84be2e9bcbc64c1086e2256dc097ab5addebc5ce507818e90ff8cbdc25",
    },
    {
        "label": "Anvuew FT1",
        "filename": "bs_roformer_ft1_anvuew_sdr_12.55.ckpt",
        "yaml": "config_bs_roformer_ft1_anvuew.yaml",
        "friendly_name": "Roformer Model: BS Roformer | Vocals FT1 SDR 12.55 by anvuew",
        "ckpt_url": "https://huggingface.co/anvuew/BS-RoFormer/resolve/24988f47270cb3529b62c4f3bbb8234f4586de9b/bs_roformer_ft1_anvuew_sdr_12.55.ckpt",
        "ckpt_sha256": "60347271e8493fdff28ef558c3b2297afb869a1f4462594ed548038264bec395",
        "ckpt_bytes": 204493312,
        "yaml_url": "https://huggingface.co/anvuew/BS-RoFormer/raw/24988f47270cb3529b62c4f3bbb8234f4586de9b/config.yaml",
        "yaml_sha256": "033e57abee226a480ef410e0631b9fe00e8b7bc9a3bb5fe55659d0b43a238701",
    },
    {
        "label": "Becruily Deux",
        "filename": "becruily_deux.ckpt",
        "yaml": "config_deux_becruily.yaml",
        "friendly_name": "Roformer Model: MelBand Roformer | Deux by becruily",
        "ckpt_url": "https://huggingface.co/becruily/mel-band-roformer-deux/resolve/402dd9a19baaed8c6f1b54458ce6ae2ae19f354e/becruily_deux.ckpt",
        "ckpt_sha256": "10255c02295bf3e3865d4ee50ff752d7b19b124ed5fd93b147babc4333eda3aa",
        "ckpt_bytes": 435006815,
        "yaml_url": "https://huggingface.co/becruily/mel-band-roformer-deux/raw/402dd9a19baaed8c6f1b54458ce6ae2ae19f354e/config_deux_becruily.yaml",
        "yaml_sha256": "bb3ea9bce37ca96d63568490d5a92d7e41df3d7726788b6970c10d89eb62d902",
    },
    {
        "label": "Kim FT2",
        "filename": "mbr_kimft2_unwa.ckpt",
        "yaml": "mbr_kimft2_unwa_config.yaml",
        "friendly_name": "Roformer Model: MelBand Roformer | Kim FT2 Vocals by unwa",
        "ckpt_url": "https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/283025218e6447db47da1ad18df3c2f67ca8d66d/mel_band_roformer/mbr_kimft2_unwa.ckpt",
        "ckpt_sha256": "5ed7b9e4c2eebbec7a7e5e8113058f7b68ba5e6048db8eaccfbbeb884c7884c0",
        "ckpt_bytes": 913100690,
        "yaml_url": "https://huggingface.co/noblebarkrr/mvsepless_resources/raw/283025218e6447db47da1ad18df3c2f67ca8d66d/mel_band_roformer/mbr_kimft2_unwa_config.yaml",
        "yaml_sha256": "b6989730c0fc6c2144cffa373325b5a638cf1493ac3ccf093b7efb3edd432d02",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_verified_manifest(model_cache_dir: Path) -> dict[str, str]:
    manifest_p = model_cache_dir / ".ugamii_verified.json"
    if manifest_p.is_file():
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def _save_verified_manifest(model_cache_dir: Path, manifest: dict[str, str]) -> None:
    manifest_p = model_cache_dir / ".ugamii_verified.json"
    tmp = manifest_p.with_name(f"{manifest_p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(manifest_p)
    except OSError:
        tmp.unlink(missing_ok=True)


def _download_verified(
    url: str,
    dst: Path,
    verified_manifest: dict[str, str],
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    skip_existing_yaml: bool = False,
) -> bool:
    """Downloads a model or YAML atomically with SHA-256 verification and retries. Returns True if manifest changed."""
    manifest_dirty = False
    if dst.is_file() and dst.stat().st_size > 0:
        if skip_existing_yaml and dst.suffix.lower() in {".yaml", ".yml"}:
            sanitize_roformer_yaml(dst)
            return False
        if expected_bytes is not None and dst.stat().st_size != expected_bytes:
            print(f"   [!] Size mismatch on cached {dst.name}; re-downloading...", flush=True)
        elif expected_sha256 is not None:
            if verified_manifest.get(dst.name) == expected_sha256:
                return False
            if _sha256_file(dst) == expected_sha256:
                verified_manifest[dst.name] = expected_sha256
                return True
            print(f"   [!] SHA-256 mismatch on cached {dst.name}; re-downloading...", flush=True)
        else:
            return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            mb_note = f" ({expected_bytes / (1024 * 1024):.1f} MB)" if expected_bytes else ""
            print(f"   Downloading {dst.name}{mb_note} [attempt {attempt}/4]...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "ugamii-vocal-ensemble/1.0"})
            digest = hashlib.sha256()
            downloaded = 0
            with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out_f:
                content_len = resp.headers.get("Content-Length")
                total = int(content_len) if (content_len and content_len.isdigit()) else expected_bytes
                last_pct = -10
                for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                    out_f.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if total and total >= 5 * 1024 * 1024:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 20:
                            last_pct = pct
                            print(f"      {dst.name}: {pct}% ({downloaded / (1024 * 1024):.1f} MB)", flush=True)

            if downloaded == 0 or (expected_bytes is not None and downloaded != expected_bytes):
                raise IOError(f"Unexpected size for {dst.name}: got {downloaded}, expected {expected_bytes}")
            actual_sha = digest.hexdigest()
            if expected_sha256 is not None and actual_sha != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {dst.name}: got {actual_sha}, expected {expected_sha256}"
                )
            tmp.replace(dst)
            if dst.suffix.lower() in {".yaml", ".yml"}:
                sanitize_roformer_yaml(dst)
            elif expected_sha256 is not None:
                verified_manifest[dst.name] = actual_sha
                manifest_dirty = True
            return manifest_dirty
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Failed to download {dst.name} from {url}: {last_err}")


def ensure_models_ready(model_cache_dir: Path, offline: bool = False) -> None:
    """Ensures all ensemble checkpoints and sanitized YAML configs exist in `model_cache_dir`."""
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    if offline:
        missing: list[str] = []
        for m in MODELS:
            ckpt_p = model_cache_dir / str(m["filename"])
            yaml_p = model_cache_dir / str(m["yaml"])
            if not ckpt_p.is_file() or ckpt_p.stat().st_size == 0:
                missing.append(ckpt_p.name)
            if not yaml_p.is_file() or yaml_p.stat().st_size == 0:
                missing.append(yaml_p.name)
            else:
                sanitize_roformer_yaml(yaml_p)
        if missing:
            raise FileNotFoundError(
                f"[OFFLINE MODE] Missing model/config files in {model_cache_dir}:\n  - "
                + "\n  - ".join(missing)
            )
        return

    total_gib = sum(int(m["ckpt_bytes"]) for m in MODELS) / (1024 ** 3)
    print(f"Checking {len(MODELS)} vocal models in {model_cache_dir} (~{total_gib:.2f} GiB total on first run)...", flush=True)
    verified_manifest = _load_verified_manifest(model_cache_dir)
    manifest_dirty = False
    for m in MODELS:
        yaml_p = model_cache_dir / str(m["yaml"])
        ckpt_p = model_cache_dir / str(m["filename"])
        _download_verified(
            url=str(m["yaml_url"]),
            dst=yaml_p,
            verified_manifest=verified_manifest,
            expected_sha256=str(m["yaml_sha256"]),
            skip_existing_yaml=True,
        )
        if _download_verified(
            url=str(m["ckpt_url"]),
            dst=ckpt_p,
            verified_manifest=verified_manifest,
            expected_sha256=str(m["ckpt_sha256"]),
            expected_bytes=int(m["ckpt_bytes"]),
        ):
            manifest_dirty = True
    if manifest_dirty:
        _save_verified_manifest(model_cache_dir, verified_manifest)


def register_models_in_audio_separator(model_cache_dir: Path, work_dir: Path, offline: bool = False) -> None:
    """Registers the ensemble models inside `download_checks.json` for `audio-separator`."""
    from audio_separator.separator import Separator

    checks_path = model_cache_dir / "download_checks.json"
    if not offline:
        init_sep = Separator(
            model_file_dir=str(model_cache_dir),
            output_dir=str(work_dir),
            info_only=True,
            log_level=logging.ERROR,
        )
        supported = init_sep.list_supported_model_files()
    elif checks_path.is_file():
        init_sep = Separator(
            model_file_dir=str(model_cache_dir),
            output_dir=str(work_dir),
            info_only=True,
            log_level=logging.ERROR,
        )
        supported = init_sep.list_supported_model_files()
    else:
        supported = {}

    if checks_path.is_file():
        checks_data = json.loads(checks_path.read_text(encoding="utf-8"))
        existed = True
    else:
        checks_data = {
            "vr_download_list": {},
            "mdx_download_list": {},
            "mdx_download_vip_list": {},
            "mdx23c_download_list": {},
            "mdx23c_download_vip_list": {},
            "demucs_download_list": {},
            "roformer_download_list": {},
        }
        existed = False

    known_mdxc_exact: set[tuple[str, str]] = set()
    for _info in (supported.get("MDXC") or {}).values():
        if isinstance(_info, dict) and _info.get("filename"):
            dl_files = [str(x).split("/")[-1] for x in (_info.get("download_files") or [])]
            for _df in dl_files:
                if _df.endswith((".yaml", ".yml")):
                    known_mdxc_exact.add((str(_info["filename"]), _df))

    bucket = checks_data.setdefault("roformer_download_list", {})
    dirty = not existed
    for m in MODELS:
        ckpt = str(m["filename"])
        yaml_fn = str(m["yaml"])
        already_in_checks = any(isinstance(v, dict) and v.get(ckpt) == yaml_fn for v in bucket.values())
        if already_in_checks or (existed and (ckpt, yaml_fn) in known_mdxc_exact):
            continue
        unique_key = f"ugamii-vocal-ensemble [{ckpt}]: {m['friendly_name']}"
        if bucket.get(unique_key) != {ckpt: yaml_fn}:
            bucket[unique_key] = {ckpt: yaml_fn}
            dirty = True

    if dirty:
        tmp = checks_path.with_name(f"{checks_path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(checks_data, indent=2), encoding="utf-8")
            tmp.replace(checks_path)
        except OSError:
            tmp.unlink(missing_ok=True)
            if not offline:
                raise


def _extract_stem_tag(p: Path) -> str:
    matches = re.findall(r"_\(([^)]+)\)_", p.name)
    return matches[-1].strip().lower() if matches else p.stem.lower()


def find_vocal_stem(out_files: list[Path | str], work_dir: Path) -> Path:
    """Finds the vocal stem produced by `audio-separator` regardless of stem capitalization."""
    paths = [Path(f) if Path(f).is_absolute() else (work_dir / f) for f in out_files]
    vocal_aliases = ("vocals", "vocal", "voice")
    for p in paths:
        if _extract_stem_tag(p) in vocal_aliases:
            return p
    for p in paths:
        tag = _extract_stem_tag(p)
        tokens = set(re.findall(r"[a-z0-9]+", tag))
        if any(a in tokens for a in vocal_aliases) and not re.search(r"\b(?:no|non)[\s_-]*vocal", tag):
            return p
    if len(paths) == 2:
        opp = {"instrumental", "instrument", "other", "inst", "accompaniment"}
        for i, p in enumerate(paths):
            if _extract_stem_tag(p) in opp:
                return paths[1 - i]
    raise FileNotFoundError(f"Could not identify vocal stem in {[p.name for p in paths]}")


def separate_song(
    input_audio: Path,
    output_dir: Path,
    model_cache_dir: Path,
    overlap: int = 0,
    tta: int = 0,
    bigshifts: int = 1,
    strict_fp32: bool = False,
    offline: bool = False,
    vocals_only: bool = False,
    subtype: str = "auto",
    keep_temp: bool = False,
) -> tuple[Path, Path | None]:
    """Runs the vocal ensemble + bit-exact residual instrumental pipeline."""
    try:
        import torch
        from audio_separator.separator import Separator
    except ImportError:
        print(
            "\n[!] Missing 'audio-separator' or 'torch'. Install dependencies with:\n"
            "    pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    os.environ.setdefault("TORCH_HOME", str(model_cache_dir / "torch_hub"))
    os.environ.setdefault("HF_HOME", str(model_cache_dir / "hf_cache"))
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    patch_audio_separator()
    if offline:
        install_offline_patch()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = not strict_fp32
        torch.backends.cudnn.allow_tf32 = not strict_fp32
        torch.backends.cudnn.benchmark = True

    ensure_models_ready(model_cache_dir, offline=offline)

    song_name = input_audio.stem
    song_out_dir = output_dir / song_name
    work_dir = song_out_dir / "_temp_work"
    song_out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    register_models_in_audio_separator(model_cache_dir, work_dir, offline=offline)

    device_label = f"CUDA GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"
    ov_label = str(overlap) if overlap > 0 else "2 (YAML default)"
    tta_label = {0: "OFF", 3: "TTA-3 (MSST)", 4: "TTA-4 (Symmetric)"}[tta]
    prec_label = "FP32 (Strict)" if strict_fp32 else "Native FP16 / TF32"

    print("=" * 72, flush=True)
    print(f" ugamii-vocal-ensemble ({len(MODELS)} models)", flush=True)
    print(f" Input:    {input_audio.name}", flush=True)
    print(f" Device:   {device_label} | Precision: {prec_label}", flush=True)
    print(f" Settings: Overlap={ov_label} | TTA={tta_label} | BigShifts={bigshifts}", flush=True)
    print(f" Output:   {song_out_dir}", flush=True)
    print("=" * 72, flush=True)

    t0 = time.perf_counter()
    working_input, orig_sr, auto_subtype, input_changed = prepare_working_input(input_audio, work_dir)
    if input_changed:
        for stale in work_dir.glob("m[0-9][0-9]_*"):
            stale.unlink(missing_ok=True)
    export_subtype = auto_subtype if subtype == "auto" else subtype
    print(
        f"Prepared 44.1 kHz 32-bit float working audio (input SR: {orig_sr} Hz -> export: {export_subtype}).",
        flush=True,
    )

    sep = Separator(
        output_dir=str(work_dir),
        model_file_dir=str(model_cache_dir),
        output_format="WAV",
        normalization_threshold=1.0,
        amplification_threshold=0.0,
        use_soundfile=True,
        use_native_fp16=not strict_fp32,
        log_level=logging.WARNING,
    )
    if strict_fp32:
        sep.use_native_fp16 = False
        sep.use_autocast = False

    run_tag = f"ov{overlap}_tta{tta}_bs{bigshifts}_{'fp32' if strict_fp32 else 'fp16'}"
    vocal_paths: list[Path] = []
    num_models = len(MODELS)

    for idx, meta in enumerate(MODELS, start=1):
        ckpt_name = str(meta["filename"])
        label = str(meta["label"])
        cached_stem = work_dir / f"m{idx:02d}_{Path(ckpt_name).stem}_{run_tag}_vocals.wav"
        done_flag = cached_stem.with_name(cached_stem.name + ".done")

        if cached_stem.is_file() and cached_stem.stat().st_size > 0 and done_flag.is_file():
            print(f"[{idx}/{num_models}] Reusing completed split: {label} ({ckpt_name})", flush=True)
            vocal_paths.append(cached_stem)
            continue

        print(f"[{idx}/{num_models}] Running {label} ({ckpt_name})...", flush=True)
        m_t0 = time.perf_counter()

        sep.model_instance = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sep.load_model(ckpt_name)
        inst = getattr(sep, "model_instance", None)
        if inst is not None:
            inst.output_dir = str(work_dir)
            inst.roformer_overlap_override = overlap
            inst.roformer_tta_mode = tta
            inst.enable_roformer_tta = tta in (3, 4)
            inst.roformer_bigshifts = bigshifts
            if getattr(inst, "model_run", None) is not None and hasattr(
                inst.model_run, "match_input_audio_length"
            ):
                inst.model_run.match_input_audio_length = True

        raw_out = sep.separate(str(working_input))
        raw_paths = [Path(f) if Path(f).is_absolute() else (work_dir / f) for f in raw_out]
        voc_p = find_vocal_stem(raw_paths, work_dir)

        tmp_mv = cached_stem.with_name(f"{cached_stem.name}.{os.getpid()}.part")
        shutil.move(str(voc_p), str(tmp_mv))
        tmp_mv.replace(cached_stem)
        done_flag.write_text("ok\n", encoding="utf-8")

        # Remove unused complement stem (e.g., Deux's Instrumental) immediately to save disk space
        for other_p in raw_paths:
            if other_p != voc_p and other_p.exists():
                other_p.unlink(missing_ok=True)

        print(f"      Done in {time.perf_counter() - m_t0:.1f}s.", flush=True)
        vocal_paths.append(cached_stem)

    # Free last GPU model before complex STFT blending
    sep.model_instance = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Blending {len(vocal_paths)} vocal stems in complex STFT domain...", flush=True)
    master_voc_fp32 = work_dir / "master_voc_fp32.wav"
    vocals_audio, sr = blend_vocals(vocal_paths, master_voc_fp32)

    vocals_out = song_out_dir / f"{song_name}_Vocals.wav"
    atomic_save_stereo(vocals_out, vocals_audio, sr, subtype=export_subtype)
    print(f"Saved: {vocals_out}", flush=True)

    inst_out: Path | None = None
    if not vocals_only:
        print("Computing bit-exact residual instrumental (Mix - Master Vocals)...", flush=True)
        inst_audio = compute_residual_instrumental(working_input, vocals_audio)
        inst_out = song_out_dir / f"{song_name}_Instrumental.wav"
        atomic_save_stereo(inst_out, inst_audio, sr, subtype=export_subtype)
        print(f"Saved: {inst_out}", flush=True)

    if not keep_temp:
        shutil.rmtree(work_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    print(f"Finished in {elapsed:.1f}s.", flush=True)
    return vocals_out, inst_out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "ugamii-vocal-ensemble: Per-frequency complex STFT vocal & "
            "residual instrumental separation CLI"
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to input audio file (.wav, .flac, .mp3, .m4a, .ogg, ...)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--models-dir",
        default="models_cache",
        help="Directory to cache downloaded models & YAMLs (default: models_cache)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        choices=[0, 1, 2, 4, 8, 16],
        default=0,
        help="RoFormer chunk overlap: 0 = YAML default (2), or 1, 2, 4, 8, 16",
    )
    parser.add_argument(
        "--tta",
        type=int,
        choices=[0, 3, 4],
        default=0,
        help="Test-Time Augmentation: 0 = OFF (default), 3 = MSST 3-pass, 4 = Symmetric 4-pass",
    )
    parser.add_argument(
        "--bigshifts",
        type=int,
        choices=[1, 2, 4, 8],
        default=1,
        help="Power-of-2 temporal phase shifts: 1 = OFF (default), 2, 4, or 8",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Strict 32-bit float inference (disables FP16 & TF32)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Zero-internet offline mode using only pre-downloaded models in --models-dir",
    )
    parser.add_argument(
        "--vocals-only",
        action="store_true",
        help="Export only <song>_Vocals.wav (skip residual <song>_Instrumental.wav)",
    )
    parser.add_argument(
        "--subtype",
        choices=["auto", "PCM_24", "PCM_16", "FLOAT"],
        default="auto",
        help="Output WAV bit depth (default: auto -> FLOAT for 32-bit inputs, PCM_24 otherwise)",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep per-model vocal stems and working audio in _temp_work/",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download and verify all models into --models-dir and exit",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    if args.download_only:
        patch_audio_separator()
        ensure_models_ready(models_dir, offline=False)
        try:
            register_models_in_audio_separator(models_dir, models_dir, offline=False)
        except ImportError:
            pass
        print(f"All {len(MODELS)} models verified in {models_dir}.")
        return

    if not args.input:
        parser.error("the following argument is required: input (or pass --download-only)")

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        print(f"[!] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    separate_song(
        input_audio=input_path,
        output_dir=Path(args.output).resolve(),
        model_cache_dir=models_dir,
        overlap=args.overlap,
        tta=args.tta,
        bigshifts=args.bigshifts,
        strict_fp32=args.fp32,
        offline=args.offline,
        vocals_only=args.vocals_only,
        subtype=args.subtype,
        keep_temp=args.keep_temp,
    )


if __name__ == "__main__":
    main()
