#!/usr/bin/env python3
"""
MSST Inference Patches & YAML Sanitizer for python-audio-separator
==================================================================
Applies ZFTurbo Music-Source-Separation-Training (MSST) inference fixes to
`audio-separator` at runtime (targeting v0.47.0, with compatibility guards for
newer versions):

  1. Disables `spec_utils.normalize()` whole-track peak attenuation so a single
     >1.0 transient never scales down an entire song (matches MSST `normalize: false`).
  2. Fixes `MelBandRoformer.__init__` ignoring `mlp_expansion_factor != 4` and
     list-vs-tuple `multi_stft_resolutions_window_sizes`.
  3. Losslessly strips strictly-all-zero unexpected bias keys on load_state_dict.
  4. Upgrades `MDXCSeparator._run_roformer_model()` and `.demix()` to official
     ZFTurbo MSST inference:
       - `zero_dc` (`stft_repr[:, 0] = 0`) & exact `torch.istft(..., length=raw_len)`
       - Reflective song-boundary padding (`border = chunk_size - step`)
       - Official MSST 10% linear flat-top trapezoidal window (`O >= 2`) and
         flat `1.0` window (`O == 1`, zero seam clicks)
       - Exact YAML sample `audio.chunk_size` (no `dim_t` truncation)
       - Optional `--overlap`, `--tta` (`0` / `3` / `4`), and power-of-2 `--bigshifts`
       - Automatic CPU accumulation fallback on GPU VRAM OOM
  5. Preserves sanitized `.yaml`/`.yml` configs against `audio-separator 0.49+`
     checksum reversion while keeping binary checkpoint SHA-256 checks active.
"""

from __future__ import annotations

import gc
import os
import re
from pathlib import Path

import numpy as np


_CORE_OVERLAP2_YAMLS = {
    "config_bs_roformer_vocals_resurrection_unwa.yaml",
    "bs_resurrection2_quality_test_unwa_config.yaml",
    "bs_leap_voc_conf.yaml",
    "leap_xe_config_voc.yaml",
    "config_bs_roformer_ft1_anvuew.yaml",
    "config_deux_becruily.yaml",
    "mbr_kimft2_unwa_config.yaml",
}

_LEAP_DIM_T_1723_YAMLS = {
    "leap_xe_config_voc.yaml",
    "bs_resurrection2_quality_test_unwa_config.yaml",
    "bs_leap_voc_conf.yaml",
}


def sanitize_roformer_yaml(yaml_path: Path) -> None:
    """
    Applies section-aware MSST inference fixes to downloaded RoFormer YAML configs:
      1. Sets `use_torch_checkpoint: False` (avoids training checkpoint overhead).
      2. Fixes `config_bs_roformer_vocals_resurrection_unwa.yaml`'s upstream
         `stft_hop_length: 441 -> 512` mismatch (pcunwa's true training hop).
      3. Inside `inference:` only: sets `num_overlap: 2` for the ensemble models and
         aligns `inference.dim_t` with `audio.chunk_size / model.stft_hop_length + 1`.
    """
    if not yaml_path.exists():
        return
    try:
        txt = yaml_path.read_text(encoding="utf-8")
        new_txt = re.sub(r"(use_torch_checkpoint\s*:\s*)True", r"\1False", txt, flags=re.IGNORECASE)
        yname = yaml_path.name.lower()

        if yname == "config_bs_roformer_vocals_resurrection_unwa.yaml":
            new_txt = re.sub(
                r"(^[ \t]*stft_hop_length\s*:\s*)441\b",
                r"\g<1>512",
                new_txt,
                flags=re.MULTILINE,
            )

        aud_sec = re.search(
            r"^audio\s*:\s*(?:#.*)?\r?\n((?:[ \t]+.*(?:\r?\n|$)|[ \t]*#.*(?:\r?\n|$)|[ \t]*(?:\r?\n|$))*)",
            new_txt,
            flags=re.MULTILINE,
        )
        mod_sec = re.search(
            r"^model\s*:\s*(?:#.*)?\r?\n((?:[ \t]+.*(?:\r?\n|$)|[ \t]*#.*(?:\r?\n|$)|[ \t]*(?:\r?\n|$))*)",
            new_txt,
            flags=re.MULTILINE,
        )
        aud_chunk_m = (
            re.search(r"^[ \t]+chunk_size\s*:\s*(\d+)", aud_sec.group(1), flags=re.MULTILINE)
            if aud_sec
            else None
        )
        stft_hop_m = (
            re.search(r"^[ \t]+stft_hop_length\s*:\s*(\d+)", mod_sec.group(1), flags=re.MULTILINE)
            if mod_sec
            else None
        )

        inf_match = re.search(
            r"(^inference\s*:\s*(?:#.*)?\r?\n)((?:[ \t]+.*(?:\r?\n|$)|[ \t]*#.*(?:\r?\n|$)|[ \t]*(?:\r?\n|$))*)",
            new_txt,
            flags=re.MULTILINE,
        )
        if inf_match:
            inf_header = inf_match.group(1)
            inf_body = inf_match.group(2)
            inf_body = re.sub(
                r"(num_overlap\s*:\s*)1(\s*(?:#.*)?$)",
                r"\g<1>2\2",
                inf_body,
                flags=re.MULTILINE,
            )
            if yname in _CORE_OVERLAP2_YAMLS:
                inf_body = re.sub(
                    r"(num_overlap\s*:\s*)\d+(\s*(?:#.*)?$)",
                    r"\g<1>2\2",
                    inf_body,
                    flags=re.MULTILINE,
                )
            if yname in _LEAP_DIM_T_1723_YAMLS:
                inf_body = re.sub(r"(^[ \t]*dim_t\s*:\s*)\d+", r"\g<1>1723", inf_body, flags=re.MULTILINE)
            elif aud_chunk_m and stft_hop_m and not re.search(r"^[ \t]+chunk_size\s*:\s*\d+", inf_body, flags=re.MULTILINE):
                hop_val = int(stft_hop_m.group(1))
                chunk_val = int(aud_chunk_m.group(1))
                if hop_val > 0 and chunk_val > 0:
                    derived_dim_t = int(round(chunk_val / hop_val)) + 1
                    inf_body = re.sub(
                        r"(^[ \t]*dim_t\s*:\s*)\d+",
                        rf"\g<1>{derived_dim_t}",
                        inf_body,
                        flags=re.MULTILINE,
                    )
            new_txt = new_txt[: inf_match.start()] + inf_header + inf_body + new_txt[inf_match.end() :]

        if new_txt != txt:
            yaml_path.write_text(new_txt, encoding="utf-8")
    except Exception:
        pass


def patch_audio_separator() -> None:
    """Applies all 5 verified MSST runtime patches to `audio-separator` (idempotent)."""
    # 1. Disable whole-track peak attenuation in spec_utils.normalize()
    try:
        from audio_separator.separator.uvr_lib_v5 import spec_utils

        if not getattr(spec_utils, "_ugamii_unattenuated", False):
            _orig_norm = spec_utils.normalize

            def _unattenuated_normalize(wave, max_peak=1.0, min_peak=None):
                if max_peak >= 1.0 and not min_peak:
                    arr = np.asarray(wave)
                    if arr.size == 0 or not np.isfinite(arr).all():
                        return _orig_norm(wave, max_peak=max_peak, min_peak=min_peak)
                    return arr
                return _orig_norm(wave, max_peak=max_peak, min_peak=min_peak)

            spec_utils.normalize = _unattenuated_normalize
            spec_utils._ugamii_unattenuated = True
    except Exception:
        pass

    # 2. Fix MelBandRoformer.__init__ mlp_expansion_factor & window-size tuple
    try:
        import torch
        from audio_separator.separator.uvr_lib_v5.roformer import mel_band_roformer as mbr_mod

        if not getattr(mbr_mod.MelBandRoformer, "_ugamii_mlp_patched", False):
            _orig_mbr_init = mbr_mod.MelBandRoformer.__init__

            def _patched_mbr_init(self, *args, **kwargs):
                if isinstance(kwargs.get("multi_stft_resolutions_window_sizes"), list):
                    kwargs["multi_stft_resolutions_window_sizes"] = tuple(
                        kwargs["multi_stft_resolutions_window_sizes"]
                    )
                _orig_mbr_init(self, *args, **kwargs)
                mlp_exp = getattr(self, "mlp_expansion_factor", 4)
                if mlp_exp != 4 and getattr(self, "mask_estimators", None):
                    dim_val = kwargs.get("dim", args[0] if args else None)
                    dim_inputs = self.mask_estimators[0].dim_inputs
                    depth_val = kwargs.get("mask_estimator_depth", 1)
                    if dim_val is not None:
                        self.mask_estimators = torch.nn.ModuleList(
                            [
                                mbr_mod.MaskEstimator(
                                    dim=dim_val,
                                    dim_inputs=dim_inputs,
                                    depth=depth_val,
                                    mlp_expansion_factor=mlp_exp,
                                )
                                for _ in range(self.num_stems)
                            ]
                        )

            mbr_mod.MelBandRoformer.__init__ = _patched_mbr_init
            mbr_mod.MelBandRoformer._ugamii_mlp_patched = True
    except Exception:
        pass

    # 3. Lossless strictly-all-zero unexpected-key filter on load_state_dict
    try:
        import torch
        from audio_separator.separator.uvr_lib_v5.roformer import bs_roformer as bsr_mod
        from audio_separator.separator.uvr_lib_v5.roformer import mel_band_roformer as mbr_mod

        for _cls in (bsr_mod.BSRoformer, mbr_mod.MelBandRoformer):
            if getattr(_cls, "_ugamii_zerobias_patched", False):
                continue
            _orig_load_sd = _cls.load_state_dict

            def _make_safe_load_sd(orig_fn):
                def _safe_load_state_dict(self, state_dict, strict=True, *args, **kwargs):
                    if strict and isinstance(state_dict, dict):
                        model_keys = set(self.state_dict().keys())
                        unexpected = [k for k in state_dict.keys() if k not in model_keys]
                        if unexpected:
                            all_zero = all(
                                isinstance(state_dict[uk], torch.Tensor)
                                and bool(torch.all(state_dict[uk] == 0).item())
                                for uk in unexpected
                            )
                            if all_zero:
                                filtered = {k: v for k, v in state_dict.items() if k in model_keys}
                                return orig_fn(self, filtered, strict=True, *args, **kwargs)
                    return orig_fn(self, state_dict, strict=strict, *args, **kwargs)

                return _safe_load_state_dict

            _cls.load_state_dict = _make_safe_load_sd(_orig_load_sd)
            _cls._ugamii_zerobias_patched = True
    except Exception:
        pass

    # 4. Official ZFTurbo MSST RoFormer inference (_run_roformer_model + demix)
    try:
        import torch
        from audio_separator.separator.architectures import mdxc_separator as mdxc_mod

        if not getattr(mdxc_mod.MDXCSeparator, "_ugamii_msst_demix", False):
            _orig_run_roformer = mdxc_mod.MDXCSeparator._run_roformer_model
            _orig_demix = mdxc_mod.MDXCSeparator.demix

            def _patched_run_roformer_model(self, part):
                _orig_istft = torch.istft
                raw_len = int(part.shape[-1])
                do_zero_dc = bool(getattr(self.model_run, "zero_dc", True))

                def _msst_istft(input_spec, *args, **kwargs):
                    if do_zero_dc and isinstance(input_spec, torch.Tensor) and input_spec.ndim >= 2:
                        input_spec = input_spec.clone()
                        input_spec[:, 0] = 0
                    if kwargs.get("length") is None:
                        kwargs["length"] = raw_len
                    return _orig_istft(input_spec, *args, **kwargs)

                torch.istft = _msst_istft
                try:
                    out = _orig_run_roformer(self, part)
                    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
                finally:
                    torch.istft = _orig_istft

            def _reflect_pad_any(t: torch.Tensor, pad_l: int, pad_r: int) -> torch.Tensor:
                out = t
                while pad_l > 0 or pad_r > 0:
                    max_p = max(int(out.shape[-1]) - 1, 0)
                    if max_p <= 0:
                        return torch.nn.functional.pad(out, (pad_l, pad_r), mode="constant", value=0)
                    pl = min(pad_l, max_p)
                    pr = min(pad_r, max_p)
                    out = torch.nn.functional.pad(out, (pl, pr), mode="reflect")
                    pad_l -= pl
                    pad_r -= pr
                return out

            def _patched_demix(self, mix: np.ndarray, override_model_segment_size: bool | None = None) -> dict:
                if not getattr(self, "is_roformer", False) or getattr(self, "pitch_shift", 0) != 0:
                    return _orig_demix(self, mix=mix, override_model_segment_size=override_model_segment_size)

                orig_mix = mix
                if override_model_segment_size is None:
                    override_model_segment_size = self.override_model_segment_size

                mix_t = torch.tensor(mix, dtype=torch.float32)
                num_stems = (
                    1
                    if self.model_data_cfgdict.training.target_instrument
                    else len(self.model_data_cfgdict.training.instruments)
                )

                chunk_size = None
                if not getattr(self, "override_model_segment_size", False) and isinstance(
                    getattr(self, "model_data", None), dict
                ):
                    inf_d = self.model_data.get("inference") or {}
                    aud_d = self.model_data.get("audio") or {}
                    c_cand = inf_d.get("chunk_size") or aud_d.get("chunk_size")
                    if isinstance(c_cand, (int, float)) and int(c_cand) > 0:
                        chunk_size = int(c_cand)

                if chunk_size is None:
                    mdx_segment_size = (
                        self.segment_size if override_model_segment_size else self.model_data_cfgdict.inference.dim_t
                    )
                    stft_hop_len = (
                        getattr(self.model_data_cfgdict.model, "stft_hop_length", None)
                        or self.model_data_cfgdict.audio.hop_length
                    )
                    chunk_size = int(stft_hop_len) * (int(mdx_segment_size) - 1)

                ov_override = int(getattr(self, "roformer_overlap_override", 0) or 0)
                num_overlap = max(ov_override if ov_override > 0 else int(self.overlap), 1)
                fade_size = 0 if num_overlap == 1 else (chunk_size // 10)
                step = chunk_size // num_overlap
                if step <= 0:
                    raise ValueError(f"MDXC overlap ({num_overlap}) must not exceed chunk size ({chunk_size})")
                border = chunk_size - step
                length_init = int(mix_t.shape[-1])

                tta_mode = int(getattr(self, "roformer_tta_mode", 0) or 0)
                if tta_mode not in (0, 3, 4):
                    tta_mode = 3 if bool(getattr(self, "enable_roformer_tta", False)) else 0
                elif tta_mode == 0 and bool(getattr(self, "enable_roformer_tta", False)):
                    tta_mode = 3
                tta_passes = tta_mode if tta_mode in (3, 4) else 1

                bigshifts = max(1, int(getattr(self, "roformer_bigshifts", 1) or 1))

                device = next(self.model_run.parameters()).device
                actual_stems = int(getattr(self.model_run, "num_stems", num_stems) or num_stems)
                n_out_stems = max(num_stems, actual_stems)
                max_pad_l = border + ((bigshifts - 1) * step // bigshifts if bigshifts > 1 else 0)
                max_padded_len = length_init + max_pad_l + border

                est_fn = getattr(mdxc_mod, "_estimate_roformer_full_track_buffer_bytes", None)
                if callable(est_fn):
                    estimated_buffer_bytes = est_fn(
                        num_instruments=n_out_stems,
                        channels=int(mix_t.shape[0]),
                        samples=max_padded_len,
                        chunk_size=chunk_size,
                    )
                else:
                    estimated_buffer_bytes = (
                        n_out_stems * int(mix_t.shape[0]) * max_padded_len * 4
                        + max_padded_len * 4
                        + chunk_size * 4
                    )

                acc_fn = getattr(mdxc_mod, "should_accumulate_on_device", None)
                if callable(acc_fn):
                    accumulate_on_device = acc_fn(device, estimated_buffer_bytes)
                else:
                    accumulate_on_device = getattr(device, "type", None) == "cuda"

                if accumulate_on_device and getattr(device, "type", None) == "cuda":
                    try:
                        free_vram, _ = torch.cuda.mem_get_info(device)
                        avail_vram = (
                            free_vram + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
                        )
                        if estimated_buffer_bytes >= 0.5 * avail_vram:
                            accumulate_on_device = False
                    except Exception:
                        pass
                accumulation_device = device if accumulate_on_device else torch.device("cpu")
                release_dml_fn = getattr(mdxc_mod, "_release_dml_memory_if_needed", None)

                # O == 1 uses flat 1.0 window (eliminates seam clicks);
                # O >= 2 uses exact ZFTurbo MSST 10% linear flat-top trapezoidal window.
                windowing_array = torch.ones(chunk_size, dtype=torch.float32, device=accumulation_device)
                if fade_size > 0:
                    windowing_array[:fade_size] = torch.linspace(
                        0.0, 1.0, fade_size, dtype=torch.float32, device=accumulation_device
                    )
                    windowing_array[-fade_size:] = torch.linspace(
                        1.0, 0.0, fade_size, dtype=torch.float32, device=accumulation_device
                    )

                pass_schedule = [(a, b) for a in range(tta_passes) for b in range(bigshifts)]
                total_passes = len(pass_schedule)
                tta_labels = {0: "L/R", 1: "R/L", 2: "-L/R", 3: "-R/L"}

                def _apply_tta_aug(src: torch.Tensor, a_idx: int) -> torch.Tensor:
                    if a_idx == 1:
                        return torch.flip(src, dims=[0])
                    if a_idx == 2:
                        return -src
                    if a_idx == 3:
                        return -torch.flip(src, dims=[0])
                    return src

                def _apply_tta_unaug(out_t: torch.Tensor, a_idx: int) -> torch.Tensor:
                    if a_idx == 1:
                        return torch.flip(out_t, dims=[1])
                    if a_idx == 2:
                        return -out_t
                    if a_idx == 3:
                        return -torch.flip(out_t, dims=[1])
                    return out_t

                with torch.no_grad():
                    def _run_one_pass(a_idx: int, b_idx: int, pass_ordinal: int) -> torch.Tensor:
                        nonlocal accumulation_device, windowing_array
                        aug_mix = _apply_tta_aug(mix_t, a_idx)
                        shift_samples = (b_idx * step) // bigshifts if bigshifts > 1 else 0
                        if bigshifts == 1 and length_init <= 2 * border:
                            pad_l, pad_r = 0, 0
                            p_mix_t = aug_mix
                        else:
                            pad_l = border + shift_samples
                            pad_r = border
                            p_mix_t = (
                                _reflect_pad_any(aug_mix, pad_l, pad_r) if (pad_l > 0 or pad_r > 0) else aug_mix
                            )

                        pass_req_shape = (n_out_stems, int(p_mix_t.shape[0]), int(p_mix_t.shape[-1]))
                        chunk_starts = list(range(0, int(p_mix_t.shape[1]), step))
                        num_chunks = max(len(chunk_starts), 1)

                        try:
                            result = torch.zeros(pass_req_shape, dtype=torch.float32, device=accumulation_device)
                            counter = torch.zeros(pass_req_shape[2], dtype=torch.float32, device=accumulation_device)
                        except RuntimeError:
                            accumulation_device = torch.device("cpu")
                            windowing_array = windowing_array.to(accumulation_device)
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            result = torch.zeros(pass_req_shape, dtype=torch.float32, device=accumulation_device)
                            counter = torch.zeros(pass_req_shape[2], dtype=torch.float32, device=accumulation_device)

                        for start_idx in chunk_starts:
                            part = p_mix_t[:, start_idx : start_idx + chunk_size].to(device)
                            chunk_len = int(part.shape[-1])
                            if chunk_len < chunk_size:
                                pad_len = chunk_size - chunk_len
                                pad_mode = "reflect" if (chunk_len > chunk_size // 2 and pad_len < chunk_len) else "constant"
                                part = torch.nn.functional.pad(part, (0, pad_len), mode=pad_mode, value=0)
                            try:
                                x = self._run_roformer_model(part)
                            except RuntimeError as oom_err:
                                if "out of memory" not in str(oom_err).lower():
                                    raise
                                if accumulation_device.type == "cuda":
                                    accumulation_device = torch.device("cpu")
                                    result = result.to(accumulation_device)
                                    counter = counter.to(accumulation_device)
                                    windowing_array = windowing_array.to(accumulation_device)
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                x = self._run_roformer_model(part)

                            if x.device != accumulation_device or x.dtype != torch.float32:
                                x = x.to(device=accumulation_device, dtype=torch.float32)
                            if callable(release_dml_fn):
                                release_dml_fn(device)

                            window = windowing_array.clone()
                            if fade_size > 0:
                                if start_idx == 0:
                                    window[:fade_size] = 1.0
                                if start_idx + step >= int(p_mix_t.shape[1]):
                                    window[-fade_size:] = 1.0

                            safe_len = min(chunk_len, int(x.shape[-1]), int(window.shape[0]))
                            if safe_len > 0:
                                result[..., start_idx : start_idx + safe_len] += x[..., :safe_len] * window[:safe_len]
                                counter[start_idx : start_idx + safe_len] += window[:safe_len]

                        if total_passes > 1:
                            print(
                                f"      Pass {pass_ordinal}/{total_passes} "
                                f"[{tta_labels.get(a_idx, a_idx)} | Shift {b_idx + 1}/{bigshifts}] "
                                f"-> {num_chunks}/{num_chunks} chunks done",
                                flush=True,
                            )

                        counter.clamp_(min=1e-10)
                        result.div_(counter)
                        if pad_l > 0 or pad_r > 0:
                            result = result[..., pad_l : pad_l + length_init]
                        del counter
                        return _apply_tta_unaug(result, a_idx)

                    if total_passes == 1:
                        a0, b0 = pass_schedule[0]
                        inferenced_outputs = _run_one_pass(a0, b0, 1)
                    else:
                        accum_cpu = np.zeros((n_out_stems, int(mix_t.shape[0]), length_init), dtype=np.float64)
                        for p_ord, (a_i, b_i) in enumerate(pass_schedule, 1):
                            pass_out = _run_one_pass(a_i, b_i, p_ord)
                            accum_cpu += pass_out.detach().cpu().numpy().astype(np.float64)
                            del pass_out
                        inferenced_outputs = torch.from_numpy((accum_cpu / float(total_passes)).astype(np.float32))
                        del accum_cpu

                if num_stems > 1:
                    sources = {}
                    for key, value in zip(
                        self.model_data_cfgdict.training.instruments,
                        inferenced_outputs.cpu().detach().numpy(),
                    ):
                        sources[key] = value
                    del inferenced_outputs
                    return sources

                sources = {
                    k: v.cpu().detach().numpy()
                    for k, v in zip([self.model_data_cfgdict.training.target_instrument], inferenced_outputs)
                }
                primary = sources[self.model_data_cfgdict.training.target_instrument]
                del inferenced_outputs
                if self.is_primary_stem_main_target:
                    if primary.shape[1] != orig_mix.shape[1]:
                        primary = mdxc_mod.spec_utils.match_array_shapes(primary, orig_mix)
                    secondary = orig_mix - primary
                    return {
                        self.primary_stem_name: primary,
                        self.secondary_stem_name: secondary,
                    }
                return primary

            mdxc_mod.MDXCSeparator._run_roformer_model = _patched_run_roformer_model
            mdxc_mod.MDXCSeparator.demix = _patched_demix
            mdxc_mod.MDXCSeparator._ugamii_msst_demix = True
    except Exception:
        pass

    # 5. Preserve MSST-sanitized YAML configs on audio-separator 0.49+
    try:
        from audio_separator.separator import Separator

        if hasattr(Separator, "verify_model_file_checksum") and not getattr(
            Separator, "_ugamii_yaml_checksum_patched", False
        ):
            _orig_verify = Separator.verify_model_file_checksum

            def _preserve_sanitized_yaml_checksum(self, path, filename=None):
                check_name = (filename or os.path.basename(str(path))).lower()
                if check_name.endswith((".yaml", ".yml")) and os.path.isfile(path) and os.path.getsize(path) > 0:
                    return True
                return _orig_verify(self, path, filename=filename)

            Separator.verify_model_file_checksum = _preserve_sanitized_yaml_checksum
            Separator._ugamii_yaml_checksum_patched = True
    except Exception:
        pass


def install_offline_patch() -> None:
    """Blocks all network fetches inside `audio-separator` when `--offline` is enabled."""
    from audio_separator.separator import Separator

    if getattr(Separator, "_ugamii_offline_patched", False):
        return

    def _offline_download_if_not_exists(self, url, output_path, verify_checksum=False):
        if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return
        raise FileNotFoundError(
            f"[OFFLINE MODE] Required local file not found: {output_path}\n"
            "Run once online (or with --download-only) to populate models_cache/."
        )

    def _offline_download_first_available(self, urls, output_path):
        if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return
        raise FileNotFoundError(
            f"[OFFLINE MODE] Required local file not found: {output_path}\n"
            "Run once online (or with --download-only) to populate models_cache/."
        )

    Separator.download_file_if_not_exists = _offline_download_if_not_exists
    Separator.download_file_from_first_available = _offline_download_first_available
    Separator._ugamii_offline_patched = True
