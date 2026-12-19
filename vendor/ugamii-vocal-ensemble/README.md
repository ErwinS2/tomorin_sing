# ugamii-vocal-ensemble

Lightweight CLI for running my vocal and instrumental separation ensemble locally or on Google Colab.

---

## Official MVSEP Benchmarks

At the time of benchmarking (`2026-11-07`), **Entry `11136`** ranked as the **#1 Open-Weights** vocal & instrumental ensemble on the public [MVSEP Multisong](https://mvsep.com/quality_checker) leaderboard (every entry ranked above it used private/closed weights) - **even in fast mode**.

### 100-Song MVSEP Multisong ([Entry `11136`](https://mvsep.com/quality_checker/entry/11136), `v15`, Fast Mode: `overlap=2, TTA=OFF`)

| Stem | SDR (dB) | SI-SDR (dB) | L1-Freq | Log-WMSE | Aura-STFT | Aura-MRSTFT | Bleedless | Fullness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vocals** | **`11.9755`** | `11.6316` | `40.5937` | `14.9545` | `10.1251` | `12.5508` | `38.3831` | `18.5189` |
| **Instrumental** | **`18.2830`** | `18.1994` | `41.1791` | `14.9545` | `13.3615` | `17.1194` | `45.3991` | `29.8065` |

---

## Installation

> **Note on `audio-separator` version:** This runner is pinned to **`audio-separator==0.47.0`**, which is the exact version I developed and benchmarked with on MVSEP (plus runtime MSST patches on top in `msst_patch.py`). Support for newer `audio-separator` versions may be updated later, so sticking to `0.47.0` is recommended for now.

### Local PC (Windows / Linux / macOS)

Make sure Python `3.10+` and `ffmpeg` (only needed if your inputs are `.m4a`/`.aac` or other formats unsupported by `libsndfile`) are installed.

```bash
git clone https://github.com/ugamii/ugamii-vocal-ensemble.git
cd ugamii-vocal-ensemble
pip install -r requirements.txt
```

*(Note: on Windows with an NVIDIA GPU, install CUDA-enabled PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first if `pip` installs the CPU-only `torch` build.)*

### Google Colab (No Local GPU Needed)

You can clone and run this directly inside any Google Colab GPU runtime:

```python
!git clone https://github.com/ugamii/ugamii-vocal-ensemble.git
%cd ugamii-vocal-ensemble
!pip install -q -r requirements.txt
!python cli.py "/content/your_song.flac" -o /content/output
```

---

## Usage

On the first run, `cli.py` automatically downloads and SHA-256-verifies all 7 pinned model checkpoints + configs into `models_cache/` and caches them for future runs.

*(In Google Colab cells, prefix shell commands below with `!`, e.g. `!python cli.py "song.mp3"`.)*

```bash
# Fast / Default (as benchmarked — exact MVSEP Entry 11136 settings: overlap=2, TTA=OFF, BigShifts=1)
python cli.py "path/to/song.flac"
# (Explicit equivalent: python cli.py "path/to/song.flac" --overlap 2 --tta 0 --bigshifts 1)

# Fastest / lower quality (~2x faster than benchmarked, 1x chunk pass with no overlap)
python cli.py "song.flac" --overlap 1

# Higher quality (traditional way: overlap=4 + 3-pass MSST TTA, ~6x slower than benchmarked)
python cli.py "song.flac" --overlap 4 --tta 3

# Higher quality (experimental: overlap=2 + BigShifts=4, ~4x slower — not yet MVSEP-benchmarked,
# but local tests suggest it may give higher quality than traditional overlap/TTA)
python cli.py "song.flac" --overlap 2 --bigshifts 4

# Custom output folder & model cache
python cli.py "song.wav" -o separated/ --models-dir models_cache/

# Pre-download all 7 models once, then run completely offline
python cli.py --download-only
python cli.py "song.flac" --offline
```

Outputs are written to `<output>/<song_name>/`:
- `<song_name>_Vocals.wav` — 7-model `v15` 1025-band complex STFT ensemble vocals
- `<song_name>_Instrumental.wav` — bit-exact `float64` residual (`Mix - Vocals`)

### CLI Flags

| Flag | Default | Description |
| :--- | :---: | :--- |
| `input` | *(required)* | Input audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, etc.) |
| `-o`, `--output` | `output` | Output directory |
| `--models-dir` | `models_cache` | Directory to store/cache the 7 checkpoints & YAMLs |
| `--overlap` | `0` (`Auto = 2`) | RoFormer chunk overlap: `0` (YAML default `2`), `1`, `2`, `4`, `8`, or `16` |
| `--tta` | `0` (`OFF`) | Test-Time Augmentation: `0` (OFF), `3` (MSST 3-pass), or `4` (Symmetric 4-pass) |
| `--bigshifts` | `1` (`OFF`) | Power-of-2 temporal phase shifts: `1`, `2`, `4`, or `8` *(non-power-of-2 shifts like 6/12 were found to degrade SDR)* |
| `--fp32` | `False` | Force strict FP32 math (disables FP16 & TF32; ~2x slower, negligible ~0.001 dB difference) |
| `--offline` | `False` | Strict zero-internet mode using pre-cached files in `--models-dir` |
| `--vocals-only` | `False` | Skip exporting `<song>_Instrumental.wav` |
| `--subtype` | `auto` | Output WAV subtype: `auto` (`FLOAT` for 32-bit inputs, `PCM_24` otherwise), `PCM_24`, `PCM_16`, or `FLOAT` |
| `--keep-temp` | `False` | Keep the 7 individual model vocal WAVs in `_temp_work/` after blending |
| `--download-only` | `False` | Download and verify all 7 models into `--models-dir`, then exit |

---

## How It Works

### Models Used
- **BS-RoFormer (`pcunwa`):** `Resurrection v1`, `Resurrection v2`, `Leap v1`, `Leap Xe`
- **BS-RoFormer (`anvuew`):** `FT1 (SDR 12.55)`
- **Mel-Band-RoFormer:** `Deux` (`becruily`), `Kim FT2` (`unwa` / `KimberleyJSN`)

### Why It Scores Higher Than Stock Ensembling
- **Runtime patches (`msst_patch.py`):** Fixes `Resurrection v1`'s broken `stft_hop_length` config (`441 -> 512`), switches `audio-separator` to MSST reflective edge padding + 10% linear chunk windowing, and keeps internal audio in unattenuated 32-bit float.
- **Per-frequency blending (`ensemble.py`):** Instead of a flat average, each model gets its own weight at every STFT frequency bin (`7 × 1025`), tuned on 59 songs (`MUSDB18-HQ`, `SonicSets`, `Cambridge-MT`, `AlbumDB`, `Zovda`, and clean `BASS-dB`) with blind cross-validation and leakage filtering.
- **Residual instrumental:** Computed directly as `Mix - Vocals` in 64-bit float, beating standalone instrumental models at zero extra GPU time.

---

## Requirements

- **GPU:** CUDA GPU recommended (tested on free Google Colab T4; falls back to CPU automatically).
- **Disk:** ~2.33 GiB for cached models in `models_cache/`.

---

## Credits & License

Code and ensemble weights are under the **[MIT License](LICENSE)**. Downloaded checkpoints remain under their respective authors' terms.

Thanks to `pcunwa`, `anvuew`, `becruily`, `KimberleyJSN`, `ZFTurbo` ([MSST](https://github.com/ZFTurbo/Music-Source-Separation-Training)), `nomadkaraoke` ([python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)), and `noblebarkrr` (`mvsepless_resources`).
