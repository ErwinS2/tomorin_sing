"""Matched short comparison of the optional guide lift on the local 搁浅 stems."""
import argparse
import json

import sing  # configure offline models and caches before torch
import numpy as np
from scipy import signal
import soundfile as sf
import torch

from assets import ROOT, digest, local_voice
from cover import audio, voice
from cover.guide_prep import prepare_guide
from cover.pitch import note_metrics

SR = audio.SR
CASES = (("主歌", 16), ("副歌", 202))
BASE = ROOT / "输出" / "搁浅 进阶5轮"
REPORT = ROOT / "训练记录" / "进阶" / "搁浅导唱对照.json"


def read_stem(path):
    parts = []
    with sf.SoundFile(path) as f:
        assert f.samplerate == SR and f.channels == 2
        for _, start in CASES:
            f.seek((start - 3) * SR)
            part = f.read(16 * SR, dtype="float32", always_2d=True)
            assert len(part) == 16 * SR
            parts.append(part)
    return np.concatenate([parts[0], np.zeros((2 * SR, 2), "f"), parts[1]])


def segment(i, rate):
    start = (18 * i + 3) * rate
    return slice(start, start + 10 * rate)


def relative_db(values, selected, reference):
    if not selected.any():
        return None
    energy = np.mean(values[selected] ** 2)
    anchor = np.mean(values[reference] ** 2)
    return round(float(10 * np.log10((energy + 1e-14) / (anchor + 1e-14))), 3)


def evaluate(original_f0, measured_f0, level, guide, dry, anchor, i):
    area = segment(i, 100)
    ref = original_f0[area]
    env = level[area]
    voiced = (ref >= 55) & (env > .05 * np.percentile(env, 97))
    weak = voiced & (env < anchor * 10 ** (-6 / 20))
    quiet = (ref == 0) & (env < anchor * 10 ** (-30 / 20))
    g = audio.rms10(guide, 16000)[area]
    out = audio.rms10(dry)[area]
    band = signal.butter(2, [1400, 3800], "bandpass", fs=SR, output="sos")
    band_env = audio.rms10(signal.sosfiltfilt(band, dry))[area]
    return {
        "all": note_metrics(ref, measured_f0[area], env, 0, threshold=55),
        "weak": note_metrics(np.where(weak, ref, 0), measured_f0[area], env, 0, threshold=55),
        "guide_weak_rel_db": relative_db(g, weak, voiced),
        "dry_weak_rel_db": relative_db(out, weak, voiced),
        "dry_weak_presence_rel_db": relative_db(band_env, weak, voiced),
        "quiet_seconds": round(int(quiet.sum()) / 100, 2),
        "dry_quiet_rel_db": relative_db(out, quiet, voiced),
    }


def run(device, replace):
    torch.set_num_threads(4)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.19)
    paths = [ROOT / "输出" / f"搁浅 {name}导唱对照.wav" for name, _ in CASES]
    if not replace and any(p.exists() for p in [*paths, REPORT]):
        raise FileExistsError("已有导唱试听。如需覆盖这两份试听和记录，请指定 --replace。")
    model, index = local_voice("advanced")
    source, backing = BASE / "01_原人声.wav", BASE / "02_原伴奏.wav"
    v, b = read_stem(source), read_stem(backing)
    x, f0, cuts, plan = voice.analyze(v, device, 0)
    voice.clean()
    env = audio.rms10(x, 16000)
    anchor = np.percentile(env[(f0 >= 70) & (f0 <= 1000)], 90)
    report = dict(device=device, voice="advanced", model_sha256=digest(model),
                  index_sha256=digest(index), seed=2026, room=.10, plan=plan,
                  source_sha256=digest(source), backing_sha256=digest(backing),
                  context_each_s=3, silence_between_contexts_s=2, sections=[])
    mixes = []
    for i, (name, start) in enumerate(CASES):
        report["sections"].append(dict(section=name, start_s=start, end_s=start + 10,
                                      source_lufs=round(audio.loudness(v[segment(i, SR)]), 3)))
        mixes.append([])
    for enabled, key in [(False, "A"), (True, "B")]:
        guide = prepare_guide(x, f0, enabled=enabled)
        print("Converting", key, flush=True)
        y = voice.convert(guide, f0, cuts, plan, device, .52, len(v), lambda *_: None, model, index)
        voice.clean()
        dry = audio.ride_voice(v, y)
        measured = voice.analyze(np.column_stack([dry, dry]), device, 0)[1]
        voice.clean()
        mix, _, _ = audio.master(v + b, b, dry, 0, .10)
        for i, row in enumerate(report["sections"]):
            row[key] = evaluate(f0, measured, env, guide, dry, anchor, i)
            part = mix[segment(i, SR)].copy()
            fade = np.linspace(0, 1, int(.04 * SR))[:, None]
            part[:len(fade)] *= fade
            part[-len(fade):] *= fade[::-1]
            part *= audio.gain(-15 - audio.loudness(part))
            mixes[i].append(part)
            print(row["section"], key, row[key], flush=True)
    if device == "cuda":
        report["peak_torch_reserved_mib"] = int(torch.cuda.max_memory_reserved() / 2**20)
    attenuation = min(0, -1.2 - max(audio.true_peak(p) for pair in mixes for p in pair))
    for pair, path, row in zip(mixes, paths, report["sections"]):
        combined = np.concatenate([pair[0], np.zeros((SR, 2), "f"), pair[1]]) * audio.gain(attenuation)
        audio.save(path, combined, final=True)
        a, rate = sf.read(path, dtype="float32")
        assert rate == SR and sf.info(path).subtype == "PCM_24" and a.shape == (21 * SR, 2)
        levels = [round(audio.loudness(a[k*SR:(k+10)*SR]), 3) for k in (0, 11)]
        peak = audio.true_peak(a)
        assert peak <= -1 and np.ptp(levels) < .05
        row.update(path=str(path.relative_to(ROOT)), sha256=digest(path), levels_lufs=levels,
                   peak_dbtp=round(peak, 3))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), "utf8")
    print(REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    run(args.device, args.replace)
