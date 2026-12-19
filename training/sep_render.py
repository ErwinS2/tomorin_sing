"""Render and verify two three-way separator trials with one frozen RVC chain.

python -m training.sep_render [--song 0|1] [--audit]
Inputs include context on both sides. Only the requested core is published.
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from assets import ROOT, digest, local_voice, published_voice
from cover import audio, voice
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin as m, thermal
from training.longrun import atomic
from training.paired_check import praat
from training.verify_ballads import read, require


HOME = ROOT / "训练记录" / "分离三方案"
TITLES = ("可惜没如果", "说好的幸福呢")
SR, STEP, ROOM, PRESET = audio.SR, 5, .08, "tuned163"
INPUTS = ("song", "A", "C", "lead", "B")
STEMS = ("vocals", "dry", "mix")
MATCHED = ["orig"] + [f"{k}_{stage}" for k in "ABC" for stage in STEMS]
RESIDUALS = ["harmony", "reverb"]
FILES = MATCHED + RESIDUALS


def load_wav(path, frames, subtype):
    with sf.SoundFile(path) as f:
        require((f.format, f.subtype, f.channels, f.samplerate, f.frames)
                == ("WAV", subtype, 2, SR, frames), f"{path} 的格式或长度不符")
        x = f.read(dtype="float32", always_2d=True)
    require(np.isfinite(x).all() and np.max(np.abs(x)) > 1e-5, f"{path} 含无效采样或静音")
    return x


def analyze_stems(inputs, core):
    """Describe raw changes. No isolated ground truth exists for either mix."""
    highpass = signal.butter(4, (5000, 12000), btype="bandpass", fs=SR, output="sos")
    levels, energy, mono, voiced_mask = {}, {}, {}, {}
    hop = SR // 100
    for name in ("A", "C", "lead", "B"):
        x = inputs[name][core]
        high = signal.sosfilt(highpass, inputs[name], axis=0)[core]
        y = mono[name] = audio.resample(x.mean(axis=1), SR, 16000)
        f0, rms = praat(y), audio.rms10(y, 16000)
        voiced = (f0 > 75) & (rms > .05 * np.percentile(rms, 97))
        voiced_mask[name] = voiced
        n = len(x) // hop
        energy[name] = np.mean(x[:n*hop].reshape(n, hop, 2)**2, axis=(1, 2), dtype="float64")
        levels[name] = dict(
            lufs=audio.loudness(x), voiced_seconds=int(voiced.sum()) / 100,
            highband_vs_full_db=float(10*np.log10((np.mean(high**2)+1e-20) /
                                                   (np.mean(energy[name])+1e-20))))

    changes = {}
    for src, dst in (("A", "C"), ("C", "lead"), ("lead", "B"), ("C", "B")):
        a, b = mono[src], mono[dst]
        mid = len(a) - 1
        corr = signal.correlate(b, a, method="fft")[mid-1600:mid+1601]
        lag = int(np.argmax(corr)) - 1600
        require(abs(lag) < 160, f"{src} 到 {dst} 的人声对齐偏移超过 10 毫秒")
        # Compare relative dynamics after compensating each stem's overall loudness.
        delta = levels[dst]["lufs"] - levels[src]["lufs"]
        first, second = energy[src], energy[dst] * audio.gain(-delta)**2
        active = first > np.percentile(first, 97) * .05**2
        drop = active & (second < first * audio.gain(-6)**2)
        # Point listeners to non-overlapping quarter seconds of audible change.
        kernel = np.ones(25)
        before = np.convolve(first, kernel, mode="valid")
        after = np.convolve(second, kernel, mode="valid")
        db = 10*np.log10((after + 1e-16) / (before + 1e-16))
        db[np.convolve(active.astype(float), kernel, mode="valid") < 20] = np.inf
        spots = []
        for _ in range(3):
            i = int(np.argmin(db))
            if db[i] > -3:
                break
            spots.append(dict(offset_s=i / 100, duration_s=.25, change_db=round(float(db[i]), 2)))
            db[max(0, i-99):i+100] = np.inf
        source = inputs[src][core].astype("float64")
        diff = source - inputs[dst][core]
        relative = 10*np.log10((np.mean(diff**2)+1e-20) / np.mean(source**2))
        changes[src+"->"+dst] = dict(
            difference_relative_to_input_db=float(relative),
            pitch_no_longer_detected_s=int((voiced_mask[src] & ~voiced_mask[dst]).sum())/100,
            pitch_newly_detected_s=int((~voiced_mask[src] & voiced_mask[dst]).sum())/100,
            lag_ms=lag / 16, change_lu=delta, active_s=int(active.sum()) / 100,
            attenuated_over_6db_s=int(drop.sum()) / 100, review=spots)
    return dict(levels=levels, changes=changes,
                note="以上为未淡化的原始选段，差值电平是双声道差值相对前级的 RMS 分贝数。"
                     "5 到 12 kHz 相对全频的能量和 Praat 有音高时长仅作描述。"
                     "等响后，前级能量高于其第 97 百分位的 −26 dB 的 10 ms 帧计为活跃。"
                     "记录后级衰减超过 6 dB 的累计时长，另标出衰减明显的 250 ms 窗口，时间从试听开头计算。"
                     "差异可能来自和声、混响、乐器或主唱，无法据此判定损伤。")


def render(session, loaded, inputs, core, profile):
    waves = dict(orig=inputs["song"][core].copy(),
                 harmony=inputs["C"][core] - inputs["lead"][core],
                 reverb=inputs["lead"][core] - inputs["B"][core])
    guides = {}
    for key in "ABC":
        m.yield_to_studio()
        thermal.pause_if_hot(block=True)
        guide = inputs[key]
        # Do not return the removed lead reverb to the backing.
        backing = inputs["song"] - inputs["lead" if key == "B" else key]
        x, f0, cuts, plan = session.analyze(guide, STEP)
        stats = guides[key] = {}
        corrected = enhance(guide.copy(), f0, report=stats)
        if not np.array_equal(corrected, guide):
            x, f0, cuts, plan = session.analyze(corrected, STEP)
        if key == "A":
            shared_cuts = cuts
        require(shared_cuts[-1] == len(f0) and plan["rvc_semitones"] == STEP
                and plan["backing_semitones"] == STEP and not plan["vocal_post_semitones"],
                "三路 RVC 的推理长度或音高配置不符")
        # Keep chunk boundaries and seeded latent draws aligned across all guides.
        y = voice.convert(x, f0, shared_cuts, dict(plan, **profile), "cuda", m.RATE,
                          len(guide), lambda *_: None, loaded=loaded)
        dry = compress_vocal(lift_voice(audio.ride_voice(corrected, y), f0, enabled=True))
        mix = audio.shift_stereo(backing, STEP) + audio.room(dry, ROOM)
        waves[key+"_vocals"] = guide[core].copy()
        waves[key+"_dry"] = np.column_stack((dry[core], dry[core]))
        waves[key+"_mix"] = mix[core].copy()
        print(f"{key} 已转换", flush=True)
    return waves, guides, shared_cuts


def match(waves):
    """As in mandarin.match_loudness, but do not turn up the removed components."""
    ramp = np.sin(np.linspace(0, np.pi/2, round(.075*SR)))[:, None]**2
    for x in waves.values():
        x[:len(ramp)] *= ramp
        x[-len(ramp):] *= ramp[::-1]
    gains = {name: -16 - audio.loudness(waves[name]) for name in MATCHED}
    gains.update(dict.fromkeys(RESIDUALS, gains["C_vocals"]))
    for name, x in waves.items():
        x *= np.float32(audio.gain(gains[name]))
    trim = min(0., -1.2 - max(float(audio.true_peak(x)) for x in waves.values()))
    for x in waves.values():
        x *= np.float32(audio.gain(trim))
    return -16 + trim, {k: gain+trim for k, gain in gains.items()}


def verify(folder, frames, target, gains):
    files = {}
    require(all(gains[k] == gains["C_vocals"] for k in RESIDUALS),
            "差分与七模型人声的增益不同")
    # C, the two residuals and B (at the same gain) must null after export.
    null = np.zeros((frames, 2), dtype="float64")
    b_gain = audio.gain(gains["C_vocals"] - gains["B_vocals"])
    weights = {"C_vocals": 1., "harmony": -1., "reverb": -1., "B_vocals": -b_gain}
    for name in FILES:
        path = folder / (name + ".wav")
        x = load_wav(path, frames, "PCM_24")
        level, peak = audio.loudness(x), float(audio.true_peak(x))
        # Difference tracks keep the original gain. No LUFS block may survive
        # the absolute gate when the lead model made almost no change.
        below_gate = name in RESIDUALS and np.isneginf(level) and peak < -48
        require((np.isfinite(level) or below_gate) and peak < -1, f"{name} 响度或真峰值异常")
        if name in MATCHED:
            require(abs(level - target) < .025, f"{name} 响度不符")
        if name in weights:
            null += weights[name] * x
        files[name] = dict(sha256=digest(path), lufs=None if below_gate else level, dbtp=peak)
    levels = [files[name]["lufs"] for name in MATCHED]
    spread = max(levels) - min(levels)
    require(spread < .025, "试听响度差超过 0.025 LU")
    require(len({v["sha256"] for v in files.values()}) == len(FILES), "试听文件内容重复")
    error = float(np.max(np.abs(null)))
    require(error < 2e-6 * max(1., b_gain), "导出的两条差分和主唱未能按原增益重建七模型人声")
    return dict(files=files, spread_lu=spread, peak_dbtp=max(v["dbtp"] for v in files.values()),
                residual_reconstruction_max_abs=error)


def run(songs, audit=False):
    model, index = local_voice(PRESET)
    epoch, scale = published_voice(PRESET)
    profile = dict(noise_scale=scale, phrasing=False, synthesis_seed=2026)
    settings = dict(preset=PRESET, epoch=epoch, profile=profile, pitch=STEP, rate=m.RATE,
                    room=ROOM, model=digest(model), index=digest(index),
                    subtracted_from_mix={"A": "A", "B": "lead", "C": "C"})
    if not audit:
        torch.set_num_threads(4)
        os.environ["RVC_THERMAL_GUARD"] = "1"
        m.yield_to_studio()
        session = m.Session(bundle=({PRESET: (model, index)}, {PRESET: settings}))
        loaded = voice.load_voice(model, index, "cuda", m.RATE)
    for song in songs:
        work = HOME / "work" / str(song)
        out = HOME / "site" / "audio" / str(song)
        meta = read(work / "meta.json")
        frames, pad = (round(meta[k] * SR) for k in ("duration", "margin"))
        require(meta["title"] == TITLES[song] and frames >= SR and pad >= 0, "曲名或选段不符")
        print(meta["title"], flush=True)
        core = slice(pad, pad+frames)
        paths = {k: work / (k + ".wav") for k in INPUTS}
        row = dict(meta=meta, settings=settings, sources={k: digest(p) for k, p in paths.items()})
        receipt = work / "metrics.json"
        if audit:
            saved = read(receipt)
            require(all(saved[k] == v for k, v in row.items()), "源音频或配置已改变")
            checks = verify(out, frames, saved["target_lufs"], saved["gain_db"])
            require(checks == saved["checks"], "试听文件与生成记录不符")
        else:
            inputs = {k: load_wav(p, frames+2*pad, "FLOAT") for k, p in paths.items()}
            waves, guides, cuts = render(session, loaded, inputs, core, profile)
            target, gains = match(waves)
            row.update(guide=guides, cuts_10ms=cuts, analysis=analyze_stems(inputs, core),
                       target_lufs=target, gain_db=gains)
            out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=work) as tmp:
                stage = Path(tmp)
                for name in FILES:
                    audio.save(stage / (name + ".wav"), waves[name], final=True)
                checks = row["checks"] = verify(stage, frames, row["target_lufs"], gains)
                for path in stage.glob("*.wav"):
                    path.replace(out / path.name)
            atomic(receipt, row)
        print(f"通过 {len(FILES)} 轨验收，响度极差 {checks['spread_lu']:.6f} LU，"
              f"最高真峰值 {checks['peak_dbtp']:.3f} dBTP", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="三方案人声分离对照")
    parser.add_argument("--song", type=int, choices=(0, 1))
    parser.add_argument("--audit", action="store_true", help="仅复核源文件、参数与发布音频")
    args = parser.parse_args()
    run((0, 1) if args.song is None else (args.song,), args.audit)
