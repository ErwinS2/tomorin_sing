"""Audit disagreements on cached legacy vocals without recalculating any separation.

Run python -m training.octave_audit. The script only prints diagnostic data.
Neither the pitch controls nor the scoring reference are changed.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

SR, HOP, NFFT, WINDOW = 16000, 160, 4096, 1280
SONGS = ("过火", "后来", "不要忘记我爱你")


def runs(mask):
    """Return half-open intervals in 10 ms frame coordinates."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def close(hz, ref, cents=50):
    """Zero denotes no estimate and cannot cast a vote."""
    factor = 2 ** (cents / 1200)
    return (ref > 0) & (hz >= ref / factor) & (hz <= ref * factor)


def octave_mask(praat, control, rms):
    voiced = (praat > 75) & (control > 0) & (rms > .05 * np.percentile(rms, 97))
    ratio = np.maximum(control, 1e-6) / np.maximum(praat, 1e-6)
    return voiced & (np.abs(np.abs(1200 * np.log2(ratio)) - 1200) < 80)


def spectrum(wave):
    """80 ms Hann magnitude, on the same 10 ms frame centers as the reference."""
    padded = np.pad(wave, WINDOW // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    bins = int(3000 * NFFT / SR) + 1
    out = np.empty(((len(wave) + HOP - 1) // HOP, bins), dtype="f")
    for start in range(0, len(out), 64):
        stop = min(start + 64, len(out))
        out[start:stop] = np.abs(np.fft.rfft(frames[start:stop] * np.hanning(WINDOW),
                                             n=NFFT, axis=-1)[:, :bins])
    return out


def harmonic_track(mid, side):
    """Independent spectral check. No pitch candidates from RMVPE, Praat or pYIN.

    Downweight stereo energy. Require a peak at the putative fundamental and
    at least three partials. This deliberately abstains on many real voices.
    """
    centered = np.maximum(mid - side, 0.)
    levels = maximum_filter1d(centered, 5, axis=1)
    candidates = np.arange(int(np.ceil(75 * NFFT / SR)), int(1050 * NFFT / SR) + 1)
    ceiling = centered.max(axis=1, keepdims=True)
    a = centered[:, candidates]
    peaks = (a > centered[:, candidates - 1]) & (a >= centered[:, candidates + 1])
    score = np.zeros_like(a)
    present = np.zeros_like(a, dtype=np.int8)
    for k in range(1, 7):
        bins = candidates * k
        valid = bins < centered.shape[1]
        amp = levels[:, bins[valid]]
        present[:, valid] += amp > ceiling * .05
        score[:, valid] += amp ** .6 / np.sqrt(k)
    score *= peaks & (a > .04 * ceiling) & (present >= 3)
    best = candidates[score.argmax(axis=1)] * SR / NFFT
    return np.where(score.max(axis=1) > 0, best, 0.)


def level_difference(mid, high, low):
    """Compare fundamental bands in dB. A missing low fundamental alone proves little."""
    peaks = maximum_filter1d(mid, 5, axis=1)
    def amp(hz):
        k = np.rint(hz * NFFT / SR).astype(int).clip(0, mid.shape[1] - 1)
        return np.maximum(1e-8, peaks[np.arange(len(hz)), k])
    return 20 * np.log10(amp(high) / amp(low))


def peaks(magnitudes):
    """Strongest resolved local peaks in median magnitude order, in Hz."""
    from scipy.signal import find_peaks
    level = np.median(magnitudes, axis=0)
    bins = find_peaks(level, height=level.max() * .05)[0]
    return [round(i * SR / NFFT) for i in bins[np.argsort(-level[bins])[:8]]]


def classify(high, low, delta_db, harmonic, mix, yin):
    """Give a *review priority* only. Never fix an octave on this evidence."""
    if len(high) < 12 or np.median(delta_db) < 18:
        return "未决"
    support = np.mean(close(harmonic, high))
    if support < .65 or np.mean(close(harmonic, low)) > .1:
        return "未决"
    if np.mean(close(yin, high)) >= .8:
        return "人声频谱与 pYIN 支持高音"
    if support >= .8 and np.mean(close(mix, high)) >= .8:
        return "两路频谱支持高音"
    return "未决"


def cached(item, row):
    """Read the verified original grid only, aborting on any cache miss."""
    from cover import stem_library
    from training.choose_mandarin import path_for
    from training.mandarin import MARGIN, WINDOW as seconds
    if row["source"] != item["sha256"] or row["title"] != item["title"]:
        raise ValueError("旧组记录与输入不匹配")
    folder = stem_library.HOME / row["source"] / stem_library.recipe()
    if not folder.is_dir() or row["separation"]["recipe"] != folder.name:
        raise ValueError("缓存缺失或分轨配方已改变")
    mix, vocal, _, state = stem_library.extract(
        path_for(item), row["start"] - MARGIN, seconds, False, "cpu", lambda *_: None,
        cache_only=True)
    if not state["hit"] or state["computed"]:
        raise ValueError("需要已有缓存")
    return mix, vocal, state["reused"]


def inspect(item, row, model):
    import librosa
    from cover import audio, voice
    from cover.guide_auto import enhance
    from training.mandarin import CORE, MARGIN
    from training.paired_check import praat

    mix, vocal, reused = cached(item, row)

    def down(wave):
        return audio.resample(wave, audio.SR, SR)

    def profile(stereo):
        mono = down(stereo.mean(axis=1))
        mid = spectrum(mono)
        side = spectrum(down((stereo[:, 0] - stereo[:, 1]) * .5))
        return mono, mid, side, harmonic_track(mid, side)

    def track(stereo):
        return voice.analyze(stereo, "cpu", row["pitch"], pitch_model=model)[1]

    src, mid, side, harmonic = profile(vocal[CORE])
    _, _, _, mixed = profile(mix[CORE])
    base = track(vocal)
    guide = enhance(vocal.copy(), base)
    pitch = base if np.array_equal(vocal, guide) else track(guide)
    ref = praat(src)
    control = pitch[MARGIN * 100:MARGIN * 100 + len(ref)]
    mask = octave_mask(ref, control, audio.rms10(src, SR))
    high, low = np.maximum(control, ref), np.minimum(control, ref)
    difference = level_difference(mid, high, low)
    yin = librosa.pyin(src, fmin=75., fmax=1050., sr=SR, frame_length=WINDOW, hop_length=HOP)[0]
    yin = np.nan_to_num(yin[:len(ref)])

    def votes(track, m):
        return f"{int((close(track, control) & m).sum())}/{int((close(track, ref) & m).sum())}"

    print(row["title"], "缓存块", reused, "冲突帧", int(mask.sum()),
          "RMVPE 较高", int((mask & (control > ref)).sum()),
          "符合 RMVPE/Praat 的帧数", "人声频谱", votes(harmonic, mask),
          "混音频谱", votes(mixed, mask), "pYIN", votes(yin, mask))
    print("原曲时间(s) | 帧 | RMVPE/Praat Hz | 高减低(dB) | 人声频谱 | 混音频谱 | pYIN | 提示")
    # Keep opposite directions separate even when there is no gap.
    spans = [tuple(pair) for direction in (control > ref, control < ref)
             for pair in runs(mask & direction)]
    for a, b in sorted(spans):
        m = np.zeros_like(mask)
        m[a:b] = True
        hz = f"{np.median(control[m]):.1f}/{np.median(ref[m]):.1f}"
        start = row["start"]
        flag = classify(high[m], low[m], difference[m], harmonic[m], mixed[m], yin[m])
        print(f"{start+a/100:.2f}–{start+b/100:.2f}", b-a, hz, f"{np.median(difference[m]):.1f}",
              votes(harmonic, m), votes(mixed, m), votes(yin, m), flag, sep=" | ")
    for a, b in sorted(spans):
        if b-a >= 12:
            print(f"{row['start']+a/100:.2f}s 人声中心峰值 Hz", peaks(mid[a:b]),
                  "侧声峰值 Hz", peaks(side[a:b]))
    return int(mask.sum())


def main():
    import torch
    from assets import verified
    from training.choose_mandarin import WORK, MANIFEST, read
    from vendor.rvc.rmvpe import RMVPE
    torch.set_num_threads(2)
    model = RMVPE(str(verified("rmvpe.pt")), False, device="cpu")
    historical = {r["title"]: r for r in read(WORK / "导唱交叉检查.json")}
    songs = {r["title"]: r for r in read(MANIFEST)}
    results = {r["title"]: r for r in read(WORK / "实测.json")}
    for key in SONGS:
        count = inspect(songs[key], results[key], model)
        if count != round(100 * historical[key]["octave_difference_s"]):
            raise ValueError("与上一轮复核口径不一致，请检查源文件和检测器设置")


if __name__ == "__main__":
    main()
