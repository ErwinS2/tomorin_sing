"""CPU-only, paired long-note audit for the four inference variants of D."""
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from assets import ROOT, digest
from cover import audio
from training import harmonic_metrics as hm, silk_metrics as silk
from training.sep_experiment import pcm, read, record

BASE = ROOT / "训练记录" / "D版毛刺对照"
GUIDES = ROOT / "训练记录" / "饱满度实验" / "work"
MIN_FRAMES = 30  # 10 ms hop


def _long(mask):
    """Keep entire runs, never bridge a missing or pitch-mismatched frame."""
    transitions = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    spans = transitions.reshape(-1, 2)
    kept = np.zeros_like(mask)
    runs = []
    for left, right in spans:
        if right-left >= MIN_FRAMES:
            kept[left:right] = True
            runs.append(dict(offset_s=int(left)/100, duration_s=int(right-left)/100))
    return kept, runs


def _bands(y, hz, valid):
    """Recover actual peak-bin power before the gap-density correction.

    silk._periodic reports gap power multiplied by n_band/n_gap. Undo this
    factor in linear power before subtracting it from total HF. The remaining
    bins are the harmonic centers ±1 bin, including any noise in those bins.
    """
    wobble, noise, share = silk._periodic(y, hz, valid)
    peak = np.full(len(hz), -80.)
    bins = np.arange(810)
    freq = hz[valid, None] * bins / 6
    hf = (freq >= 4000) & (freq < 10000)
    gaps = hf & ((bins % 6 >= 2) & (bins % 6 <= 4))
    gap_power = 10**(noise[valid]/10) * gaps.sum(1)/hf.sum(1)
    peak[valid] = 10*np.log10(np.maximum(10**(share[valid]/10)-gap_power, 1e-8))
    return dict(hf_nonperiodic=noise, hf_share=share, hf_peak_share=peak,
                s=noise-share), wobble


def _seconds(mask):
    return int(mask.sum())/100


def analyze(guide, waves, step=5):
    """Use only common continuous voiced runs, and independent consonant masks."""
    # Recompute the earlier gain-compensated, A-anchored unvoiced check.
    original = hm.analyze(guide, waves, step)["analysis"]
    x = hm._mono(guide, 24)[hm.CORE]
    f0, rms = silk._pitch(x), audio.rms10(x)
    anchor = np.percentile(rms, 97)
    active = (f0 > 75) & (rms > .05*anchor)
    smooth = maximum_filter1d(f0, 5) < minimum_filter1d(f0, 5)*2**(1.5/12)
    stable = minimum_filter1d(active, 9) & smooth & (rms > .08*anchor)
    stable[:10] = stable[-10:] = False
    ref, _ = _long(stable)
    matched = ref.copy()
    bands, wobble, rows = {}, {}, {}
    for k in hm.KEYS:
        y = hm._mono(waves[k+"_dry"], 16)
        hz, amp = silk._pitch(y), audio.rms10(y)
        loud = amp > max(1e-4, .02*np.percentile(amp, 97))
        cents = 1200*np.log2(np.maximum(hz, 1)/np.maximum(f0, 1))-step*100
        if k == "A":
            baseline = cents
        valid = loud & (hz > 75) & (abs(cents) <= 60) & (abs(cents-baseline) <= 25)
        supported = minimum_filter1d(valid, 5)
        matched &= supported
        bands[k], wobble[k] = _bands(y, hz, valid)
        rows[k] = dict(dropout_s=_seconds(ref & ~loud), supported_s=_seconds(ref & supported))
        rows[k].update({name: v for name, v in original[k]["vs_A"].items()
                        if name.startswith("unvoiced_")})

    matched, runs = _long(matched)
    # A missing high band has no interpretable within-band ratio. Still
    # include it in total HF and peak power, so filtering cannot hide a loss.
    ratio_ok = matched & np.logical_and.reduce([b["hf_share"] > -70 for b in bands.values()])
    for k, row in rows.items():
        row["harmonic_wobble_p90_db"] = hm._stat(wobble[k], matched, 90)
        for name, values in bands[k].items():
            mask = ratio_ok if name == "s" else matched
            row[name+"_db"] = hm._stat(values, mask)
            row[name+"_delta_db"] = hm._stat(values-bands["A"][name], mask)
    return dict(reference_s=_seconds(ref), matched_s=_seconds(matched),
                s_matched_s=_seconds(ratio_ok), runs=runs, analysis=rows)


def _audio(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != hm.SR:
        raise ValueError(f"采样率应为 44.1 kHz，文件 {path}")
    return x


def song(base, i):
    receipt = base / "work" / str(i) / "metrics.json"
    row = read(receipt)
    guide = _audio(GUIDES / str(i) / "dry.wav")
    if pcm(guide) != row["stems"]["dry"] or row["duration"] != 16 or row["margin"] != 4:
        raise ValueError(f"导唱或选段变化，曲目 {i}")
    waves = {}
    for k in hm.KEYS:
        name = k+"_dry"
        path = base / "site" / "audio" / str(i) / (name+".wav")
        if digest(path) != row["checks"]["files"][name]["sha256"]:
            raise ValueError(f"试听文件和记录不一致，文件 {path}")
        waves[name] = _audio(path)
    step = row["settings"]["step"]
    return dict(title=row["title"], start=row["start"], step=step,
                metrics_sha256=digest(receipt), **analyze(guide, waves, step))


def review(base=BASE):
    songs = [song(base, i) for i in range(4)]
    mean = {}
    for k in hm.KEYS:
        mean[k] = {}
        for name in songs[0]["analysis"][k]:
            values = [s["analysis"][k][name] for s in songs]
            mean[k][name] = None if None in values else round(sum(values)/len(values), 4)
    return dict(reference="A", min_run_ms=10*MIN_FRAMES, songs=songs, mean=mean, method=[
        "每 10 毫秒取一帧。四版音高与导唱目标相差不超过 60 音分，与 A 相差不超过 25 音分，连续匹配至少 300 毫秒。",
        "4–10 kHz 高频。S 是估计的谐波间噪声与全高频之比。峰带是谐波中心及相邻频点，占全带能量，含峰带内的噪声。",
        "delta 为逐帧相对 A 的差值中位数。高频占比低于或等于 −70 dB 的帧仅排除在 S 之外。清辅音为另用导唱筛出的高频清音近似。",
        "mean 为四曲等权均值，任一曲数据不足则该项留空。请结合峰带、清辅音和掉音时长判断是否整体变暗。"
    ])


if __name__ == "__main__":
    output = BASE / "长音复核.json"
    record(output, **review())
    print(output)
