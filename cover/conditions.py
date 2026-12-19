"""Frame-aligned inputs for the optional RVC acoustic conditioning branch."""

import numpy as np


def acoustic_features(audio: np.ndarray, sr: int, f0: np.ndarray) -> np.ndarray:
    """Return [octaves above 220 Hz, voiced, relative log RMS] every 10 ms.

    Pass the complete mono training clip or inference guide and the actual F0
    supplied to the decoder (after any pitch shift). Slice the returned array
    afterwards so overlapping windows see identical energy conditions.
    """
    wave = np.asarray(audio, dtype=np.float32)
    pitch = np.asarray(f0, dtype=np.float64)
    if not isinstance(sr, (int, np.integer)) or sr not in (16000, 40000):
        raise ValueError("声学条件仅支持 16 kHz 导唱或 40 kHz 训练音频")
    hop = sr // 100
    if pitch.ndim != 1 or not pitch.size or wave.shape != (pitch.size * hop,):
        raise ValueError("单声道音频与每 10 毫秒一帧的基频长度不符")
    if not np.isfinite(wave).all() or not np.isfinite(pitch).all() or (pitch < 0).any():
        raise ValueError("音频或基频包含无效值")

    result = np.zeros((pitch.size, 3), dtype=np.float32)
    voiced = pitch > 0
    result[voiced, 0] = np.log2(pitch[voiced]) - np.log2(220.)
    result[:, 1] = voiced

    # A centered 510 ms reference adapts to gain differences between the
    # peak-normalized training clips and the full guide. Symmetric padding
    # avoids treating the ends of short clips as silence.
    frames = wave.reshape(-1, hop)
    power = np.einsum("ij,ij->i", frames, frames, dtype=np.float64) / hop
    reference = np.convolve(np.pad(power, 25, mode="symmetric"), np.ones(51), "valid") / 51
    # Floor the reference at -40 dBFS so quiet bleed cannot normalize itself
    # to a sung note. One feature unit is 20 dB and silence maps to -2.
    ratio = power / np.maximum(reference, .01**2)
    result[:, 2] = .5 * np.log10(np.clip(ratio, 1e-4, 100.))
    return result
