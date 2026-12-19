"""Estimate relative vowel levels from the locked Xiao Deng training split only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

from assets import ROOT, digest
from train import require_features

HOME = ROOT / "训练记录" / "新训163" / "特征"
OUT = ROOT / "cover" / "body_profile.json"


def build(home=HOME):
    require_features(home)
    inputs = sorted((home / "train").glob("*.npz"))
    if len(inputs) != 163:
        raise ValueError("使用已选定的 163 段训练集")
    corpus = hashlib.sha256()
    observations = []
    for item in inputs:
        corpus.update(bytes.fromhex(digest(item)))
        with np.load(item, allow_pickle=False) as data:
            hz = data["f0"]
            power = np.mean(data["audio"].reshape(len(hz), 400)**2, axis=1)
        smoothed = gaussian_filter1d(power, 3)
        voiced = (hz > 70) & (hz < 1000) & (power > .0064 * np.percentile(power,90))
        if voiced.sum() < 30:
            continue
        ref = np.percentile(smoothed[voiced],90)
        db = 10*np.log10((smoothed[voiced]+1e-12)/(ref+1e-12))
        observations.append((hz[voiced], db))
    bins = []
    for center in (220, 277, 349, 440, 554, 698):
        # Equal weight per clip, within a +/- 3 semitone window. A sustained
        # vowel in a single recording must not determine a whole register.
        levels = []
        for f0, db in observations:
            selected = db[np.abs(np.log2(f0/center)) <= .25]
            if len(selected) >= 8:
                levels.append(float(np.median(selected)))
        if len(levels) >= 8:
            bins.append(dict(hz=center, median_db=round(float(np.median(levels)),4), clips=len(levels)))
    if len(bins) < 4:
        raise ValueError("有效音区不足")
    return dict(version=1, corpus_sha256=corpus.hexdigest(), clips=len(observations),
                audit=digest(home/"audit.json"), bins=bins)


if __name__ == "__main__":
    result = build()
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result)
