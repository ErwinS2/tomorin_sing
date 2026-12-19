"""Offline benchmark of the current Ugamii pipeline on matched original stems.

Place aligned 15–20 s stereo vocals.wav and backing.wav pairs in
.cache/bench/data/<song>/. Use original multitracks only. Run
python -B tests/benchmark_separation.py to write .cache/bench/ugamii.json.
The optional --smoke SONG checks seconds 65–85 without computing scores.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / ".cache" / "bench"
sys.path.insert(0, str(ROOT))
os.environ["NUMBA_CACHE_DIR"] = str(BENCH / "numba")

import numpy as np
import soundfile as sf

from assets import digest
from cover.audio import SR
from cover import full_separation


def read_references(folder):
    stems = {}
    hashes = {}
    for name in ("vocals", "backing"):
        path = folder / (name + ".wav")
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if (rate != SR or audio.shape[1] != 2 or not 15 * SR <= len(audio) <= 20 * SR
                or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-6):
            raise ValueError(f"Expected 15–20 s of non-silent finite {SR} Hz stereo in {path}")
        stems[name] = audio
        hashes[path.name] = digest(path)
    if stems["vocals"].shape != stems["backing"].shape:
        raise ValueError(f"Reference lengths differ for {folder}")
    return stems, hashes


def scores(reference, estimate):
    """Whole-clip stereo waveform SDR and SI-SDR, both calculated in float64."""
    ref, est = reference.astype("float64"), estimate.astype("float64")

    def db(signal, noise):
        power, error = np.square(signal).sum(), np.square(noise).sum()
        if power == 0 or error == 0:
            raise ValueError("Cannot report finite dB for zero signal or error energy")
        return float(10 * np.log10(power / error))

    sdr = db(ref, est - ref)
    ref -= ref.mean(axis=0)
    est -= est.mean(axis=0)
    target = ref * ((ref * est).sum() / np.square(ref).sum())
    return {"sdr_db": sdr, "si_sdr_db": db(target, est - target)}


def benchmark():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--source", help="Data source, excerpt time range and preparation notes")
    args = parser.parse_args()

    def run(path, start=0, duration=None):
        t0 = perf_counter()
        mix, vocals, _, _, _ = full_separation.extract(
            path, start, duration, False, args.device, lambda *_: None,
            dereverb=False, cache=False)
        return mix, vocals, perf_counter()-t0

    if args.smoke:
        _, pred, elapsed = run(args.smoke, 65, 20)
        print("Output", pred.shape, "peak", float(np.max(np.abs(pred))), "seconds", elapsed)
        return

    songs = {}
    report = dict(device=args.device, sample_rate=SR, source=args.source, songs=songs,
                  recipe=full_separation.recipe(False, False, args.device),
                  models=full_separation.separators(False, False),
                  seconds="Cold startup, hash verification, inference and blend")
    for folder in sorted((BENCH / "data").iterdir()):
        if not folder.is_dir():
            continue
        ref, hashes = read_references(folder)
        mix = ref["vocals"] + ref["backing"]
        with TemporaryDirectory(dir=BENCH) as tmp:
            path = Path(tmp)/"mix.wav"
            sf.write(path, mix, SR, subtype="FLOAT")
            decoded, vocal, elapsed = run(path)
        if not np.array_equal(decoded, mix):
            raise ValueError(f"Benchmark input PCM changed for {folder.name}")
        songs[folder.name] = dict(reference_sha256=hashes, seconds=elapsed,
                                  vocals=scores(ref["vocals"], vocal),
                                  backing=scores(ref["backing"], mix-vocal))
    if not songs:
        raise ValueError(f"No reference pairs in {BENCH / 'data'}")
    report["mean_per_song"] = {
        stem: {key: float(np.mean([row[stem][key] for row in songs.values()]))
               for key in ("sdr_db", "si_sdr_db")}
        for stem in ("vocals", "backing")
    }
    (BENCH / "ugamii.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf8")
    print(json.dumps(report["mean_per_song"], indent=2))


if __name__ == "__main__":
    benchmark()
