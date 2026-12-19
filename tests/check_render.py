"""Measure the actual output of one run, including pitch agreement with the source."""
import sys
from pathlib import Path
import os
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1]/".cache"/"numba"))
import numpy as np
import soundfile as sf
import torch
from cover import audio
from cover.pitch import note_metrics as high_notes
from assets import ROOT, digest, verified
from vendor.rvc.rmvpe import RMVPE


def measure(folder, original, model):
    info = json.loads((folder/"处理记录.json").read_text("utf8"))
    # Repeat the render's original decode. A forced -t on a full AAC stream
    # may drop samples from its last packet, invalidating a lossless sum check.
    duration = None if info.get("full_song") else info["duration_seconds"]
    if info["quality"] == "guide":
        backing_path = original.parent / info["backing_input"]
        assert digest(original) == info["input_sha256"]
        assert digest(backing_path) == info["backing_sha256"]
        guide, source_backing = audio.decode_guide(original, backing_path, info["offset_seconds"],
                                                  duration)
        song = guide + source_backing
    elif info.get("separation_cache"):
        start = info["separation_cache"]["start_frame"]
        song = audio.decode(original, 0, None)[start:start+info["samples_per_channel"]]
    else:
        song = audio.decode(original, info["offset_seconds"], duration)
    assert len(song) == info.get("samples_per_channel", len(song))
    def read(name):
        data, sr = sf.read(next(folder.glob(name)), dtype="float32", always_2d=True)
        assert sr == audio.SR and len(data) == len(song) and np.isfinite(data).all(), name
        return data
    vocals, instrumental = read("01*.wav"), read("02*.wav")
    if info["quality"] == "guide":
        np.testing.assert_array_equal(vocals, guide)
        np.testing.assert_array_equal(instrumental, source_backing)
    split_error = float(np.max(np.abs(song-(vocals+instrumental))))
    assert split_error < 1e-6
    lead = read("03*.wav") if info["lead_only"] else vocals
    if info["lead_only"]:
        assert np.max(np.abs(vocals-lead-read("04*.wav"))) < 1e-6
    backing = read("07*.wav") if list(folder.glob("07*.wav")) else instrumental
    wet = read("06*.wav")
    mix = read("成品*.wav")
    assert sf.info(next(folder.glob("成品*.wav"))).subtype == "PCM_24"
    assert np.max(np.abs((backing+wet)*audio.gain(info["mix_gain_db"])-mix)) < 1e-4
    peak = audio.true_peak(mix)
    assert peak < -1
    dry = read("05*.wav")
    def profile(stereo):
        x = audio.resample(stereo.mean(axis=1), audio.SR, 16000)
        x *= .88 / np.max(np.abs(x))
        envelope = audio.rms10(x, 16000)
        x = audio.fit(x, len(envelope)*160)
        padded = np.pad(x, 16000, mode="reflect")
        f0 = np.zeros_like(envelope)
        for a in range(0, len(f0), 1800):
            b = min(len(f0), a+1800)
            f0[a:b] = model.infer_from_audio(padded[160*a:160*(b+200)])[100:100+b-a]
        return f0, envelope
    a, ea = profile(lead)
    b, eb = profile(dry)
    mask = (a>0) & (b>0) & (ea>.05*np.percentile(ea, 97))
    err = 1200*np.log2(b[mask]/a[mask])-100*info["voice_semitones"]
    assert len(err) > 0
    # A male original may only cross G4 for a few seconds. Also test the
    # upper tenth of the source melody, using the same gate for every model.
    sung = (a > 54) & (a < 1050) & (ea > .05*np.percentile(ea, 97))
    p90 = round(float(np.percentile(a[sung], 90)), 2) if sung.any() else None
    print(folder.name, json.dumps({
        "high_notes": high_notes(a, b, ea, info["voice_semitones"]),
        "target_c5": high_notes(a, b, ea, info["voice_semitones"],
                                threshold=440*2**((3-info["voice_semitones"])/12)),
        "upper_decile": high_notes(a, b, ea, info["voice_semitones"], threshold=p90)
                        if p90 is not None else None,
        "sample_count":len(mix), "split_max_error":split_error,
        "peak_dbtp_4x":round(float(peak), 3), "median_abs_cents":round(float(np.median(np.abs(err))),2),
        "over_50_cents_pct":round(float(np.mean(np.abs(err)>50))*100,2),
        "common_voiced_seconds":len(err)/100, "envelope_correlation":round(float(np.corrcoef(ea, eb)[0,1]),4)
    }, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.inference_mode():
        net = RMVPE(str(verified("rmvpe.pt")), False, device="cuda" if torch.cuda.is_available() else "cpu")
        for folder in sys.argv[1:]:
            path = Path(folder)
            filename = json.loads((path/"处理记录.json").read_text("utf8"))["input"]
            original = ROOT/"输入"/filename
            if not original.is_file():
                original = ROOT/"输入"/"华语对照"/filename
            measure(path, original, net)
