import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

import assets
from train import require_features
from training.engine import _batch, _spectrum, _signature, FFT, HOP
from training.prepare import validate_regions, spans, periodicity, assess


def test_regions_are_independent():
    with pytest.raises(ValueError):
        validate_regions([(2, 7), (5, 12)])
    regions = [(0., 12.), (13., 16.5)]
    validate_regions(regions)
    pieces = list(spans(np.ones(1650), regions))
    assert all(120 <= b-a <= 430 for a, b in pieces)
    assert all(b <= c for (_, b), (c, _) in zip(pieces, pieces[1:]))
    assert sum(b-a for a, b in pieces) == 1550


def test_quality_filter_rejects_stereo_bleed_and_silence():
    pitch = np.full(200, 622., dtype="f")
    x = np.sin(np.arange(32000)*2*np.pi*622/16000).astype("f")
    corr = periodicity(x, pitch)
    levels = np.full(200, .2, dtype="f")
    clean = assess(pitch, levels, levels*.02, corr, .01, -12)
    assert not clean["flags"] and clean["c5_s"] == 2
    assert "立体声残留较强" in assess(pitch, levels, levels, corr, .01, -12)["flags"]
    assert "有效歌声少" in assess(pitch*0, levels, levels*.02, corr, .01, -12)["flags"]


def test_octave_errors_above_gate_count_towards_jump_rejection():
    pitch = np.full(250, 590., dtype="f")
    pitch[40:46:2] = 1180
    level = np.ones_like(pitch)
    row = assess(pitch, level, level*.01, level, .04, -12)
    assert row["jumps"] == 6 and row["above_1000_s"] == .03
    assert "音高跳变" in row["flags"]
    assert row["voiced_s"] == 2.47
    level[40:46] = 0
    row = assess(pitch, level, level*.01, np.ones_like(pitch), .04, -12)
    assert row["jumps"] == 0 and not row["flags"]


def make_features(root: Path):
    path = root/"train"/"001.npz"
    path.parent.mkdir()
    frames = 200
    rng = np.random.default_rng(18)
    np.savez(path, audio=rng.normal(0, .02, frames*HOP).astype("f"),
             f0=np.full(frames, 210., dtype="f"),
             phone=np.repeat(rng.normal(size=(frames//2, 768)).astype("f"), 2, axis=0))
    report = root/"audit.json"
    report.write_text(json.dumps([{"split":"train","fragments":[{"clip":path.name}]}]),"utf8")
    (root/"READY").write_text(assets.digest(report), "ascii")
    return path


def test_features_timing_and_index(tmp_path):
    path = make_features(tmp_path)
    require_features(tmp_path)
    sig = _signature([path])
    wave, pitch, phone, *_ = _batch([path], torch.device("cpu"), random.Random(1))
    assert _spectrum(wave, torch.hann_window(FFT)).shape == (1, 1025, 200)
    assert pitch.shape == (1, 200) and phone.shape == (1, 200, 768)
    # Load FAISS in a clean process, just as the desktop renderer does.
    probe = """
import numpy as np
from pathlib import Path
import sys
from cover.voice import Retrieval
from train import index_features
folder = Path(sys.argv[1])
index_features(folder, folder)
index = Retrieval(folder/"voice.index")
assert index.idx.ntotal == 100
with np.load(folder/"train"/"001.npz", allow_pickle=False) as z:
    assert np.array_equal(index.vectors, z["phone"][::2])
"""
    p = subprocess.run([sys.executable, "-B", "-c", probe, str(tmp_path)], cwd=assets.ROOT,
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    assert p.returncode == 0, p.stderr
    path.write_bytes(b"xx")
    assert _signature([path]) != sig
    (tmp_path/"audit.json").write_text("[]","utf8")
    with pytest.raises(ValueError, match="不完整"):
        require_features(tmp_path)


def test_missing_local_weights_never_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="自训"):
        assets.local_voice()
