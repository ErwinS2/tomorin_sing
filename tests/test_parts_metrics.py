"""Small, deterministic fixtures with known tones, collisions and dropouts."""
import json

import numpy as np
import pytest

from training.parts_metrics import analyze


def tone(hz, *, sr=16000, seconds=1.5):
    t = np.arange(round(sr*seconds))/sr
    x = .18*np.sin(2*np.pi*hz*t)
    return np.stack([x,x],axis=1).astype("f")


@pytest.mark.parametrize("step", [5,-5,12,-12])
def test_low_tones_compare_both_pitch_directions_without_octave_fold(step):
    x = tone(68.7)
    target = tone(68.7*2**(step/12))
    target[:,1] *= -1
    x.setflags(write=False)
    r = analyze(x,x,.32*target,step,bass=x,sr=16000)
    json.dumps(r,allow_nan=False)
    assert r["reference_frames"] == r["contrast_frames"] >= 8
    assert r["old"]["target_match_35c_pct"] == 0.
    assert r["old"]["median_abs_cents"] is None
    assert r["old"]["original_to_target_db"] > 35
    assert r["new"]["target_match_35c_pct"] == 100.
    assert r["new"]["median_abs_cents"] < 1
    assert r["new"]["original_to_target_db"] < -35


def test_partial_residue_is_relative_to_new_tone_and_survives_global_gain():
    x = tone(90.)
    y = tone(90.*2**(5/12))
    r = analyze(x,.08*(y+.25*x),y+.10*x,5,sr=16000)
    assert r["reference"] == "source"
    assert r["old"]["original_to_target_db"] == pytest.approx(-12.04,abs=.15)
    assert r["new"]["original_to_target_db"] == pytest.approx(-20.,abs=.15)
    assert r["new"]["target_match_35c_pct"] == 100.


def test_missing_output_counts_as_miss_but_cannot_improve_leakage():
    x = tone(61.)
    blank = np.zeros_like(x)
    r = analyze(x,blank,tone(61.*2**(5/12)),5,sr=16000)
    assert r["old"]["target_match_35c_pct"] == 0.
    assert r["new"]["target_match_35c_pct"] == 100.
    assert r["contrast_frames"] == 0
    assert all(r[k]["original_to_target_db"] is None for k in ("old","new"))


@pytest.mark.parametrize("step", [0,1,-1])
def test_unresolved_frequency_bands_skip_contrast(step):
    x = tone(61.)
    y = tone(61.*2**(step/12))
    r = analyze(x,x,y,step,sr=16000)
    assert r["new"]["target_match_35c_pct"] == 100.
    assert r["contrast_frames"] == 0
    assert r["new"]["original_to_target_db"] is None


@pytest.mark.parametrize("direction",[1,-1])
def test_chord_tones_do_not_create_spurious_contrast(direction):
    x = tone(90.)
    chord = x+.7*tone(90.*2**(direction*5/12))
    r = analyze(chord,chord,tone(90.*2**(5/12)),5,bass=x,sr=16000)
    assert r["reference_frames"] >= 8 and r["contrast_frames"] == 0


def test_weak_bass_inconsistent_guide_empty_source_or_too_few_windows():
    x = tone(82.)
    blank = np.zeros_like(x)
    for ref,guide in ((x,.01*x), (x,tone(59.)), (blank,x), (blank,blank), (x[:6400],None)):
        r = analyze(ref,ref,ref,5,bass=guide,sr=16000)
        json.dumps(r,allow_nan=False)
        assert r["reference_frames"] == 0
        assert r["old"]["target_match_35c_pct"] is None
        assert r["new"]["median_abs_cents"] is None
    cut = tone(82.,sr=44100,seconds=.4)
    assert analyze(cut,cut,cut,0)["reference_frames"] == 0


def test_invalid_alignment_format_and_shift_are_rejected():
    x = tone(55.)
    for value in (x[:,0], x[1:], x.astype("i"), np.full_like(x,np.nan)):
        with pytest.raises(ValueError):
            analyze(x,x,x,5,bass=value,sr=16000)
    for step in (np.inf,np.nan,13):
        with pytest.raises(ValueError):
            analyze(x,x,x,step,sr=16000)
