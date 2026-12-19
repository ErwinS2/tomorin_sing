"""Synthetic checks for an offline review tool, not a pitch corrector."""
import numpy as np
import pytest

from training import octave_audit as audit


def test_disagreement_excludes_silence_detuned_and_non_octave():
    ref = np.array([200., 0, 200, 400, 200, 0, 400, 200])
    control = np.array([401., 400, 300, 201, 410, 0, 0, 430])
    rms = np.ones(8)
    rms[4] = .001
    flags = audit.octave_mask(ref, control, rms)
    assert flags.tolist() == [True, False, False, True, False, False, False, False]
    assert audit.runs(flags).tolist() == [[0, 1], [3, 4]]
    assert audit.runs(np.ones(3, dtype=bool)).tolist() == [[0, 3]]
    assert not audit.close(np.array([0]), np.array([0])).any()


def test_center_harmonics_independent_of_trackers():
    t = np.arange(8000) / audit.SR
    melody = sum(np.sin(2*np.pi*312.5*k*t) / k for k in range(1, 6))
    harmony = 1.5 * sum(np.sin(2*np.pi*390.625*k*t) / k for k in range(1, 5))
    mid = audit.spectrum(melody + harmony)
    side = audit.spectrum(harmony)
    selected = audit.harmonic_track(mid, side)
    assert np.all(audit.close(selected[6:-6], np.full(len(selected)-12, 312.5)))
    assert not audit.harmonic_track(side, side).any()
    hi = np.full(len(mid), 312.5)
    assert np.median(audit.level_difference(mid, hi, hi/2)) > 18


def test_short_conflict_missing_fundamental_and_no_evidence_are_inconclusive():
    hi = np.full(20, 400.)
    lo = hi / 2
    gaps = np.full(20, 26.)
    missing = np.zeros(20)
    confident = audit.classify(hi, lo, gaps, hi, hi, hi)
    assert "pYIN" in confident
    assert "两路频谱" in audit.classify(hi, lo, gaps, hi, hi, lo)
    assert audit.classify(hi, lo, gaps, lo, lo, hi) == "未决"
    assert audit.classify(hi, lo, gaps, missing, missing, missing) == "未决"
    assert audit.classify(hi, lo, gaps / 2, hi, hi, hi) == "未决"
    assert audit.classify(*(v[:11] for v in [hi, lo, gaps, hi, hi, hi])) == "未决"
    np.testing.assert_array_equal(hi, np.full(20, 400.))
    np.testing.assert_array_equal(lo, np.full(20, 200.))


def test_cached_only_never_loads_a_model_for_a_missing_block(monkeypatch, tmp_path):
    from training import choose_mandarin
    from cover import stem_library as lib
    monkeypatch.setattr(lib, "HOME", tmp_path)
    monkeypatch.setattr(choose_mandarin, "path_for", lambda _: tmp_path / "song.wav")
    monkeypatch.setattr(lib, "digest", lambda _: "abc")
    monkeypatch.setattr(lib.audio, "decode", lambda *_: np.ones((44100, 2), dtype="f"))
    assert not hasattr(lib.separate, "load")
    (tmp_path / "abc" / lib.recipe()).mkdir(parents=True)
    item = dict(title="sample", sha256="abc")
    row = dict(title="sample", source="abc", start=4, separation={"recipe":lib.recipe()})
    with pytest.raises(FileNotFoundError):
        audit.cached(item, row)
    assert not list(tmp_path.rglob("*.blk"))
