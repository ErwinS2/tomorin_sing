"""CPU-only frame localization tests with synthetic inputs."""
import numpy as np
import pytest

from training import p0_misses as m


def test_strata_use_all_reference_frames_and_do_not_double_count():
    flags = dict(near_input_edge=4, near_onset=6, edge_and_onset=3)
    r = dict(counts={"common": 10}, exposure={"common": flags})
    assert [b["common"] for b in m.strata(r).values()] == [3, 1, 3, 3]
    flags["edge_and_onset"] = 5
    with pytest.raises(ValueError):
        m.strata(r)


def test_partition_matches_reference_and_strict_floor():
    ref = np.array([True, True, True, True, False])
    d = np.array([200, 180, 75, 0, 180])
    e = np.array([200, 75, 220, 0, 0])
    groups = m.masks(ref, d, e)
    assert np.array_equal(sum(groups.values()), ref.astype(int))
    assert [np.flatnonzero(groups[k]).tolist() for k in ("common", "D_only", "E_only", "neither")] == [
        [0], [1], [2], [3]]
    old = dict(title="fixture", frames=4, common=1,
               D=dict(matched=1, off_pitch=1, missing=2),
               E=dict(matched=1, off_pitch=1, missing=2))
    pitch = dict(reference=np.full(len(ref), 200 / m.SHIFT), D=d, E=e)
    assert m.verify(old, ref, pitch, groups)["D_only"] == 1
    old["D"]["matched"] += 1
    with pytest.raises(ValueError, match="复算不符"):
        m.verify(old, ref, pitch, groups)


def test_runs_half_open_and_contiguous():
    assert m.runs(np.array([], dtype=bool)) == []
    assert m.runs(np.array([True, True, False, True, False, True])) == [[0, 2], [3, 4], [5, 6]]
    assert m.runs(np.array([True])) == [[0, 1]]


@pytest.mark.parametrize("freq", [83.5, 220., 427., 980.])
def test_difference_detector_independent_of_goal(freq):
    t = np.arange(640) / 16000.
    x = .05 * np.sin(2 * np.pi * freq * t)
    hz, trough, corr = m.waveform(x, freq)
    assert hz == pytest.approx(freq, rel=.003)
    assert trough < .03
    assert corr > .99
    other, _, outside = m.waveform(x, 1100.)
    assert hz == other and outside is None


def test_no_forced_pitch_for_silence_or_noise():
    assert m.waveform(np.zeros(640), 300.) == (0., 1., None)
    hz, trough, corr = m.waveform(np.random.default_rng(3).normal(size=640), 300.)
    assert hz == 0 and trough > .2 and abs(corr) < .2
    with pytest.raises(ValueError):
        m.waveform(np.zeros(639), 300.)


def test_input_reconstruction_rejects_unaccounted_changes():
    raw = np.zeros(100, dtype="f")
    raw[0] = 220.
    plan = dict(performance=dict(vibrato=1., expression=1., release=1., vibrato_frames=0,
                                 max_cents=0., tail_frames=0),
                rvc_semitones=5, vocal_post_semitones=0, f0_repair=[])
    assert np.allclose(m.model_input(raw, plan), raw * m.SHIFT)
    plan["f0_repair"].append(1)
    with pytest.raises(ValueError, match="规划摘要"):
        m.model_input(raw, plan)


def test_reject_changed_historical_counts():
    mismatch = dict(m.EXPECTED, D_only=90, E_only=32)
    with pytest.raises(ValueError, match="总数变化"):
        m.aggregate([dict(counts=mismatch)])

