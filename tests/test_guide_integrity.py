"""CPU-only regression tests for the automatic guide check."""
import json

import numpy as np
import pytest

from cover.audio import SR
from cover.guide_integrity import recover


def tone(seconds=2, hz=213, balance=1.):
    t = np.arange(seconds*SR)/SR
    mono = .2*np.sin(2*np.pi*hz*t+.33)
    return np.column_stack((mono, balance*mono)).astype("f")


@pytest.mark.parametrize("kind", ["healthy", "short_gap", "silence", "noise", "anti_phase_lead"])
def test_healthy_guide_bypasses_retry_without_copying(kind):
    lead = tone(balance=-1 if kind == "anti_phase_lead" else .8)
    dry = tone()*.6
    if kind == "short_gap":
        dry[SR:SR+SR//6] = 0
    elif kind == "silence":
        lead[:] = dry[:] = 0
    elif kind == "noise":
        lead[:] = np.random.default_rng(34).normal(0, .08, lead.shape)
        dry[:] = 0
    expected = dry.copy()
    out, log = recover(lead, dry, retry=lambda _: pytest.fail("unnecessary retry"))
    assert out is dry
    np.testing.assert_array_equal(out, expected)
    assert not log["changed"] and log["choice"] == "original"
    assert log["regions"] == log["retries"] == []
    assert log["raw"] == log["final"]
    json.dumps(log, allow_nan=False)


def test_phase_cancellation_retries_only_the_intact_channel_and_protects_inputs():
    lead = tone(balance=-1)
    dry = lead.copy()
    expected = tone()

    def retry(stereo):
        np.testing.assert_array_equal(stereo, expected)
        stereo *= .85
        return stereo

    out, log = recover(lead, dry, retry=retry)
    assert log["choice"] == "single_channel_dereverb"
    assert len(log["retries"]) == 1 and log["retries"][0]["channel"] == 0
    assert log["lead"]["voiced_s"] == log["raw"]["voiced_s"] == 0
    assert log["final"]["voiced_s"] > 1.9
    np.testing.assert_array_equal(out, expected*.85)
    np.testing.assert_array_equal(lead, tone(balance=-1))
    np.testing.assert_array_equal(dry, lead)
    json.dumps(log, allow_nan=False)


def test_prioritize_voiced_side_over_louder_noise_when_dry_has_lost_periodicity():
    lead = tone()
    rng = np.random.default_rng(1)
    lead[:, 0] = rng.normal(0, .25, len(lead))
    dry = rng.normal(0, .18, lead.shape).astype("f")
    out, log = recover(lead, dry)
    assert log["choice"] == "single_channel_lead"
    assert log["regions"][0]["channel"] == 1
    np.testing.assert_array_equal(out[SR//2:-SR//2], tone()[SR//2:-SR//2])


def test_local_dropouts_retry_once_and_accept_only_the_good_region():
    lead = tone(5, balance=.5)
    dry = lead*.7
    dry[SR:2*SR] = dry[3*SR:4*SR] = 0.
    original = dry.copy()

    def retry(stereo):
        stereo[3*SR:4*SR] = 0.
        return stereo*.9

    out, log = recover(lead, dry, retry=retry)
    assert log["choice"] == "mixed" and len(log["retries"]) == 1
    assert [r["choice"] for r in log["regions"]] == [
        "single_channel_dereverb", "single_channel_lead"]
    assert out.dtype == dry.dtype and out.shape == dry.shape
    np.testing.assert_array_equal(dry, original)
    expected = tone(5)
    np.testing.assert_array_equal(out[SR:2*SR], expected[SR:2*SR]*.9)
    np.testing.assert_array_equal(out[3*SR:4*SR], expected[3*SR:4*SR])
    # Both joins are continuous and regions outside the narrow margins untouched.
    assert np.abs(np.diff(out, axis=0)).max() < .01
    for offset in (0, 2*SR, 4*SR):
        sel = slice(offset+SR//5, offset+4*SR//5)
        np.testing.assert_array_equal(out[sel], dry[sel])
    json.dumps(log, allow_nan=False)


@pytest.mark.parametrize("failure", ["silent", "wrong_pitch", "nan", "truncated", "file_error"])
def test_unusable_retry_falls_back_to_pre_dereverb_voice(failure):
    lead = tone(balance=.8)

    def retry(x):
        if failure == "file_error":
            raise OSError("unavailable")
        return {"nan": x*np.nan, "truncated": x[:-1], "silent": x*0,
                "wrong_pitch": tone(hz=373)}[failure]

    out, log = recover(lead, np.zeros_like(lead), retry=retry)
    assert log["choice"] == "single_channel_lead"
    np.testing.assert_array_equal(out, tone())
    json.dumps(log, allow_nan=False)


def test_retry_must_not_mask_thermal_stop():
    def retry(x):
        raise RuntimeError("thermal guard")
    with pytest.raises(RuntimeError, match="thermal guard"):
        recover(tone(), tone()*0, retry=retry)


def test_separate_phrases_on_opposite_sides_each_keep_the_active_voice():
    lead = tone(5)
    lead[2*SR:, 0] = 0
    lead[:3*SR, 1] = 0
    out, log = recover(lead, lead*0, retry=lambda x: x)
    assert [e["channel"] for e in log["retries"]] == [0, 1]
    np.testing.assert_array_equal(out, np.repeat(lead.sum(axis=1, keepdims=True), 2, axis=1))


def test_a_largely_good_retry_with_another_sustained_dropout_is_rejected():
    def retry(x):
        x[SR:SR+SR//2] = 0
        return x
    out, log = recover(tone(), tone()*0, retry=retry)
    assert log["regions"][0]["retry_support"] > .65
    assert log["choice"] == "single_channel_lead"
    np.testing.assert_array_equal(out, tone())


@pytest.mark.parametrize("kind", ["room_decay", "new_pitch", "phase_cancel", "same_level"])
def test_preceding_note_only_protects_quiet_matching_tails(kind):
    lead = tone(3)
    quiet = tone(1, hz=310 if kind == "new_pitch" else 213,
                 balance=-1 if kind == "phase_cancel" else 1)
    lead[SR:2*SR] = quiet*(1. if kind == "same_level" else .16)
    lead[2*SR:] = 0.
    dry = lead.copy()
    dry[SR:] = 0.
    calls = []
    def retry(x):
        calls.append(1)
        return x
    out, log = recover(lead, dry, retry=retry)
    if kind == "room_decay":
        assert log["possible_tails"] and not calls and not log["changed"]
        assert out is dry
    else:
        assert not log["possible_tails"] and calls and log["changed"]
        assert out[SR:2*SR].any()


def test_invalid_inputs_fail_before_repair():
    lead = tone()
    for dry in (lead[:, 0], lead[:-1], lead*np.inf, lead.astype("i")):
        with pytest.raises(ValueError):
            recover(lead, dry)
    with pytest.raises(ValueError):
        recover(lead, lead, sr=16000)
