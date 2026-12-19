"""CPU-only synthetic checks for 07. No separation or training."""
from copy import deepcopy
import json

import numpy as np
import pytest

from training import p0_metrics as p0, scores07 as s


def waveform(steps=0, level=.14, lag=0., seconds=3.2, first=230):
    t = np.arange(round(s.SR*seconds)+31)/s.SR
    # Eight distinct notes per 4 s; a sibilant burst just before each vowel.
    a = t % .5
    f = first+22*(np.floor(t/.5) % 5)
    env = np.clip(np.minimum(a-.09, .46-a)*80, 0, 1)
    y = (.16*np.sin(2*np.pi*f*t*2**(steps/12))*env
         + level*np.sin(2*np.pi*6800*t)*np.exp(-.5*((a-.076-lag)/.009)**2))
    return y.astype("f"), f[::441]


def test_p0_events_and_paired_pitch():
    a, pitch = waveform()
    b, _ = waveform(steps=7, level=.30, lag=.006)
    ref = s.prepare(np.column_stack((a, a)), pitch)
    e = s.evaluate_prepared(ref, b)
    check = p0.evaluate(a, b, pitch=7)["summary"]["A"]
    assert e["pitch"]["n"] == check["reference_frames"]
    assert e["pitch"]["hit"] == check["matched_frames"]
    assert e["pitch"]["hit_pct"] > s.evaluate(a, pitch, b, steps=0)["pitch"]["hit_pct"]+50.
    assert e["onsets"]["anchors"] == check["count"] > 1
    assert e["onsets"]["eligible"] == check["level_n"] > 1
    assert e["onsets"]["measured_timing_mae_ms"] == pytest.approx(check["timing_mae_ms"])
    assert e["onsets"]["measured_level_mae_db"] == pytest.approx(check["level_mae_db"])
    assert e["errors"]["attack_p90_db"] == pytest.approx(check["legacy_p90_db"])
    assert e["errors"]["period_mae"] < .10 and e["onsets"]["measured_level_bias_db"] > 1
    assert sum(x["n"] for x in e["registers"]) == e["pitch"]["n"]
    assert sum(x["n"] for x in e["segments"]) == e["pitch"]["n"]
    assert e["pitch"]["n"] == e["pitch"]["hit"]+e["pitch"]["missed"]+e["pitch"]["off"]
    assert s.evaluate_prepared(ref, .5*b)["score"] == pytest.approx(e["score"], abs=.01)
    assert not s.compare(e, e)["passed"]  # short controls cannot qualify
    json.dumps(e, allow_nan=False)


def test_silence_and_deletion_pay_missing_costs():
    a, pitch = waveform()
    ref = s.prepare(a, pitch, steps=0)
    e = s.evaluate_prepared(ref, a)
    cut = s.evaluate_prepared(ref, a*0)
    assert e["score"] == pytest.approx(100.)
    assert cut["pitch"]["miss_pct"] == pytest.approx(100.)
    assert cut["onsets"]["lost"] == cut["onsets"]["eligible"] > 0
    assert cut["errors"]["timing_ms"] == 60. and cut["errors"]["level_db"] == 24.
    assert cut["errors"]["period_mae"] > .5
    assert not s.compare(e, cut)["passed"]
    weak = s.evaluate_prepared(ref, waveform(level=.02)[0])
    strong = s.evaluate_prepared(ref, waveform(level=.5)[0])
    assert weak["onsets"]["weak"] and strong["onsets"]["strong"]
    assert weak["score"] < e["score"] and strong["score"] < e["score"]
    json.dumps([cut, weak, strong], allow_nan=False)


def test_reject_unaligned_or_missing_reference():
    a, hz = waveform()
    e = s.evaluate(a, hz, a)
    for other in (s.evaluate(a, hz, a, 6), s.evaluate(a, hz+1, a), s.evaluate(a*.9, hz, a)):
        with pytest.raises(ValueError, match="配对"):
            s.compare(e, other)
    for signal, f, y in ((a, hz[:-2], a), (a*0, hz, a), (a, hz, a[:-1]),
                         (a, hz+np.nan, a), (a, hz, a+np.nan)):
        with pytest.raises(ValueError):
            s.evaluate(signal, f, y)
    empty = s.evaluate(a, hz*0, a)
    assert empty["errors"]["period_mae"] is None
    assert not s.compare(empty, empty)["gates"]["eligible"]
    json.dumps(empty, allow_nan=False)


def test_pairing_and_noninferiority_guards():
    a, hz = waveform(seconds=70.)
    b = waveform(steps=7, seconds=70.)[0]
    e = s.evaluate(a, hz, b)
    assert e["eligible"]
    unchanged = s.compare(e, deepcopy(e))
    assert unchanged["passed"]
    other = deepcopy(unchanged)
    other["reference"]["guide_sha256"] = "different"
    assert not s.aggregate([unchanged, other])["passed"]
    with pytest.raises(ValueError, match="两首不同"):
        s.aggregate([unchanged]*2)
    other["score"] += .6
    other["delta"] = .6
    other["contributions"]["melody"] = .6
    assert not s.aggregate([unchanged, other])["gates"]["breadth"]
    other["contributions"].update(period=.2, melody=.4)
    assert s.aggregate([unchanged, other])["passed"]
    for field, (*_, limit) in s.TERMS.items():
        bad = deepcopy(e)
        bad["errors"][field] += limit+.001
        outcome = s.compare(e, bad)
        assert field in outcome["reasons"] and not outcome["passed"]
    bad = deepcopy(e)
    bad["segments"][0]["hit_pct"] -= 3.
    bad["registers"][1]["body_db"] += 2.1
    bad["onsets"]["lost"] += 2
    outcome = s.compare(e, bad)
    assert {"segments_0_hit", "registers_1_body", "lost"} <= set(outcome["reasons"])
    assert not s.aggregate([outcome, other])["passed"]
    json.dumps(outcome, allow_nan=False)


def test_mix_printed_stems_and_peaks():
    a, _ = waveform()
    wet = np.column_stack((a, a))
    back = np.roll(wet, 10, axis=0)*.25
    gain = np.float32(10**(-2/20))
    mix = (wet+back)*gain
    assert s.mix_check(mix, wet, back, -2.)["passed"]
    assert not s.mix_check(mix, wet, back, 0.)["gates"]["rebuild"]
    hot = 1./np.max(abs(mix))
    assert not s.mix_check(mix*hot, wet*hot, back*hot, -2.)["gates"]["peak"]
    with pytest.raises(ValueError):
        s.mix_check(mix, wet[:1000], back, -2.)
    with pytest.raises(ValueError):
        s.mix_check(mix, wet[:, 0], back, -2.)
    json.dumps(s.mix_check(mix*0, wet*0, back*0, 0.), allow_nan=False)
