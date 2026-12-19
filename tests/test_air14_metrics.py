import json
import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from training.air14_metrics import SR, analyze


def fixture():
    """Tone, pause, filtered air, tone with a breathy stretch. No external files."""
    t = np.arange(2*SR) / SR
    hz = np.zeros(200)
    hz[:42] = hz[100:] = 200.
    pitched = (t < .42) | (t >= 1.)
    gap = (t >= .57) & (t < 1.)
    soft = (t >= 1.3) & (t < 1.7)
    voice = np.sin(t*2*np.pi*200)*.25
    rng = np.random.default_rng(4)
    white = rng.standard_normal(len(t))
    air = sosfilt(butter(2, [400, 4800], fs=SR, btype="bandpass", output="sos"), white)
    air *= .035 / np.std(air)
    y = pitched*voice*(1.-.85*soft) + air*(gap | soft)
    return y.astype("f"), hz, t, gap


def test_guide_only_fixed_nonoverlapping_regions_gain_and_order_invariance():
    y, hz, _, _ = fixture()
    ref = analyze(y, hz, {"G": y}, shift=0)
    result = analyze(np.stack([y, y], 1), hz, {"W": .2*y, "G": 2*y}, shift=0)
    assert min(result["counts"].values()) >= 1
    windows = lambda r: [(e["start_s"], e["end_s"], e["kind"]) for e in r["events"]]
    picked = windows(result)
    assert windows(ref) == picked
    assert all(a[1] <= b[0] for a, b in zip(picked, picked[1:]))
    for stats in result["stats"].values():
        assert stats["count"] == len(picked)
        assert not stats["risk"] and not stats["weak"]
        assert stats["median_air_delta_db"] == pytest.approx(0., abs=.001)
    json.dumps(result, allow_nan=False)


def test_injected_tone_click_and_repeated_air_are_flagged_independently():
    y, hz, t, gap = fixture()
    tone = y + .065*np.sin(2*np.pi*3200*t)*gap
    click = y.copy()
    click[round(.747*SR)] = 1.5
    repeat = y.copy()
    # Equal-energy harmonics give a 5 ms period without one dominant tone.
    phases = np.random.default_rng(3).uniform(0, 2*np.pi, 24)
    repeat[gap] = .01 * sum(np.sin(2*np.pi*200*j*t[gap]+p) for j, p in enumerate(phases, 5))
    r = analyze(y, hz, {"G": y, "A": tone, "B": click, "C": repeat}, shift=0)
    assert r["stats"]["A"]["by_kind"]["inhale"]["tone"]
    assert r["stats"]["B"]["by_kind"]["inhale"]["spike"]
    assert r["stats"]["C"]["by_kind"]["inhale"]["periodic"]
    assert not r["stats"]["C"]["tone"]
    assert any(abs(x["at"]-.747) < .01 for x in r["spots"]["B"]["worse"])
    assert all(row["risk"] <= row["count"] for row in r["stats"].values())


def test_zeroing_air_never_gets_credit_for_improvement():
    y, hz, t, gap = fixture()
    baseline = y + .065*np.sin(2*np.pi*3200*t)*gap
    r = analyze(y, hz, {"G": baseline, "W": y, "muted": y*~gap, "silent": y*0}, shift=0)
    assert r["spots"]["W"]["improved"]
    for arm in ("muted", "silent"):
        assert not r["spots"][arm]["improved"]
        assert r["spots"][arm]["weak"]
        assert not r["stats"][arm]["risk"]
    assert not r["stats"]["silent"]["gain_anchored"]
    json.dumps(r, allow_nan=False)


def test_strong_sibilants_and_short_bursts_are_not_inhales():
    y, hz, t, gap = fixture()
    noise = np.random.default_rng(8).standard_normal(len(y))
    bright = sosfilt(butter(4, [6700, 9800], fs=SR, btype="bandpass", output="sos"), noise)
    for other in (bright*.08, y * ((t > .79) & (t < .825))):
        guide = np.where(gap, other, y)
        assert analyze(guide, hz, {"G": guide}, shift=0)["counts"]["inhale"] == 0


def test_shifted_melody_is_not_a_tone_added_to_air_and_silence_is_empty():
    y, hz, t, _ = fixture()
    voiced = ((t < .42) | (t >= 1.)) * (1.-.85*((t >= 1.3) & (t < 1.7)))
    delta = np.sin(t*2*np.pi*200*2**(7/12)) - np.sin(t*2*np.pi*200)
    result = analyze(y, hz, {"G": y+.25*voiced*delta})
    assert not result["stats"]["G"]["tone"]
    empty = analyze(y*0, hz*0, {"G": y*0})
    assert not empty["events"] and empty["stats"]["G"]["median_air_delta_db"] is None
    json.dumps(empty, allow_nan=False)


def test_invalid_input_and_partial_frame_handling():
    y, hz, _, _ = fixture()
    analyze(y[:-12], hz[:-1], {"G": y[:-12]})
    for bad in (hz[:-3], hz*np.nan, -hz):
        with pytest.raises(ValueError):
            analyze(y, bad, {"G": y})
    for bad in (y[:-1], np.full_like(y, np.inf), y.astype(int)):
        with pytest.raises(ValueError):
            analyze(y, hz, {"G": bad})
    with pytest.raises(ValueError):
        analyze(y, hz, {"W": y})
