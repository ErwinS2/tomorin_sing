import json

import numpy as np
import pytest

from training.tone import SR, estimate


def voice(frequency=440, bright=1.0):
    t = np.arange(2*SR) / SR
    phase = 2*np.pi * frequency*t
    gain = .2 * (.6 + .4*np.cos(2*np.pi*(2*t + 1.7*t*t)))
    return (gain*(np.sin(phase) + .5*np.sin(phase*2) +
                  bright*(.3*np.sin(phase*6) + .1*np.sin(phase*10)))).astype("f")


def test_global_gain_polarity_and_short_delay():
    x = voice()
    f0 = np.full(202, 440)
    assert estimate(x, -.25*x, f0)["high_notes"]["mean_db"] == 0
    for sign in (-1, 1):
        y = np.roll(x, sign*882)
        out = estimate(x, .25*y, f0)
        assert out["lag_ms"] == sign*20
        assert out["all_notes"]["median_db"] < .1
        assert out["high_notes"]["mean_db"] < .8


def test_broad_tilt_has_larger_error_than_slight_pitch_error():
    x = voice()
    f0 = np.full(200, 440.)
    slight = estimate(x, voice(444), f0)["all_notes"]
    dark = estimate(x, voice(bright=.15), f0)["all_notes"]
    assert slight["mean_db"] < 1 < dark["mean_db"]


def test_frames_selected_from_reference_even_for_dropouts():
    x = voice()
    f0 = np.repeat([0, 220, 392, 480], 50)
    out = estimate(x, np.zeros_like(x), f0)
    json.dumps(out, allow_nan=False)
    assert out["all_notes"]["source_seconds"] == 1.5
    assert out["high_notes"]["source_seconds"] == 1
    assert out["high_notes"]["dropout_pct"] == 100
    assert out["high_notes"]["mean_db"] > 10
    empty = estimate(x, x, f0*0)
    assert empty["high_notes"]["source_seconds"] == 0
    assert empty["all_notes"]["mean_db"] is None
    json.dumps(empty, allow_nan=False)


def test_invalid_timebase_and_channels():
    x = voice()
    with pytest.raises(ValueError):
        estimate(x, x[:-1], np.ones(200))
    with pytest.raises(ValueError):
        estimate(x, x, np.ones(80))
    with pytest.raises(ValueError):
        estimate(x, x[:, None], np.ones(200))
    with pytest.raises(ValueError):
        estimate(x, x, np.full(200, np.nan))
