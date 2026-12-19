import json

import numpy as np
import pytest

from cover import audio, fusion as h, production as p, whole


def fixture():
    t = np.arange(4*audio.SR+173) / audio.SR
    solo = .14 * (np.sin(t*2*np.pi*366) + .11*np.sin(t*2*np.pi*2000))
    dry = (solo*((t < 1.25) | (t > 2.6))).astype("f")
    lead = np.repeat(dry[:, None], 2, axis=1)
    band = (.15*np.sin(t[:, None]*2*np.pi*410 + [0., .3])).astype("f")
    return lead+band, band, dry, lead, np.full(401, 366.), 0


@pytest.mark.parametrize("room,compress,trim", [(0., False, 4.5), (.08, True, -2.5)])
def test_single_h_pass_and_bus_reconstruction(monkeypatch, room, compress, trim):
    def offline(*args):
        raise RuntimeError("offline")
    monkeypatch.setattr(p, "plugin_inserts", offline)
    calls = []
    render = h.render
    def run(*args, **kw):
        assert kw["original_lead"] is lead
        result = render(*args, **kw)
        calls.append(result)
        return result
    monkeypatch.setattr(h, "render", run)
    args = fixture()
    lead = args[3]
    originals = [a.copy() for a in args[:5]]
    mix, wet, dry, back, m = whole.render(*args, trim, room, compress=compress, original_lead=lead)
    assert len(calls) == 1 and "whole" not in calls[0][4]["production"]
    assert m["production"]["fallbacks"] and m["true_peak_dbtp_4x"] <= -1.19
    json.dumps(m, allow_nan=False)
    for i, a in enumerate(originals):
        np.testing.assert_array_equal(args[i], a)
    np.testing.assert_allclose(mix, (wet+back)*audio.gain(m["mix_gain_db"]), atol=1.e-7)
    delta = back-calls[0][3]
    assert abs(delta).max() > 1.e-5
    np.testing.assert_allclose(delta[:, 0], delta[:, 1], atol=5.e-8)
    fx = wet - (dry * np.float32(audio.gain(trim)))[:, None]
    if room:
        assert np.max(abs(fx[:, 0]-fx[:, 1])) > 1.e-5
    else:
        assert not np.any(fx)
    with pytest.raises(ValueError):
        whole.render(*args, trim, room, mode="fusion")


def test_perspective_gaps_and_flat_instrumental():
    song, band, dry, lead, *_ = fixture()
    silent = np.zeros_like(lead)
    ride, depth, active, info = whole.perspective(dry, silent, lead, lead, lead)
    assert not active.any() and not ride.any() and not depth.any()
    wet = np.repeat(dry[:, None], 2, axis=1)
    mix, vocal, _, back, m = whole.finish(lead, lead, lead, wet, dry, silent, {}, 0., .08)
    np.testing.assert_array_equal(vocal, wet)
    assert not back.any() and np.isfinite(mix).all()
    assert m["production"]["whole"]["ride_active_db"] is None
    ride, depth, active, info = whole.perspective(dry, band, lead, song, None)
    assert not active[192] and info["reference_s"] == 0
    send = whole.space_gain(dry, ride, depth, active)
    assert send[144] > send[100] and send.min() >= -3. and send.max() <= 3.5
    music, _ = whole.spacing(dry, band, active)
    np.testing.assert_array_equal(music[190*441:195*441], band[190*441:195*441])


def test_phrase_gains_are_slow_and_do_not_chase_syllables():
    n = 20*audio.SR
    t = np.arange(n)/audio.SR
    voice = (.15*np.sin(2*np.pi*360*t)).astype("f")
    guide = np.repeat(voice[:, None], 2, axis=1)
    band = np.repeat((.18*np.sin(2*np.pi*430*t)).astype("f")[:, None], 2, axis=1)
    singer = voice*np.where(t < 10, 1.86, .51).astype("f")
    ride, _, active, info = whole.perspective(singer, band, guide, guide+band, guide)
    assert active.all() and info["reference_s"] == 20
    assert -1.5 <= ride[500] < -.8 and .8 < ride[1500] <= 1.20001
    assert np.max(abs(np.diff(ride))) < .04
    values = np.zeros(2000, "f")
    values[980:990] = 20.
    assert not whole._median(values, active).any()
