"""Exercise the new three-stem signal path without requiring desktop plugins."""
import json
import os

import numpy as np
import pytest

from cover import audio, ensemble as e


def fixture():
    t = np.arange(3*audio.SR+173) / audio.SR
    theta = 2*np.pi*t
    strong = (t < 1.2) | (t > 2.3)
    solo = .16*(np.sin(theta*471)+.19*np.sin(theta*1884)+.09*np.sin(theta*4710))
    dry = (solo*strong*np.where(t < .38, .28, 1.)).astype("f")
    guide = np.repeat(dry[:, None], 2, axis=1)
    band = (.1*np.sin(1463*theta[:, None]+[0., .7])+.02*np.sin(410*theta[:, None])).astype("f")
    harmony = (.076*np.sin(310*theta[:, None]+[.12, -.17])+
               .03*np.sin(1550*theta[:, None]+[-.21, .4])).astype("f")
    return (guide+band+harmony, band, dry, guide, np.full(301, 471., "f"), 0), harmony


@pytest.fixture
def native(monkeypatch):
    def unavailable(*a):
        raise RuntimeError("test missing host")
    monkeypatch.setattr(e.p, "plugin_inserts", unavailable)


@pytest.mark.parametrize("room,compress", [(0., False), (.08, True), (0., True), (.08, False)])
def test_prints_distinct_tracks_and_rebuilds_once(room, compress, native):
    args, harmony = fixture()
    originals = [x.copy() for x in (*args[:5], harmony)]
    stems = {}
    trim = -2.4
    mix, wet, solo, back, metrics = e.render(*args, trim, room, compress=compress, original_lead=args[3],
                                              harmony=harmony, stems=stems)
    for orig, used in zip(originals, (*args[:5], harmony)):
        np.testing.assert_array_equal(orig, used)
    for x in (mix, wet, back, *stems.values()):
        assert x.dtype == np.float32 and x.shape == args[0].shape
    np.testing.assert_array_equal(back, stems["music"]+stems["harmony"])
    np.testing.assert_allclose((wet+back)*np.float32(audio.gain(metrics["mix_gain_db"])), mix, atol=1e-7)
    assert metrics["true_peak_dbtp_4x"] <= -1.19
    details = metrics["production"]
    assert details["fallbacks"] and not details["plugins"]
    assert ("peak_compressor" in details) == compress
    assert details["compressor"]["enabled"] == compress
    assert bool(details["fusion"]["glue"]) == compress
    assert details["ensemble"]["harmony"]["active"]
    assert details["masking"]["passes"] == 1
    assert ("lead_space" in details["ensemble"]) == bool(room)
    assert details["mix_revision"] == 22
    assert ("echo_ms" in details["parameters"]) == bool(room)
    if room:
        assert "echo" in details["ensemble"]["lead_space"]
        assert "echo" not in details["ensemble"]["harmony"]["space"]
    if compress:
        assert 0 <= details["compressor"]["reduction_db_p50_p95_max"][1] <= 3.81
    else:
        assert "reduction_db_p50_p95_max" not in details["compressor"]
    if room:
        assert np.std(wet[:, 0]-wet[:, 1]) > 0.
        assert details["ensemble"]["lead_space"]["predelay_ms"] > details["ensemble"]["harmony"]["space"]["predelay_ms"]
    else:
        np.testing.assert_array_equal(wet[:, 0], solo*np.float32(audio.gain(trim)))
        np.testing.assert_array_equal(wet[:, 0], wet[:, 1])
        if not compress:
            delta = stems["music"]-args[1]
            np.testing.assert_allclose(delta[:, 0], delta[:, 1], atol=5e-8)
    json.dumps(metrics, allow_nan=False)


def test_no_original_voice_or_phantom_return(native):
    args, harmony = fixture()
    silence = np.zeros_like(harmony)
    empty, absent = {}, {}
    a = e.render(*args, 0., .08, harmony=silence, stems=empty)
    b = e.render(*args, 0., .08, harmony=None, stems=absent)
    np.testing.assert_array_equal(a[0], b[0])
    assert not empty["harmony"].any() and not absent["harmony"].any()
    assert not a[-1]["production"]["ensemble"]["harmony"]["active"]
    mute = {}
    e.render(args[0], silence, *args[2:], 0., .08, harmony=harmony, stems=mute)
    assert not mute["music"].any()


def test_harmony_gives_way_then_answers_and_trim_is_independent(native):
    args, harmony = fixture()
    stems, other = {}, {}
    a = e.render(*args, 0., 0., compress=False, harmony=harmony, stems=stems)
    b = e.render(*args, 0., 0., compress=False, harmony=harmony, harmony_db=-6., stems=other)
    signal = stems["harmony"]
    np.testing.assert_allclose(other["harmony"], signal*audio.gain(-6.), atol=2e-8)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(stems["music"], other["music"])
    assert e.h.power(signal[audio.SR//2:audio.SR]) < .9*e.h.power(signal[int(1.6*audio.SR):2*audio.SR])
    harmony[:, 1] = -harmony[:, 0]
    *_, data = e.render(*args, 0., 0., compress=False, harmony=harmony, stems=stems)
    assert data["production"]["ensemble"]["harmony"]["repaired_inversion"]
    assert e.h.power(stems["harmony"].mean(1)) > .001


def test_validation_and_second_host_failure(monkeypatch):
    args, harmony = fixture()
    for bad in (harmony[:, 0], harmony[:-2], harmony*np.nan):
        with pytest.raises(ValueError):
            e.render(*args, 0., .08, harmony=bad)
    with pytest.raises(ValueError):
        e.render(*args, 0., .08, mode="whole")
    def inserts(x, params):
        assert not params["room"]
        return x, None, dict(plugins=["Pro-DS"], settings={}, errors=[])
    monkeypatch.setattr(e.p, "plugin_inserts", inserts)
    def broken(*a):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(e, "_isolated", broken)
    *_, metrics = e.render(*args, 0., .08, harmony=harmony, compress=False)
    prod = metrics["production"]
    assert prod["plugins"] == ["Pro-DS"] and "synthetic failure" in prod["fallbacks"][0]


@pytest.mark.skipif(os.environ.get("ENSEMBLE_DESKTOP") != "1", reason="requires installed VST3 plugins")
def test_real_inserts_accept_stereo_harmony():
    args, harmony = fixture()
    stems = {}
    mix, wet, solo, back, metrics = e.render(*args, 0., .08, harmony=harmony,
                                               original_lead=args[3], stems=stems)
    prod = metrics["production"]
    assert not prod["fallbacks"], prod["fallbacks"]
    assert set(prod["plugins"]) == {"Pro-DS", "Pro-C 2", "Pro-Q 4", "Saturn 2", "ValhallaPlate", "ValhallaVintageVerb", "ValhallaDelay"}
    assert len(prod["ensemble"]["plate_instances"]) == 2 and len(prod["ensemble"]["early_instances"]) == 3
    assert prod["fusion"]["glue"]["peak_fit_error"] < 1e-5
    np.testing.assert_array_equal(back, stems["music"]+stems["harmony"])
    np.testing.assert_array_equal(mix, (back+wet)*np.float32(audio.gain(metrics["mix_gain_db"])))
    json.dumps(metrics, allow_nan=False)
