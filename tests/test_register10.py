"""CPU-only checks for independent high-pitch and light-register accounting."""
import json
import numpy as np
import pytest

from training.register10 import analyze, NOTES


def tone(hz, ratio=.2, *, sr=16000, duration=1.0, level=.1):
    t = np.arange(round(sr*duration),dtype=float) * hz * 2*np.pi/sr
    return (level*(np.sin(t) + ratio*(np.sin(t*2)+.35*np.sin(t*3)+.2*np.cos(t*5)))).astype("f")


@pytest.mark.parametrize("sr", [11025,16000,22050,32000,40000,44100,48000])
def test_supported_sample_rates_and_cumulative_thresholds(sr):
    wave = tone(680,sr=sr)
    before = wave.copy()
    r = analyze(wave,sr)
    assert np.array_equal(wave,before)
    assert r["duration_s"] == 1.
    assert r["peak_hz"] == pytest.approx(680., abs=2.)
    assert .89 < r["longest_c5_s"] <= r["clear_c5_s"] <= r["c5_s"] <= r["voiced_s"] <= 1.
    assert r["e5_s"] > .9 and r["f5_s"] == 0
    values = [r[n+"_s"] for n in NOTES]
    assert values == sorted(values, reverse=True)
    assert r["high_candidate"] and r["falsetto_candidate"]
    assert r["falsetto_confidence"] == "moderate_proxy"
    assert 0. < r["falsetto_s"] == r["falsetto_on_c5_s"] <= 1.
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("hz, ratio, high, light", [
    (330.,.1,False,False), (450.,.1,False,True), (620.,1.,True,False),
    (580.,.1,True,True), (740.,0.,True,False)])
def test_high_is_not_falsetto_or_pure_tone(hz,ratio,high,light):
    for level in (.1,.008):
        r = analyze(tone(hz,ratio=ratio,level=level),16000)
        assert r["high_candidate"] is high
        assert r["falsetto_candidate"] is light


@pytest.mark.parametrize("labels,status,accept", [
    (["真声"], "modal",False), (["非假声"],"modal",False),
    (["假声","实声"],"conflict",False), ("真假声转换","transition",True),
    (["Falsetto"],"falsetto",True), (["轻声","带音高气声"],"unmarked",True)])
def test_source_tags_take_priority_without_manufacturing_timestamps(labels,status,accept):
    r = analyze(tone(545.),16000,labels=labels)
    assert r["source_register"] == status
    assert r["falsetto_candidate"] is accept
    assert bool(r["falsetto_spans"]) is accept
    assert bool(r["conflicting_spans"]) is not accept
    assert r["falsetto_proxy_s"] > .9


def test_source_annotation_does_not_count_the_whole_clip_as_falsetto():
    y = tone(300.)
    r = analyze(y,16000,labels=["假声"])
    assert r["falsetto_confidence"] == "source_label"
    assert r["falsetto_s"] == 0. and r["falsetto_spans"] == []
    for label in ("带音高气声","轻声转强","高音延音、真假声转换"):
        unmarked = analyze(y,16000,labels=label)
        assert not unmarked["falsetto_candidate"]


def test_high_spans_do_not_bridge_unvoiced_gaps():
    sound = tone(600.,duration=.55)
    r = analyze(np.r_[sound,np.zeros(3200),sound],16000)
    assert len(r["high_spans"]) == len(r["falsetto_spans"]) == 2
    assert .4 < r["longest_c5_s"] < .6
    assert 1.0 < r["c5_s"] < 1.2
    for track in ("high_spans","falsetto_spans"):
        a,b = r[track]
        assert a["end_s"] < b["start_s"]
        assert all(0 <= s["start_s"] < s["end_s"] <= r["duration_s"] for s in (a,b))


def test_short_burst_cannot_create_long_candidate():
    r = analyze(np.r_[np.zeros(3200),tone(630.,duration=.08),np.zeros(3200)],16000)
    assert not r["falsetto_candidate"] and not r["high_candidate"]


@pytest.mark.parametrize("wave", [np.zeros(1),np.zeros(4053),np.zeros(16000)])
def test_silence_has_no_pitch(wave):
    r = analyze(wave,16000)
    assert r["voiced_s"] == r["c5_s"] == r["falsetto_s"] == 0.
    assert r["peak_hz"] is None
    json.dumps(r,allow_nan=False)


@pytest.mark.parametrize("wave,sr", [(np.zeros(0),16000),(np.zeros((300,2)),16000),
                                     (np.ones(800,dtype=int),16000),(np.array([np.nan]),16000),
                                     (np.ones(800),0),(np.ones(800),float("inf"))])
def test_malformed_inputs_rejected(wave,sr):
    with pytest.raises(ValueError):
        analyze(wave,sr)
