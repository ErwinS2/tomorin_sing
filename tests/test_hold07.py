"""Holdout diagnostics, synthetic waveforms and model doubles only."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from training import hold07 as h


def sine(hz=240):
    t = np.arange(88200)/44100
    amp = np.clip(.7+.55*np.sin(2*np.pi*3*t), 0., 1.)
    return (.4*amp*(np.sin(2*np.pi*hz*t)+.35*np.sin(4*np.pi*hz*t)+
            .15*np.sin(2*np.pi*21*hz*t))).astype("f")


def test_identity_and_level_invariance_and_filter_sensitivity():
    audio = sine()
    guide = h.prepare(audio, np.full(200, 240.))
    baseline = h.evaluate(guide, audio)
    assert all(v is None or abs(v) < 1.e-5 for v in baseline["errors"].values())
    quiet = h.evaluate(guide, audio*.25)
    assert quiet["errors"]["envelope_db"] < 1.e-4
    assert quiet["errors"]["presence_db"] < 1.e-4
    assert quiet["counts"] == baseline["counts"]
    muffled = sosfiltfilt(butter(4,2300.,fs=44100,output="sos"), audio)
    degraded = h.evaluate(guide, muffled)
    assert degraded["errors"]["presence_db"] > 12
    assert degraded["errors"]["envelope_db"] > 1
    shifted = h.evaluate(guide, sine(275))
    assert shifted["errors"]["not_hit_pct"] > 90
    assert shifted["errors"]["period_mae"] > .10
    assert shifted["counts"] == baseline["counts"]
    with pytest.raises(ValueError, match="缺失"):
        h.evaluate(guide, np.zeros_like(audio))
    with pytest.raises(ValueError, match="采样点"):
        h.evaluate(guide, audio[:-1])


def paired():
    items = []
    for i, name in enumerate(sorted(h.IDS)):
        counts = {k:(1,3,20,20)[i] for k in h.DENOMINATOR.values()}
        if i > 1:
            counts["eligible"] = 0
        results = {}
        for arm, adjust in [("E",0.), ("F",1.)]:
            errors = {k:(2*i+adjust if counts[v] else None) for k,v in h.DENOMINATOR.items()}
            results[arm] = dict(errors=errors, counts=counts.copy(), reference={"id":name})
        items.append(dict(id=name, results=results, source_sha256=str(i//2), title=str(i//2)))
    return items


def test_weight_within_each_recording_and_macro_average_the_pair():
    rows = paired()
    report = h.summary(rows)
    a,b = report["recordings"]
    assert a["errors"]["E"]["envelope_db"] == 1.5
    assert b["errors"]["E"]["envelope_db"] == 5.
    means = report["recording_mean_errors"]
    assert means["E"]["envelope_db"] == 3.25
    assert means["F_minus_E"]["envelope_db"] == 1.
    assert means["F_minus_E"]["level_db"] is None
    solo = deepcopy(rows)
    for row in solo:
        del row["results"]["F"]
    assert h.summary(solo)["recording_mean_errors"] == {"E":means["E"]}


def test_refuse_changed_reference_missing_clip_or_missing_arm():
    rows = paired()
    with pytest.raises(ValueError, match="四段"):
        h.summary(rows[:-1])
    rows[1]["results"]["F"]["counts"]["active"] += 1
    with pytest.raises(ValueError, match="配对"):
        h.summary(rows)
    rows = paired()
    del rows[3]["results"]["F"]
    with pytest.raises(ValueError, match="配对"):
        h.summary(rows)


def test_inference_receives_no_retriever_and_both_arms_use_same_controls(monkeypatch):
    called = []
    class Net:
        training = False
    monkeypatch.setattr(h.E, "StageVoice", Net)
    monkeypatch.setattr(h.E, "Binding", lambda *args:SimpleNamespace(calls=1))
    monkeypatch.setattr(h.E, "refine_pitch", lambda x, hz:(hz, []))
    def synth(x,hz,cuts,plan,device,rate,target,callback,*,loaded,protect,feature_cache):
        assert loaded[-1] is None and rate == 0 and protect
        called.append((plan["synthesis_seed"],plan["rvc_semitones"],plan["noise_scale"]))
        plan["index_rate"] = 0
        return np.ones(len(target))
    monkeypatch.setattr(h.E.phase4,"synthesize",synth)
    for _ in range(2):
        h.render((object(),Net(),40000,object()), np.empty((160,2)), None, None, [0,100], "cpu", {})
    assert called == [(2026,0,.66666)]*2
