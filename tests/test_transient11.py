"""Synthetic signal and isolation checks. No voices, CUDA or plugins required."""
import numpy as np
import pytest
from cover import transient11 as t, whole
from training import transient11 as q


def sample():
    x = (.12*np.sin(2*np.pi*300*np.arange(2*t.SR+27)/t.SR)).astype("f")
    j = 2*t.SR//3
    x[j:j+12] = .84
    x[j+t.SR//2:] *= .08
    x[j+t.SR//2+70] = .065
    return x,j


def test_fast_only_on_short_large_peak():
    x,j = sample()
    old = x.copy()
    y,row = t.fast(x)
    assert np.array_equal(old,x) and not np.shares_memory(x,y)
    assert 1.75 < row["reduction_max_db"] <= t.PROFILE.cap_db + .001
    assert row["triggered_events"] >= 1 and row["above_01_s"] < .1
    assert y.dtype == x.dtype and y.shape == x.shape
    assert np.array_equal(np.sign(y),np.sign(x))
    assert np.max(abs(y)) < np.max(abs(x))*.85
    assert np.max(abs(y)-abs(x)) == 0
    assert np.min(abs(y[x!=0]/x[x!=0])) >= 10**(-.05*t.PROFILE.cap_db)-1.e-6
    assert np.array_equal(y[j+t.SR//2:],x[j+t.SR//2:])
    assert np.array_equal(y[:j-t.SR//10],x[:j-t.SR//10])
    assert np.allclose(t.fast(.5*x)[0],.5*y,atol=1.e-6)
    assert np.array_equal(t.fast(x)[0],y)


def test_fast_control_soft_knee_and_bypass():
    x,j = sample()
    assert np.array_equal(t.fast(x,t.Profile(ratio=1.))[0],x)
    pure = np.sin(2*np.pi*450*np.arange(t.SR*2)/t.SR).astype("f")
    assert np.array_equal(t.fast(pure)[0],pure)
    for offset in (0,1,len(pure)-1):
        y = .1*pure
        y[offset] = .9
        out, _ = t.fast(y)
        assert abs(out[offset]) < abs(y[offset])
    wrong = x.copy()
    wrong[j] = np.nan
    for invalid in (x*0, x[:8], x.astype("d"),x[:,None],wrong):
        with pytest.raises(ValueError):
            t.fast(invalid)
    with pytest.raises(ValueError):
        t.fast(x,t.Profile(release_ms=-1.))


def test_original_k_runs_exactly_once_with_unchanged_band(monkeypatch):
    x,j = sample()
    lead,guide,band,song,hz = (object() for _ in range(5))
    calls = []
    def render(*args, **kwargs):
        calls.append((args,kwargs))
        return None, None, None, None, dict(production={})
    monkeypatch.setattr(whole, "render", render)
    original = x.copy()
    result = t.render(song,band,x,guide,hz,7,0.,.08,original_lead=lead)
    assert len(calls)==1
    args,kwargs=calls[0]
    assert args[:2]==(song,band) and args[3:]==(guide,hz,7,0.,.08)
    assert kwargs==dict(compress=True,mode="whole",original_lead=lead)
    assert np.array_equal(x,original) and np.array_equal(args[2],t.fast(x)[0])
    assert result[-1]["production"]["peak_compressor"]["triggered_events"]>0
    with pytest.raises(ValueError):
        t.render(song,band,x,guide,hz,7,0.,.08,compress=False)


def test_strict_guard_consumes_unrounded_deltas():
    a = dict(frames=101, onsets=dict(eligible=100, weak=4, lost=0),
             errors=dict(level_db=2.5), pitch_pct=93., risk_db={"28.12":-19.},
             body_db=[-1.,-3.,-6.])
    zeros = np.zeros(50)
    value = q.compare((a,zeros,zeros),(a,zeros-.4,zeros))
    assert q.guards(value)["passed"] and value["spike_reduction_mean_db"] == pytest.approx(.4)
    for key, bad in [("risk_delta_db",{"28.12":-.3001}), ("lost_extra",1), ("weak_extra",3),
                     ("weak_reduction_p99_db",.351), ("body_max_abs_db",.36),
                     ("spike_reduction_mean_db",-.11)]:
        assert not q.guards(dict(value,**{key:bad}))["passed"]
    assert not q.guards(value,dict(reduction_max_db=3.,above_01_s=.01,grid_frames=1000))["passed"]
    assert not q.guards(value,dict(reduction_max_db=1.,above_01_s=.3,grid_frames=1000))["passed"]
    with pytest.raises(ValueError):
        q.compare((a,zeros,zeros),(a,zeros[1:],zeros))
