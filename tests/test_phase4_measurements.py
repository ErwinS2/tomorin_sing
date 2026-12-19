"""Scoring and short-audition checks use generated sine bursts, not project recordings."""
import numpy as np
import pytest
from training import phase4_metrics as m
from training import phase4_quick as q


def test_source_only_positions_skip_margins_and_fades():
    assert m.attack_windows([10,390,402,427,775,1995,2080])==[slice(23,35),slice(371,383)]


def test_pointwise_identity_and_artificial_spike():
    time=np.arange(2*m.SR)/m.SR
    x=.15*np.sin(2*np.pi*220*time)
    x+=.003*np.sin(2*np.pi*5100*time)
    y=x+.07*np.sin(2*np.pi*7500*time)*np.exp(-((time-1)/.004)**2)
    bins=[slice(95,106)]
    ref=[float(m.spikes(x)[bins[0]].max())]
    original=m.measures(x,bins,ref,m.outlines(x))
    changed=m.measures(y,bins,ref,m.outlines(x))
    assert original["excess_db"]==[0.] and original["contour_error_db"]==[0.]
    assert changed["excess_db"][0]>6. and changed["contour_error_db"][0]>0


def test_short_comparison_uses_repeated_timing_and_original_level():
    t=np.arange(q.SR*16)/q.SR
    raw=(.1*np.sin(4000*t)).astype("f")
    changed=raw*.64
    pair,times=q.compare(raw,changed,[dict(offset_s=.08,duration_s=.15)])
    assert times["start_s"]==0. and len(pair)==5*q.SR
    i=round(2.4*q.SR)
    n=round(2.15*q.SR)
    np.testing.assert_allclose(pair[:n]*.64,pair[i:i+n],atol=1e-7)
    assert not pair[n:i].any() and not pair[n+i:].any()
    with pytest.raises(ValueError):
        q.compare(raw,raw,[])
