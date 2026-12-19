"""Checks for the G inference experiment. No GPU or trained weights needed."""
import numpy as np
import torch
import pytest
from cover import guard11_edge as edge
from training.guard11 import levels
from training.guard11_metrics import relative_gap


def test_independent_attenuation_limits():
    keep = torch.tensor([0.,.35,1.])
    correction = torch.full_like(keep,-2.4)
    mask = torch.ones_like(keep)
    (p0,p1),(n0,n1) = levels(keep,correction,mask)
    torch.testing.assert_close(p0,torch.tensor([-2.4,-2.4*(1-.35*.78),-.528]))
    torch.testing.assert_close(n0,torch.tensor([1.,1.-.85*.35,.15]))
    assert torch.equal(p1,correction) and torch.equal(n1,mask)
    assert p0[0]==p1[0] and n0[0]==n1[0]


def sample():
    t=np.arange(2*44100)/44100
    hz=np.full(200,300/2**(7/12),dtype="f")
    hz[78:100]=0
    low=.15*np.sin(2*np.pi*300*t)
    burst=(np.sin(2*np.pi*10050*t)*np.exp(-((t-.975)/.018)**2))
    guide=np.repeat((low+.009*burst).astype("f")[:,None],2,axis=1)
    wet=(low+.08*burst).astype("f")
    return wet,guide,hz


def test_matching_or_quiet_signals_untouched():
    y,g,hz=sample()
    for a,b in ((g[:,0]*.5,g),(y,np.zeros_like(g)),(np.zeros_like(y),g)):
        result,stats=edge.reduce(a,b,hz)
        np.testing.assert_array_equal(result,a)
        assert stats["active_s"]==0
    with pytest.raises(ValueError):
        edge.reduce(y,g[1:],hz)


def test_excess_in_short_f0_gap_is_local_and_keeps_fundamental():
    y,g,hz=sample()
    out,stats=edge.reduce(y,g,hz)
    assert out.shape==y.shape and out.dtype==y.dtype
    assert stats["active_without_f0_s"]>0 and 0<stats["peak_cut_db"]<=8.00001
    np.testing.assert_array_equal(out[:30000],y[:30000])
    np.testing.assert_array_equal(out[-30000:],y[-30000:])
    def amplitude(a,f):
        t=np.arange(len(a))/44100
        focus=abs(t-.975)<.02
        return abs(np.dot(a[focus],np.exp(2j*np.pi*f*t[focus])))
    assert amplitude(out,10050) < amplitude(y,10050)*.7
    assert abs(amplitude(out,300)/amplitude(y,300)-1.)<.002


def test_nonharmonic_proxy_ignores_overall_loudness():
    y,_,_=sample()
    fs=np.array([50,98])
    hz=np.full(200,300.)
    a=relative_gap(y,hz,fs)
    b=relative_gap(y*.5,hz,fs)
    assert a[98]>a[50]+20 and np.isnan(a[121])
    np.testing.assert_allclose(a[fs],b[fs],atol=.05)
