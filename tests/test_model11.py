"""Small CPU checks for the independent G changes."""
import numpy as np
import pytest
import torch
from cover.infer11 import support
from cover.stage11 import FACTORS
from training.resonance11 import timbre, Targets
from training import engine, loss11

SR=44100


def voiced():
    t=np.arange(SR)/SR
    s=(np.sin(t*210*2*np.pi)*.18).astype("f")
    return s,np.repeat(s[:,None],2,axis=1),np.full(100,210.,"f")


def test_no_fabricated_audio():
    y,guide,hz=voiced()
    for mid,ref,pitch in ((np.zeros_like(y),guide,hz),(y,np.zeros_like(guide),hz),
                          (y,guide,np.zeros_like(hz)),(y,guide,hz)):
        out,metrics=support(mid,ref,pitch)
        np.testing.assert_array_equal(out,mid)
        assert not metrics["regions"]


def test_activity_without_pitch():
    y,guide,hz=voiced()
    hz[43:50]=0
    y[441*42:441*51]*=.13
    w=slice(441*44,441*49)
    out,row=support(y,guide,hz)
    assert 2.<row["vowel_peak_db"]<=4.21
    assert np.linalg.norm(out[w])>1.2*np.linalg.norm(y[w])
    assert row["hf_peak_db"]<.01
    np.testing.assert_array_equal(out[:SR//4],y[:SR//4])
    np.testing.assert_array_equal(out[-SR//4:],y[-SR//4:])


def test_relative_timbre_and_harmonics():
    x=torch.ones((1,engine.FFT//2+1,32),requires_grad=True)
    hz=torch.full((1,32),300.)
    f=timbre(x,hz)
    assert f.shape==(1,10,32)
    torch.testing.assert_close(f,timbre(x*.5,hz),rtol=.0001,atol=.0001)
    f.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max()>.01
    a=x.detach().clone()
    a[:,round(300*engine.FFT/engine.SR),:]*=10
    assert (timbre(a,hz)[:,8:]>f[:,8:]).all()


def test_teacher_disabled_on_non_real():
    from pathlib import Path
    from types import SimpleNamespace
    v=Targets.__new__(Targets)
    v.bank={"T001.npz":torch.ones(10,12)}
    y,z=v.batch([Path(k) for k in ("T001.npz","AI001.npz","E001.npz")],
                SimpleNamespace(hz=torch.ones(3,15)))
    assert y.shape==(3,10,15) and not y[1:].any() and not y[:,:,12:].any()
    assert z.reshape(-1).tolist()==[1,0,0]


def test_no_cost_on_matching_consonants():
    assert len(set(FACTORS))==12
    x=torch.randn(1,1,32000,requires_grad=True)
    fine=torch.ones(1,9,160)
    terms=loss11.weak_and_harsh(x,x.detach(),fine)
    assert all(v.item()==0 for v in terms.values())
    sum(terms.values()).backward()
    assert torch.isfinite(x.grad).all()
