"""Isolation checks for word attacks and transitions, using synthesized training signals."""
import numpy as np
import pytest
import torch

from cover.articulation import AttackRetrieval,boundaries
from training.attack_loss import articulation
from training.phase4_render import markers
from training.body_inputs import SR,MARGIN


def clip():
    t=torch.arange(32000)/40000
    v=t>=.25
    wave=(.18*torch.sin(2*torch.pi*220.*t)*v)[None,None]
    hz=torch.zeros(1,80)
    hz[:,25:]=220.
    return wave,hz


def test_attack_loss_matches_real_stop_and_rejects_blurring_or_new_bursts():
    clean,hz=clip()
    t=torch.arange(32000)/40000
    burst=(.13*torch.cos(2*torch.pi*7300*t)*torch.exp(-((t-.26)/.006).square()))[None,None]
    marked=clean+burst
    color,slope,extra,fraction=articulation(marked,marked,hz)
    assert color==0 and slope==0 and extra==0
    assert 0<fraction<.3
    synthesized=marked.clone().requires_grad_()
    color,slope,extra,_=articulation(synthesized,clean,hz)
    assert color>0 and slope>0 and extra>0
    (color+slope+extra).backward()
    assert torch.isfinite(synthesized.grad).all() and synthesized.grad.abs().sum()>0
    blur=articulation(clean,marked,hz)
    assert blur[0]>0 and blur[1]>0


def test_silence_has_finite_zero_loss():
    x,p=clip()
    assert not any(articulation(x*0,x*0,p*0))


def make_guide():
    hz=np.r_[np.zeros(45),np.full(120,240),np.zeros(15),np.full(78,280)].astype("f")
    t=np.arange(len(hz)*160)/16000.
    x=np.sin(2*np.pi*240*t)*(hz.repeat(160)>0)
    return x.astype("f"),hz


class Index:
    def blend(self,f,hz,rate):
        return f+rate


def test_protection_eases_search_at_attack_then_restores_full_weight():
    x,hz=make_guide()
    keep,points=boundaries(x,hz)
    assert min(keep)>=.47 and max(keep)<=1.
    assert abs(points[0]-45)<=2 and abs(points[-1]-180)<=2
    assert keep[45]<.75 and keep[100]==pytest.approx(1.)
    cuts=[0,120,len(hz)]
    adapter=AttackRetrieval(Index(),x,hz,cuts)
    with pytest.raises(ValueError):
        adapter.finish()
    for a,b in adapter.spans:
        n=b-a-2
        f=torch.zeros(1,n//2,768)
        pitch=np.pad(hz,150,mode="reflect")[a:a+n]
        output=adapter.blend(f,pitch,.52)
        expected=np.pad(keep,150,mode="reflect")[a:a+n].reshape(-1,2).mean(1)
        np.testing.assert_allclose(output[0,:,0],expected*.52,atol=1.e-6)
        assert not f.any()
    assert adapter.finish()["reduced_frames"]>0
    with pytest.raises(ValueError):
        adapter.blend(f,pitch,.52)


def test_protection_refuses_pitch_slip():
    x,hz=make_guide()
    adapter=AttackRetrieval(Index(),x,hz,[0,len(hz)])
    n=len(hz)+298
    with pytest.raises(ValueError):
        adapter.blend(torch.zeros(1,n//2,768),np.zeros(n),.52)


def test_listening_markers_ignore_margins_and_near_duplicates():
    plan={"D":{"articulation":{"points":[0,80,812,1020]}}}
    info={"C":{"events":[dict(excess_db=8,time_s=t) for t in (.55,7.99,20.1)]}}
    selected=markers(plan,info,np.ones((SR*(16+2*MARGIN),2),"f"))
    assert len(selected)==2
    assert all(.05<r["offset_s"]<15.95 for r in selected)
    assert selected[0]["offset_s"]==pytest.approx(7.99-MARGIN-.075)
