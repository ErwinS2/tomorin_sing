from types import SimpleNamespace

import numpy as np
import pytest
import torch

from assets import digest
from cover import voice
from training.anchor20 import restore_parameters
from training.engine import _schedule
from training.finetune20 import retain
from training.rounds import parent_path
from training.thermal import pause_if_hot
from training.validation20 import selection, EXCERPTS


def test_rebuilt_parent_preserves_original_and_training_only_layers():
    train={"enc_q.test":torch.ones(4), "head":torch.zeros(4)}
    target={"head":torch.tensor([1.,2.,3.,4.]).half()}
    r=restore_parameters(train,target)
    assert r["reset_optimizers"] and r["different_before"]==1
    assert torch.equal(train["head"],target["head"].float())
    assert torch.equal(train["enc_q.test"], torch.ones(4))
    assert not restore_parameters(train,target)["reset_optimizers"]
    for bad in ({}, {"head":torch.ones(2).half()}, {"head":torch.full((4,),float("nan")).half()}):
        with pytest.raises(ValueError):
            restore_parameters(train,bad)


def test_new_lr_does_not_reset_on_resume():
    parent={"epoch":20}
    assert _schedule(None,parent)==(1e-4,20)
    assert _schedule(2e-5,parent)==(2e-5,0)
    assert _schedule(None,parent,{"base_lr":2e-5,"lr_offset":0})==(2e-5,0)
    assert _schedule(None,parent,{})==(1e-4,20)
    for rate in [1e-4,0,-2e-5,np.nan,np.inf]:
        with pytest.raises(ValueError):
            _schedule(rate,parent,{"base_lr":2e-5})


def test_keep_best_when_latest_is_replaced(tmp_path):
    bp=parent_path(tmp_path,"纯净优选")
    bp.parent.mkdir(parents=True)
    cp=bp.with_name("resume.pt")
    cp.write_bytes(b"first")
    original=digest(cp)
    retain(cp,bp,original)
    later=cp.with_suffix(".part")
    later.write_bytes(b"second")
    later.replace(cp)
    retain(cp,bp,original)
    assert bp.read_bytes()==b"first" and cp.read_bytes()==b"second"
    assert parent_path(tmp_path,"精训20").name=="anchor.pt"


def test_multiple_songs_and_shifts_are_required():
    m={"within_50_cents_pct":95}
    r=dict(high_notes=m,epoch=2,development=[dict(song=s,start=t,shift=k,all=m)
           for s,t in EXCERPTS.items() for k in (5,12)])
    assert selection(r)>(selection(dict(r,epoch=4)))
    with pytest.raises(ValueError):
        selection(dict(r,development=r["development"][:-1]))


def test_feature_reuse_is_conditional():
    class Encoder:
        calls=0
        def __call__(self,wave):
            self.calls+=1
            return SimpleNamespace(last_hidden_state=wave[:,::320,None])
    class Lookup:
        calls=0
        def blend(self,x,pitch,rate):
            self.calls+=1
            return x+rate
    class Model:
        def infer(self,feats,*args):
            return [feats.transpose(1,2).repeat_interleave(160,dim=-1)]
    encoder=Encoder()
    lookup=Lookup()
    x=np.zeros(16000,dtype="f")
    pitch=np.full(100,200,dtype="f")
    cache={}
    def generate(state,idx=lookup,rate=.52):
        return voice.convert(x,pitch,[0,100],dict(rvc_semitones=0),"cpu",rate,44100,
                             lambda *_:None, loaded=(encoder,Model(),16000,idx),feature_cache=state)
    expected=generate(None)
    np.testing.assert_array_equal(generate(cache),expected)
    np.testing.assert_array_equal(generate(cache),expected)
    assert (encoder.calls,lookup.calls)==(2,2)
    generate(cache,rate=.3)
    generate(cache,idx=Lookup())
    assert (encoder.calls,lookup.calls)==(2,3)
    x[0]=1
    generate(cache)
    pitch[0]=0
    generate(cache)
    assert (encoder.calls,lookup.calls)==(4,5)


@pytest.mark.parametrize("block,interval", [(True, 1), (False, 3)])
def test_cool_mode_pause(monkeypatch, block, interval):
    from training import thermal
    readings=iter([78.9, 79., 75.1, 75.])
    waits=[]
    monkeypatch.setattr(thermal,"temperature",lambda:next(readings))
    monkeypatch.setattr(thermal.time,"sleep",waits.append)
    monkeypatch.setenv("RVC_COOL_RUN","1")
    monkeypatch.setenv("RVC_THERMAL_GUARD","0")
    pause_if_hot(block=block)
    assert not waits
    monkeypatch.setenv("RVC_THERMAL_GUARD","1")
    pause_if_hot(block=block)
    assert not waits
    pause_if_hot(block=block)
    assert waits == [interval, interval]


def test_thermal_timeout(monkeypatch):
    from training import thermal
    monkeypatch.setenv("RVC_COOL_RUN","1")
    monkeypatch.setenv("RVC_THERMAL_GUARD","1")
    monkeypatch.setattr(thermal, "temperature", lambda: 88.)
    clock = iter([0., 120.])
    monkeypatch.setattr(thermal.time, "monotonic", lambda: next(clock))
    with pytest.raises(thermal.ThermalAbort, match="显卡持续高温"):
        pause_if_hot(block=True)
