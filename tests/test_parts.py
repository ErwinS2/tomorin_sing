"""Signal-level tests for the single pass, stereo-locked J backing path."""
import numpy as np
import pytest

from cover import parts as j, part_sources as src, part_mask as masks, part_shift as shift
from cover.pitch import backing_key


def chord(n=j.SR+101,mono=False):
    t=np.arange(n)/j.SR
    x=(.11*np.sin(2*np.pi*t[:,None]*[330.,330. if mono else 440.])).astype("f")
    return x


def layers(x):
    return np.stack([x*.16,x*.11,x*.56,x*.17])


def test_all_heads_share_one_context_and_clock():
    x=chord(11*j.SR+1)
    calls=[]
    def net(data):
        import torch
        calls.append(tuple(data.shape))
        return torch.stack([data*k for k in (.16,.11,.56,.17)],dim=1)
    seen=[]
    heads=src.estimates(x,"cpu",model=net,progress=lambda a,b:seen.append((a,b)))
    assert len(calls)==3 and seen==[(1,3),(2,3),(3,3)]
    np.testing.assert_allclose(heads,layers(x-x.mean(0,dtype="d")),atol=1.e-7)


@pytest.mark.parametrize("n",[1,380,2049,44100*4+173])
def test_partition_recovers_original_even_with_bad_estimates(n):
    x=np.random.default_rng(n).normal(0,.1,(n,2)).astype("f")
    estimates=layers(x[::-1].copy())*1.7
    estimates[2,:,1]*=-1
    x.flags.writeable=False
    parts=masks.partition(x,estimates)
    assert all(v.shape==x.shape and np.isfinite(v).all() for v in parts)
    np.testing.assert_allclose(sum(parts),x,atol=1.e-7)


@pytest.mark.parametrize("steps",[-6,5])
@pytest.mark.parametrize("mono,bass",[(False,False),(True,True)])
def test_pitch_and_unchanged_timeline(steps,mono,bass):
    n=2*j.SR+251
    x=chord(n,mono) if not bass else np.repeat(
        (.17*np.sin(2*np.pi*67*np.arange(n)/j.SR)).astype("f")[:,None],2,axis=1)
    q=np.zeros((4,n,2),"f")
    q[1 if bass else 2]=x
    info={}
    y=j.transpose(x,steps,sources=q,report=info)
    assert y.shape==x.shape and y.dtype==np.float32
    assert not info["fallbacks"] and info["analysis_passes"]==0
    assert info["bass_active"]==bass
    assert info["reconstruction_peak"]<1.e-6
    if mono:
        np.testing.assert_array_equal(y[:,0],y[:,1])
    for ch,f in enumerate([67.,67.] if bass else [330.,440.]):
        v=y[16000:-16000,ch]
        peaks=np.abs(np.fft.rfft(v*np.hanning(len(v)),n=10*j.SR))
        actual=np.argmax(peaks)/10.
        assert abs(actual-f*2**(steps/12))<.35


def test_single_pass_no_recursion_including_effect_failure(monkeypatch):
    x=chord()
    def fail(*a,**kw):
        raise RuntimeError("test")
    calls=[]
    def stub(*a,**kw):
        calls.append(1)
        return layers(x)
    monkeypatch.setattr(src,"estimates",stub)
    monkeypatch.setattr(shift,"warp",fail)
    monkeypatch.setattr(j.audio,"shift_stereo",lambda r,n:r.copy())
    info={}
    out=j.transpose(x,5,report=info)
    assert calls==[1] and info["analysis_passes"]==1 and len(info["fallbacks"])==1
    assert info["engine"]=="Rubber Band"
    np.testing.assert_allclose(out,x,atol=1.e-6)


def test_empty_model_falls_back_without_retry(monkeypatch):
    calls=[]
    def missing(*a,**kw):
        calls.append(1)
        raise OSError("missing")
    monkeypatch.setattr(src,"estimates",missing)
    info={}
    x=chord()
    y=j.transpose(x,-2,report=info)
    assert calls==[1] and info["drums"]=="spectral" and len(info["fallbacks"])==1
    assert y.shape==x.shape and np.isfinite(y).all()


def test_unison_bypass_and_invalid_inputs(monkeypatch):
    monkeypatch.setattr(src,"estimates",lambda *a,**kw:pytest.fail("bypass must not open model"))
    x=chord()
    for n in (-12,0,12):
        assert j.transpose(x,backing_key(n)) is x
    silent=np.zeros_like(x)
    assert j.transpose(silent,4) is silent
    for bad,n in ((x[:0],0),(x[:,0],0),(x,13),(x,np.nan),(x*np.nan,1)):
        with pytest.raises(ValueError):
            j.transpose(bad,n)


def test_harmonies_share_music_phase_and_mono_is_preserved():
    x=chord(4*j.SR,True)
    q=layers(x)
    out=j.transpose(x,5,sources=q)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[:,0],out[:,1])
    assert np.std(out)>.04
    assert shift.keep_envelope(q[3],q[2],x,0) is x
    assert shift.keep_envelope(q[3]*0.,q[2],x,-3) is x


def test_image_correction_is_side_only():
    x=chord()
    y=x+x[:,::-1]*.4
    z,amount=j.restore_image(x,y)
    assert 0<amount<=1.251
    np.testing.assert_allclose(z.mean(1),y.mean(1),atol=2.e-8)
