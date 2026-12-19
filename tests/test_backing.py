import numpy as np
import pytest

from cover import backing as b
from cover.pitch import backing_key


def waves(n=44100, mono=False):
    t=np.arange(n)/b.SR
    return (.15*np.sin(2*np.pi*t[:,None]*[440,440 if mono else 330])).astype("f")


@pytest.mark.parametrize("steps",[-6,5])
@pytest.mark.parametrize("mono",[True,False])
def test_pitched_residual_uses_one_stereo_clock(monkeypatch,steps,mono):
    x=waves(mono=mono)
    monkeypatch.setattr(b,"drum_stem",lambda *a,**kw:np.zeros_like(x))
    report={}
    y=b.transpose(x,steps,report=report)
    assert report["engine"]=="Signalsmith Stretch" and not report["fallbacks"]
    assert y.shape==x.shape and np.isfinite(y).all()
    for i,f in enumerate((440,440 if mono else 330)):
        u=y[5000:-5000,i]
        peak=np.argmax(abs(np.fft.rfft(u*np.hanning(len(u)),n=4*b.SR)))/4
        assert abs(peak-f*2**(steps/12))<2
    if mono:
        assert np.array_equal(y[:,0],y[:,1])


def test_bypass_silent_and_same_key(monkeypatch):
    monkeypatch.setattr(b,"drum_stem",lambda *a,**kw:pytest.fail("unexpected model"))
    for step in (0,12,-12):
        x=waves(3000)
        assert b.transpose(x,backing_key(step)) is x
    x=np.zeros_like(x)
    assert b.transpose(x,3) is x


def test_overlap_has_unit_gain_and_no_delay():
    x=waves(11*b.SR+1)
    calls=[]
    def net(t):
        return t[:,None]
    drums=b.drum_stem(x,"cpu",model=net,progress=lambda i,n:calls.append((i,n)))
    assert calls==[(1,3),(2,3),(3,3)]
    np.testing.assert_allclose(drums,x-x.mean(0,dtype=float),atol=2e-7)


def test_fallback_holds_drum_and_transposes_remaining_audio(monkeypatch):
    from cover import beat_mask
    x=waves()
    protected=x*.25
    def missing(*args,**kwargs):
        raise ImportError("unavailable")
    monkeypatch.setattr(b,"drum_stem",missing)
    monkeypatch.setattr(b,"tonal_shift",missing)
    monkeypatch.setattr(beat_mask,"percussion",lambda data:protected)
    monkeypatch.setattr(b.audio,"shift_stereo",lambda data,semitones:-data)
    meta={}
    out=b.transpose(x,5,report=meta)
    assert meta["drums"]=="spectral" and meta["engine"]=="Rubber Band"
    assert len(meta["fallbacks"])==2
    np.testing.assert_allclose(out,-x*.5,atol=1e-7)
    np.testing.assert_array_equal(b.transpose(x,5,mode="classic"),-x)


def test_rejects_invalid_stereo_and_steps():
    for x,n in ((waves(0),1),(waves()[:,0],0),(waves(),float("nan")),(waves(),13)):
        with pytest.raises(ValueError):
            b.transpose(x,n)
