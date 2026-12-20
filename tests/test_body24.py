import numpy as np
import pytest
from cover import voice_dynamics as live, body24
from sing import args_for

PROFILE=dict(thickness=2.2,relative=1.55,contrast=4.3)


def test_option(tmp_path):
    path=tmp_path/"x.wav"
    path.touch()
    assert not args_for([str(path),"--voice","range"]).body_dynamics
    assert args_for([str(path),"--voice","range","--body-dynamics"]).body_dynamics
    with pytest.raises(SystemExit):
        args_for([str(path),"--voice","regular","--body-dynamics"])


def test_phase_support_no_unvoiced_or_harmonic_resynthesis():
    t=np.arange(44100*3)/44100
    sig=(.08*np.sin(2*np.pi*300*t)+.13*np.sin(2*np.pi*600*t)).astype('f')
    hz=np.full(300,300.,'f')
    ref=np.tile(sig[:,None],(1,2))
    y,_=live.enhance(sig,ref,hz,0,PROFILE,strength=0)
    np.testing.assert_array_equal(sig,y)
    z,_=live.enhance(sig,ref,np.zeros_like(hz),0,PROFILE)
    np.testing.assert_array_equal(sig,z)
    hz[100:200]=0
    y,_=live.enhance(sig,ref,hz,0,PROFILE)
    assert np.isfinite(y).all()
    assert np.array_equal(y[44100:88200],sig[44100:88200])
    def measure(w):
        p=abs(np.fft.rfft(w[4410:39690]))
        return p[240],p[480]/p[240]
    assert measure(y)[0]>measure(sig)[0]
    assert measure(y)[1]<measure(sig)[1]


def test_baseline_preserved_in_gaps():
    t=np.arange(44100*2)/44100
    y=(.2*np.sin(2*np.pi*300*t)).astype("f")
    cues={k:np.zeros(200,"f") for k in ["word","voiced","keep","onset","ride"]}
    assert not live.restore(y,y*.5,cues,y).any()
    cues["word"][:]=1.
    cues["voiced"][:]=1.
    assert live.restore(y,y*.5,cues,y).max()<1.e-5
    z=y.copy()
    z[24000:47000]*=.4
    gains=live.restore(y,z,cues,y)
    assert .1<gains.max()<=1.35+1.e-5
    assert gains[4]<1.e-4


def test_invalid_hz():
    y=np.zeros(44100,'f')
    with pytest.raises(ValueError):
        live.enhance(y,y,np.full(100,np.nan),12,PROFILE)
    with pytest.raises(ValueError):
        body24.bands(y,np.full(8,200),44100)
