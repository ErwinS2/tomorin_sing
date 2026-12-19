import numpy as np
import torch
from cover import air14 as a,air14_dual as w


def test_waveform_grid_and_filter_bank():
    for n in (3,163):
        signal=torch.randn(1,1,n*400)
        z=a.spectrum(signal)
        assert z.shape==(1,801,n)
        torch.testing.assert_close(a.reconstruct(z),signal,rtol=1e-5,atol=1.e-6)
        torch.testing.assert_close(a.basis(z).sum(0),torch.ones(801))
        # The guide encoder stops at 17 kHz. The output filter spans Nyquist.
        passband=(torch.arange(801)*25<=17000).float()
        torch.testing.assert_close(a.basis(z,a.COARSE).sum(0),passband)


def test_zero_gate_and_zero_input_cannot_generate_audio():
    n=60
    hz=torch.ones(1,n)*300.
    state=torch.zeros(1,2+len(a.KNOTS),n)
    z=torch.randn(1,1,n*400)
    white=torch.randn_like(z)
    assert torch.equal(w.fuse(z,hz,state,white),z)
    state[:,0]=1.
    assert w.fuse(z*0,hz*0,state,white).abs().max()==0


def test_residual_never_moves_pure_tone():
    n=70
    hz=torch.full((1,n),400.)
    raw=torch.sin(torch.arange(n*400,dtype=torch.float64)*torch.pi*.02).float()[None,None]*.2
    state=torch.zeros(1,len(a.KNOTS)+2,n)
    state[:,:2]=1.
    output=w.fuse(raw,hz,state,torch.randn_like(raw))
    assert (output-raw)[:,:,2200:-2200].square().mean()<1.e-8


def test_noise_clock_is_shared_and_does_not_advance_g_rng():
    k=a.Decoder().eval()
    x=np.random.default_rng(20).normal(size=(44100,2)).astype("f")*.017
    before=torch.get_rng_state()
    field=w.Air(k,x,np.zeros(100,dtype="f"),"cpu")
    assert torch.equal(torch.get_rng_state(),before)
    frames,x0=field.span(0,200)
    tail,x1=field.span(80,200)
    assert torch.equal(x0[:,:,80*400:],x1[:,:,:120*400])
    assert torch.equal(frames[:,:,80:],tail[:,:,:120])
    assert torch.isfinite(frames).all()


def test_noise_branch_breaks_unpitched_repetition_without_muting():
    n=80
    g=torch.Generator().manual_seed(11)
    raw=.025*torch.randn(1,1,400,generator=g).repeat(1,1,n)
    white=torch.randn(raw.shape,generator=g)
    state=torch.zeros(1,len(a.KNOTS)+2,n)
    state[:,:2]=1.
    y=w.fuse(raw,torch.zeros(1,n),state,white)
    corr=(y[:,:,400:]*y[:,:,:-400]).mean()/y.square().mean()
    assert corr.abs()<.1
    assert .8<y.std()/raw.std()<1.2
