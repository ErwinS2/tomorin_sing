import torch
from cover import blend15 as x


def test_power_odds_exact_before_overlap():
    original=torch.linspace(-42.,24.,97)
    change=torch.linspace(6.,-6.,97)
    gas,modal=x.split_gains(original,change)
    torch.testing.assert_close(gas-modal,change)
    p=torch.sigmoid(original*2*x.a.LOG)
    combined=p*torch.exp(2*x.a.LOG*gas)+(1.-p)*torch.exp(2*x.a.LOG*modal)
    torch.testing.assert_close(combined,torch.ones_like(combined),atol=1.e-6,rtol=0.)


def controls(n):
    c=torch.zeros(1,x.INPUTS-5,n)
    c[:,:3]=1.
    return c


def test_neutral_start_and_unvoiced_are_identity():
    n=80
    base=torch.randn(1,1,400*n)*.03
    hz=torch.full((1,n),385.)
    model=x.Mixer()
    ctx=controls(n)
    result,action=x.rebalance(base,hz,ctx,model)
    torch.testing.assert_close(result,base,rtol=0.,atol=0.)
    assert not action.any()
    with torch.no_grad():model.out.bias[:3].fill_(.4)
    hz[:,31:47]=0.
    ctx[:,0,31:47]=0.
    changed,action=x.rebalance(base,hz,ctx,model)
    sl=slice(31*400,47*400)
    assert torch.equal(changed[:,:,sl],base[:,:,sl])
    assert action[:,:,31:47].abs().max()==0
    assert (changed-base).abs().max()>.001
    assert torch.isfinite(changed).all()
    silent,_=x.rebalance(torch.zeros_like(base),hz,ctx,model)
    assert silent.abs().max()==0.


def test_opposite_directions_and_pitch():
    n=120
    hz=torch.full((1,n),400.)
    t=torch.arange(n*400)*torch.pi*.02
    wave=(.14*t.sin()+.09*(2*t).sin()+.025*torch.randn(t.shape))[None,None]
    source=controls(n)
    model=x.Mixer()
    before=x.ratios(x.a.spectrum(wave),hz)
    for d in (-1,1):
        with torch.no_grad():model.out.bias[:3].fill_(d*.6)
        after,_=x.rebalance(wave,hz,source,model)
        ratio=x.ratios(x.a.spectrum(after),hz)
        assert torch.all(d*(ratio-before).mean(2)>0.)
        assert int(torch.fft.rfft(after[0,0]).abs().argmax())==n*4
