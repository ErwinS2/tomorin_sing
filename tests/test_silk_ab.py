"""Behavioral tests for reversible D controls, without loading singer weights."""
from types import SimpleNamespace
import math
import pytest
import torch

from cover.silk_ab import confidence,soften_gaps,Variant,MODES


def test_gate_gives_release_to_consonants_motion_and_quiet_tails():
    hz = torch.full((2,90),400.)
    hz[0,10:15] = 0.
    hz[0,40:52:2] = 625.
    acoustic = torch.zeros(2,90,3)
    acoustic[1,20:40,2] = -2.
    c = confidence(hz,acoustic)
    assert c.shape==(2,1,90) and torch.all((c>=0)&(c<=1))
    assert c[0,0,9:16].max()==0 and c[1,0,23:37].max()==0
    assert c[0,0,44] < .15 and c[1,0,50] == 1.


def test_gap_mask_preserves_the_harmonics_and_unvoiced_samples():
    hz = torch.full((1,80),400.)
    hz[:,:10] = hz[:,-10:] = 0.
    gate = confidence(hz,torch.zeros(1,80,3))
    time = 2*math.pi*torch.arange(32000,dtype=torch.float64)/40000
    tones = torch.sin(torch.tensor([400,1400,4800,5000])[:,None]*time).float()
    wave = (.6*tones[0]+.05*tones[1:].sum(0)).reshape(1,1,-1)
    filtered = soften_gaps(wave,hz,gate)
    assert torch.equal(filtered[:,:,:4000],wave[:,:,:4000])
    assert torch.equal(filtered[:,:,-4000:],wave[:,:,-4000:])
    mid = slice(8000,24000)
    ratio = (tones[:,mid]@filtered.flatten()[mid])/(tones[:,mid]@wave.flatten()[mid])
    torch.testing.assert_close(ratio[:3],torch.ones(3),rtol=0,atol=.012)
    assert .49 < ratio[3] < .6
    assert torch.equal(wave,soften_gaps(wave,hz,gate*0))
    assert torch.equal(wave*0,soften_gaps(wave*0,hz,gate))


def test_variant_isolation_and_noise_sequence():
    hz = torch.full((1,60),370.)
    hz[0,:10] = 0
    scales = []
    def synth(x,l,p,f0,sid,*,acoustic,noise_scale):
        scales.append(noise_scale*torch.ones(1,1,60))
        return torch.randn(1,1,24000),None,None
    net = SimpleNamespace(infer=synth,dec=SimpleNamespace(mode="joint"),conditioning="pitch")
    outputs=[]
    for mode in MODES.values():
        torch.manual_seed(1000)
        outputs.append(Variant(net,mode).infer(None,None,None,hz,None,acoustic=torch.zeros(1,60,3))[0])
    assert torch.equal(scales[0],scales[2]) and torch.equal(scales[1],scales[3])
    assert scales[1][0,0,30] < .3 and scales[1][0,0,5]==scales[0][0,0,5]
    assert torch.equal(outputs[0], outputs[1]) and torch.equal(outputs[2],outputs[3])
    assert net.dec.mode=="joint"
    with pytest.raises(ValueError):
        Variant(net,"rich")
