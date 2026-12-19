"""Synthetic invariants for stage 07. No training data or CUDA required."""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import pytest

from cover import stage07 as s
from training import loss07


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(711)
        yield


def test_aa_preserves_sign_stable_amplitude_and_timing():
    pos = torch.rand(2,3,240)
    x = torch.cat((pos,-pos))
    assert torch.allclose(s.aa_relu(x,.1),F.leaky_relu(x,.1),atol=1e-6)
    # On alternate signs the nonlinear part has positive DC bias. The midpoint
    # reconstruction reduces it and has no directional timing preference.
    v = torch.tensor([-1.,1.]*40).view(1,1,-1).requires_grad_(True)
    y = s.aa_relu(v,.1)
    assert torch.allclose(y.flip(-1),s.aa_relu(v.flip(-1),.1))
    assert 0 < y.mean() < F.leaky_relu(v,.1).mean()
    y.square().mean().backward()
    assert torch.isfinite(v.grad).all()


def test_manner_uses_five_ms_and_never_reads_ceiling():
    model=s.Manner()
    x=torch.randn(2,33,768)
    detail=torch.randn(2,9,66)
    logits=model(x,detail)
    assert logits.shape==(2,8,66)
    detail[:,7:9]+=100
    assert torch.equal(logits,model(x,detail))
    assert not model.embedding(logits).any()


def test_tract_bounded_bank_and_silence_padding():
    model=s.Tract()
    assert model.bank.shape==(13,257)
    assert model.bank.min()>=0 and model.bank.sum(0).max()<=1.000001
    assert torch.count_nonzero(model.bank[:,0])==torch.count_nonzero(model.bank[:,-1])==0
    z=torch.randn(2,192,32)
    raw=torch.randn(2,1,32*400)*.1
    detail=torch.zeros(2,20,64)
    out,curves=model(raw,z,detail)
    assert torch.equal(out,raw) and not curves.any()
    detail[:,0:2]=1
    detail[:,9]=1
    detail[:,12]=1
    changed,_=model(raw,z,detail)
    assert changed.shape==raw.shape and torch.isfinite(changed).all()
    assert not torch.equal(changed,raw)


def test_acoustic_classes_soft_sum_and_padding():
    n=38
    b=SimpleNamespace(spec=torch.rand(2,1025,n),lengths=torch.tensor([n,14]))
    detail=torch.rand(2,9,2*n)
    detail[:,0]=detail[:,0].round()
    labels,mask=loss07.weak_labels(b,detail)
    assert labels.shape==(2,len(s.MANNERS),2*n)
    assert labels.min()>=-1e-6 and labels.max()<=1.000001
    assert torch.allclose(labels.sum(1),torch.ones(2,2*n))
    assert mask.sum()==2*(n+14)
    detail[:,1]=0
    assert torch.all(loss07.weak_labels(b,detail)[0][:,-1]==1.)


def test_phrase_same_for_padded_and_unpadded_and_chunk_interior():
    net=s.Phrase()
    torch.nn.init.normal_(net.encode[-1].weight)
    data=torch.randn(2,11,661)
    out=net(data,torch.tensor([661,201]))
    assert out.shape==(2,4,661)
    assert not out[1,:,201:].any()
    assert torch.allclose(out[1:,:,:201],net(data[1:,:,:201],torch.tensor([201])))
    clip=net(data[:1,:,97:603],torch.tensor([506]))
    assert torch.allclose(clip[:,:,150:-150],out[:1,:,247:453],atol=1e-6)


def test_voiced_edges_do_not_create_phantom_pitch_speed():
    pitch=torch.tensor([0.,250.,250.,0.,420.,421.,0.])[None,None]
    v=(pitch>0).float()
    speed=s.voiced_delta(torch.log2(pitch.clamp_min(70)/330)*v,v).abs()
    assert speed.max()<.01 and speed.sum()>0
