import pytest
import torch

from cover.source_split import SplitSource
from vendor.rvc.models import SourceModuleHnNSF


@pytest.fixture
def source():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        yield SourceModuleHnNSF(40000, is_half=False).eval()


F0 = torch.tensor([[0., 110., 220., 230., 0., 450., 440.],
                   [880., 880., 0., 0., 125., 110., 0.]])


@pytest.mark.parametrize("upp,frames", [(1, 1), (80, 3), (400, 7)])
def test_initial_audio_and_rng_are_bit_identical(source, upp, frames):
    state = torch.get_rng_state()
    split = SplitSource(source)
    assert torch.equal(state, torch.get_rng_state()) and not split.training
    assert split.l_linear is source.l_linear and split.l_sin_gen is source.l_sin_gen
    assert split.l_tanh is source.l_tanh
    assert split.state_dict().keys() - source.state_dict().keys() == {"gate.weight","gate.bias"}
    original = source(F0[:, :frames], upp)[0]
    post = torch.get_rng_state()
    torch.set_rng_state(state)
    actual, noise, uv = split(F0[:, :frames], upp)
    assert noise is uv is None
    assert torch.equal(original.view(torch.int32), actual.view(torch.int32))
    assert torch.equal(post, torch.get_rng_state())


def test_only_gate_training_and_bypass(source):
    source.requires_grad_(False)
    split = SplitSource(source)
    optimizer = torch.optim.SGD(split.gate.parameters(), lr=.3)
    state = torch.get_rng_state()
    before = split(F0, 400)[0]
    before.square().sum().backward()
    assert source.l_linear.weight.grad is None
    for p in split.gate.parameters():
        assert torch.isfinite(p.grad).all()
        assert (p.grad.reshape(2,-1).abs().sum(1) > 0).all()
    optimizer.step()
    torch.set_rng_state(state)
    after = split(F0, 400)[0]
    assert torch.isfinite(after).all() and not torch.equal(before,after)
    split.enabled = False
    torch.set_rng_state(state)
    assert torch.equal(before, split(F0, 400)[0])
    restored = SplitSource(SourceModuleHnNSF(40000, is_half=False))
    restored.load_state_dict(split.state_dict())
    torch.set_rng_state(state)
    assert torch.equal(after, restored(F0, 400)[0])


def test_harmonic_and_noise_are_adjustable_separately(source):
    split = SplitSource(source)
    state = torch.get_rng_state()
    ref = source(F0, 10)[0]
    silent = (F0 == 0).repeat_interleave(10, dim=1)
    with torch.no_grad():
        split.gate.bias.copy_(torch.tensor([100., 0.]))
        torch.set_rng_state(state)
        boosted = split(F0, 10)[0]
        assert torch.equal(ref[silent], boosted[silent])
        assert not torch.equal(ref[~silent], boosted[~silent])
        split.gate.bias.copy_(torch.tensor([0., -100.]))
        torch.set_rng_state(state)
        reduced = split(F0, 10)[0]
        assert not torch.equal(ref[silent], reduced[silent])
        split.gate.weight.fill_(1e4)
        gains = split.gate(F0)
        assert gains.shape == (*F0.shape, 2)
        assert torch.all((gains >= .5) & (gains <= 1.5))


def test_slope_excludes_voicing_transitions(source):
    split = SplitSource(source)
    with torch.no_grad():
        split.gate.weight[0, 2] = 1.
        split.gate.weight[1, 4] = 1.
    gain = split.gate(torch.tensor([[0., 220., 440., 440., 0.]]))[0]
    assert gain[1,0] == gain[4,0] == gain[3,0] == 1.
    assert gain[2,0] > 1. and gain[2,1] == 1.
    assert gain[1,1] > 1. and gain[4,1] < 1.
