"""CPU tests with the real RVC excitation, independent of voice checkpoints."""
import pytest
import torch

from cover import harmonic as h, silk
from cover.air_source import AirSource
from vendor.rvc.models import SourceModuleHnNSF


@pytest.fixture
def src():
    old = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        try:
            torch.random.default_generator.manual_seed(8731)
            source = SourceModuleHnNSF(40000, is_half=False)
            with torch.no_grad():
                source.l_linear.weight.fill_(1)
                source.l_linear.bias.zero_()
            yield source
        finally:
            torch.set_num_threads(old)


def inputs():
    hz = torch.tensor([[0., 0., 210., 220., 225., 220., 0., 0., 470., 440.],
                       [500., 0., 270., 0., 0., 247., 247., 247., 247., 0.]])
    return hz, torch.randn(2, 9, 10) * h.stable(hz), torch.rand(2, 3, 10)


@torch.inference_mode()
@pytest.mark.parametrize("strength", [0., .5, 1.])
def test_bypass_consonants_boundaries_and_rng_match_silk(src, strength):
    hz, weights, state = inputs()
    before = torch.get_rng_state()
    ref = silk.excitation(src, hz, weights)
    ref2 = silk.excitation(src, hz, weights)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    module = AirSource().eval()
    actual = module(src, hz, weights, state, strength=strength)
    following = silk.excitation(src, hz, weights)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(following, ref2)
    assert actual.shape == (2, 1, 10*h.HOP) and torch.isfinite(actual).all()
    unchanged = (hz[:, :, None] == 0) | (silk.fades(hz).reshape(2, 10, h.HOP) == 0)
    assert torch.equal(ref.view_as(unchanged)[unchanged], actual.view_as(unchanged)[unchanged])
    assert torch.equal(ref, actual) == (strength == 0)
    torch.set_rng_state(before)
    assert torch.equal(actual, module(src, hz, weights, state, strength=strength))


def test_silence_and_single_frame(src):
    module = AirSource()
    for f in [0., 220.]:
        hz = torch.full((1, 1), f)
        state = torch.ones(1, 3, 1)
        weights = torch.zeros(1, 9, 1)
        seed = torch.get_rng_state()
        result = module(src, hz, weights, state)
        assert result.shape == (1, 1, h.HOP) and torch.isfinite(result).all()
        if not f:
            torch.set_rng_state(seed)
            assert torch.equal(result, silk.excitation(src, hz, weights))


@torch.no_grad()
def test_firm_bass_strengthens_only_coherent_part_and_breath_is_continuous(src):
    # At 200 Hz there are exactly two cycles per hop. Invert the test source's
    # tanh so a change in periodic gain cannot masquerade as filtered noise.
    hz = torch.full((1, 60), 200.)
    weights = torch.zeros(1, 9, 60)
    mod = AirSource()
    seed = torch.get_rng_state()
    ref = silk.excitation(src, hz, weights).atanh()
    phase = torch.arange(1, h.HOP + 1) * (2*torch.pi*200/40000)
    sine = phase.sin().repeat(60).view_as(ref)

    def residual(v, b, effort):
        torch.set_rng_state(seed)
        state = torch.tensor([v, b, effort], dtype=hz.dtype)[None, :, None].expand(1, 3, 60)
        return mod(src, hz, weights, state).atanh() - ref

    assert not residual(0, 1, 1).any()
    firm = residual(1, 0, 1)
    assert torch.allclose(firm, sine*.0065, atol=1e-6)
    breath = residual(1, 1, 1)
    rest = breath + sine*.007
    assert .003 < rest.std() < .006
    assert torch.allclose(residual(1, .5, 1), (firm+breath)/2, atol=1e-6)
    assert torch.allclose(residual(.25, 1, 1), breath*.25, atol=1e-6)
    power = torch.fft.rfft(rest.flatten()).abs().square()
    freq = torch.fft.rfftfreq(rest.numel(), 1/40000)
    assert power[(freq > 1000) & (freq < 7000)].sum() > .9 * power.sum()
    # The private stream must not be a scaled copy of the existing generator noise.
    old_noise = ref - .1*sine
    assert torch.nn.functional.cosine_similarity(old_noise, rest, dim=-1).abs().max() < .05


def test_air_filter_and_controls_receive_gradients_and_roundtrip(src):
    module = AirSource()
    hz, weights, state = inputs()
    weights.requires_grad_(True)
    state.requires_grad_(True)
    seed = torch.get_rng_state()
    out = module(src, hz, weights, state)
    (out * torch.randn_like(out)).mean().backward()
    for param in (*module.parameters(), weights, state, src.l_linear.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()
    assert (state.grad.abs().sum((0, 2)) > 0).all()
    with torch.no_grad():
        module.taps.normal_()
        module.gains.fill_(.2)
        restored = AirSource()
        restored.load_state_dict(module.state_dict(), strict=True)
        torch.set_rng_state(seed)
        changed = module(src, hz, weights, state)
        torch.set_rng_state(seed)
        assert torch.equal(changed, restored(src, hz, weights, state))
        assert not torch.equal(changed, out)


def test_shape_and_strength_guards(src):
    hz, weights, state = inputs()
    module = AirSource()
    with pytest.raises(ValueError):
        module(src, hz, weights, state[:, :2])
    with pytest.raises(ValueError):
        module(src, hz, weights[:, :, :-1], state)
    with pytest.raises(ValueError):
        module(src, hz, weights, state, strength=float("nan"))
