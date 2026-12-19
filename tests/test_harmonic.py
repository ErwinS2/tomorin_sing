"""CPU checks of the multi-harmonic branch without loading any training assets."""
import math
from types import SimpleNamespace

import pytest
import torch

from cover import harmonic as h
from vendor.rvc.models import GeneratorNSF, SourceModuleHnNSF


@pytest.fixture(autouse=True)
def reproducible_cpu():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(203)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.fixture
def base():
    # Exercise the real generator, but with fewer channels, upsamplers and kernels.
    return GeneratorNSF(192, "2", [3, 5], [(1, 3), (1, 3)], [20, 20], 8,
                        [40, 40], gin_channels=4, sr=40000).eval()


def test_partial_phase_follows_continuous_cycles_through_pitch_changes_and_gaps():
    hz = torch.tensor([[123.4, 331.7, 0., 0., 800.25, 310.1],
                       [0., 76.5, 331., 531.4, 1050., 0.]])
    state = torch.get_rng_state()
    bank = h.oscillators(hz)
    assert torch.equal(state, torch.get_rng_state())
    assert bank.shape == (2, 7, 6 * 400)
    # Independent sample-by-sample phase integral. No phase reset on a new frame.
    turns = hz.double().repeat_interleave(400, dim=1).cumsum(1) / 40000
    orders = torch.arange(2, 9)[None, :, None]
    reference = torch.sin(2 * math.pi * turns[:, None] * orders)
    torch.testing.assert_close(bank, reference.float(), rtol=0, atol=.0002)


def test_gate_and_interpolation_preserve_unvoiced_excitation_and_original_noise():
    hz = torch.full((2, 32), 233.)
    hz[0, [0, 9, 19, 20, 21, 26]] = torch.tensor([0., 0., 69., 0., 0., 1051.])
    hz[1] = 0
    gate = h.stable(hz)
    assert gate.shape == (2, 1, 32) and torch.all((gate >= 0) & (gate <= 1))
    assert not gate[1].any() and not gate[:, :, [0, -1]].any()
    assert not gate[0, 0, 8:11].any() and not gate[0, 0, 18:23].any()
    src = SourceModuleHnNSF(40000, is_half=False).eval()
    weights = gate * torch.randn(2, 9, 32).tanh()
    protected = ((hz < 70) | (hz > 1050)).repeat_interleave(h.HOP, dim=1)[:, None]
    state = torch.get_rng_state()
    before = src(hz, h.HOP)[0].transpose(1, 2)
    after_source = torch.get_rng_state()
    torch.set_rng_state(state)
    actual = h.excitation(src, hz, weights)
    assert torch.equal(after_source, torch.get_rng_state())
    assert torch.equal(actual[protected], before[protected])
    assert not torch.equal(actual[~protected], before[~protected])
    processed = h.synthesize(actual, hz, torch.full_like(weights, 3.), gate)
    assert torch.equal(processed[protected], actual[protected])


def test_learned_excitation_and_feature_modulation_respect_the_voicing_mask():
    control = h.Control().eval()
    hz = torch.tensor([[0., 69., 220., 220., 220., 220., 220., 220., 220., 0., 1100.]])
    z = torch.randn(1, 192, hz.shape[1])
    with torch.no_grad():
        for layer in (control.source, control.film, control.natural, control.rich[-1]):
            layer.bias.fill_(20.)
        _, source, film, natural, rich, gate = control(z, hz)
    assert torch.equal(gate, h.stable(hz)) and gate.max() == 1
    torch.testing.assert_close(source, gate.expand_as(source))
    torch.testing.assert_close(film, .15 * gate.expand_as(film))
    assert natural.max() <= 2 and rich.max() <= 8


def test_overlap_add_applies_uniform_db_gain_without_time_shift_or_ripple():
    hz = torch.full((2, 17), 350.)
    x = torch.randn(2, 1, 17*h.HOP)
    gains = torch.zeros(2, 9, 17)
    gate = h.stable(hz)
    assert torch.equal(h.synthesize(x, hz, gains, gate), x)
    gains.fill_(20*math.log10(2))
    y = h.synthesize(x, hz, gains, gate)
    assert y.shape == x.shape and torch.isfinite(y).all()
    center = slice(4*h.HOP, -4*h.HOP)
    torch.testing.assert_close(y[..., center], 2*x[..., center], atol=2e-6, rtol=1e-6)


def test_second_harmonic_and_residual_gain_have_separate_frequency_targets():
    hz = torch.full((3, 24), 250.)
    cycles = torch.arange(24*h.HOP, dtype=torch.float64) / 40000
    frequencies = torch.tensor([250., 500., 4000.])[:, None]
    x = torch.sin(2*math.pi*(cycles*frequencies)).float()[:, None]
    gains = torch.zeros(3, 9, 24)

    def ratios(channel):
        gains.zero_()
        gains[:, channel] = 6.
        y = h.synthesize(x, hz, gains, h.stable(hz))
        mid = slice(4*h.HOP, -4*h.HOP)
        return y[..., mid].norm(dim=-1).flatten() / x[..., mid].norm(dim=-1).flatten()

    fundamental, second, high = ratios(1)
    assert second > 1.7
    assert abs(fundamental-1) < .001 and abs(high-1) < .001
    assert ratios(8)[2] == pytest.approx(10**.3, abs=.001)


@pytest.mark.parametrize("frames", [1, 19])
def test_zero_initialization_matches_unmodified_rvc_in_both_modes(base, frames):
    decoder = h.HarmonicDecoder(base).eval()
    x, cond = torch.randn(2, 192, frames), torch.randn(2, 4, 1)
    hz = torch.linspace(120., 640., frames).repeat(2, 1)
    hz[0, ::4] = 0
    start = torch.get_rng_state()
    with torch.no_grad():
        expected = base(x, hz, g=cond)
        end = torch.get_rng_state()
        for mode in ("natural", "rich"):
            torch.set_rng_state(start)
            decoder.mode = mode
            y = decoder(x, hz, g=cond)
            assert y.shape == (2, 1, frames*400)
            assert torch.equal(y, expected) and torch.equal(end, torch.get_rng_state())
            assert decoder.supervision is None


def test_rich_head_changes_only_rich_mode_and_backprop_is_finite(base):
    decoder = h.HarmonicDecoder(base.requires_grad_(False)).train()
    x = torch.randn(2, 192, 18, requires_grad=True)
    hz = torch.tensor([[220.]*18, [550.]*18])
    state = torch.get_rng_state()
    with torch.no_grad():
        before = decoder(x, hz)
        decoder.control.rich[-1].bias.fill_(.2)
        torch.set_rng_state(state)
        assert torch.equal(before, decoder(x, hz))
    decoder.mode = "rich"
    torch.set_rng_state(state)
    y = decoder(x, hz)
    assert not torch.equal(before, y)
    level, source, natural, rich, pitch, gate = decoder.supervision
    assert pitch is hz and level.shape == gate.shape == (2, 1, 18)
    assert source.shape == natural.shape == rich.shape == (2, 9, 18)
    assert torch.all((level >= 0) & (level <= 1))
    assert torch.all(rich.abs() <= 8) and torch.all(natural.abs() <= 2)
    (y.square().mean() + level.mean()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    control = decoder.control
    for head in (control.level, control.source, control.film, control.natural, control.rich[-1]):
        assert torch.isfinite(head.weight.grad).all() and head.weight.grad.norm() > 0
    assert all(p.grad is None for p in base.parameters())


def test_attach_rejects_incompatible_or_duplicate_decoders(base):
    net = SimpleNamespace(conditioning="energy", dec=base)
    with pytest.raises(ValueError):
        h.attach(net)
    net.conditioning = "pitch"
    base.upp = 320
    with pytest.raises(ValueError):
        h.attach(net)
    base.upp = 400
    assert h.attach(net) is net and net.dec.base is base
    with pytest.raises(ValueError):
        h.attach(net)
    x, hz = torch.zeros(1, 192, 4), torch.zeros(1, 4)
    with pytest.raises(ValueError):
        net.dec(x, hz[:, :-1])
    with pytest.raises(ValueError):
        net.dec(x, hz, n_res=3)
    net.dec.mode = "unknown"
    with pytest.raises(ValueError):
        net.dec(x, hz)
    with pytest.raises(ValueError):
        h.load_voice(None, None, "cpu", .5, "natural")
