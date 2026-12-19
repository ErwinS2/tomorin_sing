"""CPU phase, source ablation, gradient and folded-harmonic checks."""
import pytest
import torch

from cover import harmonic as h
from cover.air_source import AirSource
from cover.phase_source import antialias_tanh, excite, frame_phase
from vendor.rvc.models import SourceModuleHnNSF


@pytest.fixture
def source():
    old = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        torch.random.default_generator.manual_seed(144)
        try:
            src = SourceModuleHnNSF(40000, is_half=False)
            with torch.no_grad():
                src.l_linear.weight.fill_(1.)
                src.l_linear.bias.zero_()
            yield AirSource(), src
        finally:
            torch.set_num_threads(old)


@pytest.mark.parametrize("strength", [0., .5, 1.])
def test_unvoiced_samples_and_random_stream_are_unchanged(source, strength):
    air, src = source
    hz = torch.tensor([[0., 231., 248., 0., 0., 481., 0.], [202., 0., 0., 0., 0., 0., 317.]])
    weights, state = torch.randn(2, 9, 7), torch.rand(2, 3, 7)
    onset = torch.ones(2, 1, 14)
    before = torch.get_rng_state()
    ref = air(src, hz, weights, state, strength=strength)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    y = excite(air, src, hz, weights, state, onset, frame_phase(hz)+.37, strength=strength)
    assert torch.equal(after, torch.get_rng_state())
    unvoiced = (hz[:, None] == 0).repeat_interleave(h.HOP, dim=-1)
    assert torch.equal(y[unvoiced], ref[unvoiced])
    assert torch.equal(y, ref) == (strength == 0)


def test_external_phase_matches_whole_synthesis_across_an_arbitrary_cut(source):
    air, src = source
    hz = torch.linspace(217., 285., 21)[None]
    phase = frame_phase(hz)
    assert phase[0, 0] == 0
    assert phase[0, 10] == pytest.approx(float((hz[:, :10].double().sum()/100) % 1))

    # Remove only the oscillator noise for the comparison. Keep nonzero H2–8.
    def coherent(f, offset):
        n = f.size(1)
        w = torch.full((1, 9, n), .3)
        w[:, 8] = 0
        before = torch.get_rng_state()
        noise = src.l_sin_gen(f, h.HOP)[2].transpose(1, 2)
        torch.set_rng_state(before)
        y = excite(air, src, f, w, torch.zeros(1, 3, n), torch.zeros(1, 1, 2*n), offset)
        return y.atanh() - noise

    ref = coherent(hz, None)[..., 10*h.HOP:]
    sliced = coherent(hz[:, 10:], phase[:, 10:])
    torch.testing.assert_close(ref, sliced, atol=1e-7, rtol=0)
    assert (ref - coherent(hz[:, 10:], None)).abs().max() > .02


def test_attack_relaxes_without_disturbing_the_breath_path(source):
    air, src = source
    hz = torch.full((1, 12), 200.)
    w = torch.zeros(1, 9, 12, requires_grad=True)
    state = torch.full((1, 3, 12), .5, requires_grad=True)
    onset = torch.zeros(1, 1, 24)
    before = torch.get_rng_state()
    flat = excite(air, src, hz, w, state, onset, None)
    torch.set_rng_state(before)
    onset = onset.clone()
    onset[..., 6:] = 1
    y = excite(air, src, hz, w, state, onset, None)
    delta = y.atanh() - flat.atanh()
    assert .002 < delta.abs().max() < .0062
    assert not delta[..., :800].any() and not delta[..., 2400:].any()
    y.square().mean().backward()
    for p in (air.gains, air.taps, w, state, src.l_linear.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_antialias_keeps_length_dc_and_sample_origin(source):
    for n in (1, 7, 401):
        x = torch.full((2, 1, n), .3, requires_grad=True)
        y = antialias_tanh(x)
        torch.testing.assert_close(y, x.tanh())
        y.square().sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    x = torch.zeros(1, 1, 401)
    x[..., 200] = 1
    y = antialias_tanh(x)
    assert y.argmax() == 200
    torch.testing.assert_close(y, y.flip(-1), atol=1e-6, rtol=0)


def test_antialias_reduces_folded_third_harmonic(source):
    # 9 kHz → 27 kHz folds to 13 kHz at 40 kHz. Use a coherent 100 ms FFT.
    t = torch.arange(-80, 4080, dtype=torch.float64) / 40000.
    x = (1.7 * torch.sin(2*torch.pi*9000*t))[None, None]
    def spectrum(y):
        return torch.fft.rfft(y[0, 0, 80:-80]).abs()
    ref, clean = spectrum(x.tanh()), spectrum(antialias_tanh(x))
    assert 20*torch.log10(clean[1300]/ref[1300]) < -45.
    assert abs(20*torch.log10(clean[900]/ref[900])) < .02
