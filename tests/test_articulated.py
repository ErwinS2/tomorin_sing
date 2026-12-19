import torch
import pytest

from cover.articulated import ArticulatedVoice, Articulation, Switches, stft5, istft5, details
from training.articulated_train import compare_paths


def test_subframes_have_exact_boundaries_and_reconstruct():
    for n in (400, 32000, 32600):
        x = torch.randn(2, 1, n, requires_grad=True)
        spectra = stft5(x)
        assert spectra.shape == (2, 257, n // 200)
        y = istft5(spectra)
        torch.testing.assert_close(y, x, atol=2e-6, rtol=1e-5)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
    with pytest.raises(ValueError):
        stft5(torch.zeros(1, 1, 410))


def test_silent_input_cannot_invent_sound_and_does_not_leak_padding():
    x = torch.zeros(2, 1, 32000)
    hz = torch.zeros(2, 80)
    hz[1, 18:] = 430.
    detail = details(x, hz)
    assert detail.shape == (2, 9, 160)
    assert torch.isfinite(detail).all()
    assert not detail[:, [1, 4, 5]].count_nonzero()
    raw = torch.randn_like(x)
    out, changes = Articulation()(raw, torch.randn(2, 192, 80), detail, Switches())
    assert not changes.count_nonzero()
    assert torch.equal(out, raw)
    with pytest.raises(ValueError):
        details(x, hz[:, :-1])


def test_frozen_zero_initial_heads_are_transparent_outside_attacks():
    x = torch.randn(1, 1, 8000)
    aux = torch.zeros(1, 9, 40)
    aux[:, :2] = 1.
    aux[:, 7:] = -1.
    net = Articulation()
    context = torch.randn(1, 192, 20)
    y, curves = net(x, context, aux, Switches())
    assert torch.equal(x, y) and not curves.count_nonzero()
    aux[:, 5, 16:19] = 1.
    y, curves = net(x, context, aux, Switches())
    assert torch.count_nonzero(curves[:, 3:, 16:19])
    assert not curves[:, :3].count_nonzero()
    assert torch.equal(y[..., :2200], x[..., :2200])
    assert torch.equal(y[..., 5000:], x[..., 5000:])
    bypass, _ = net(x, context, aux, Switches(consonant=False))
    assert torch.equal(x, bypass)
    silent, _ = net(x * 0, context, aux, Switches())
    assert not silent.count_nonzero()


def test_timing_is_local_and_switchable_on_odd_frame_count():
    phone = torch.arange(7.).view(1, -1, 1)
    cues = torch.zeros(1, 9, 14)
    cues[:, 4, 4:6] = 1.
    bypass = ArticulatedVoice.content(None, phone, cues, Switches(timing=False))
    assert torch.equal(bypass, phone)
    out = ArticulatedVoice.content(None, phone, cues, Switches())
    assert (out != phone).flatten().nonzero().tolist() == [[2]]


def test_prior_training_targets_are_detached_and_both_paths_learn():
    shape = (1, 1, 32000)
    ref, post, prior = [torch.randn(shape, requires_grad=True) for _ in range(3)]
    d = details(ref, torch.full((1, 80), 410.))
    assert not d.requires_grad
    losses = compare_paths(ref, post, prior, d)
    (losses["prior_fit"] + losses["prior_timing"]).backward()
    assert post.grad is None and ref.grad is None
    assert torch.isfinite(prior.grad).all() and prior.grad.abs().sum() > 0
    terms = compare_paths(ref, post, None, d)
    assert terms["prior_fit"] == 0 and terms["prior_timing"] == 0
    sum(terms.values()).backward()
    assert torch.isfinite(post.grad).all() and post.grad.abs().sum() > 0
    assert ref.grad is None
