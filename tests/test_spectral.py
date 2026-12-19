"""CPU checks for the optional 40 kHz spectral objective."""
import pytest
import torch

from training import spectral


def _tone(hz=330):
    return .2 * torch.sin(2 * torch.pi * hz * torch.arange(12800) / 40000)[None]


@pytest.mark.parametrize("level", [0., 1e-8, 1.])
def test_matching_inputs_and_silence(level):
    target = _tone() * level
    fake = target[:, None].clone().requires_grad_()
    loss = spectral.multiresolution_loss(fake, target)
    assert loss.ndim == 0 and loss.item() == 0.
    loss.backward()
    assert torch.isfinite(fake.grad).all()
    assert not torch.count_nonzero(fake.grad)


def test_gradient_and_underflow_after_inference():
    spectral._window.cache_clear()
    with torch.inference_mode():
        spectral.multiresolution_loss(_tone(), _tone())
    target = torch.cat((_tone(), _tone()*0, _tone(400))).requires_grad_()
    fake = torch.cat((_tone(390), _tone()*1e-6, _tone(200)*0)).requires_grad_()
    loss = spectral.multiresolution_loss(fake, target[:, None])
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert target.grad is None
    assert torch.isfinite(fake.grad).all() and fake.grad[0].abs().max() > 0
    assert fake.grad[1].abs().max() < 1.


def test_example_mean_and_magnitude_invariance():
    a, b = _tone(), _tone(550)
    fn = spectral.multiresolution_loss
    assert fn(a, -a).item() == 0
    assert fn(a, b) > fn(a, a * .99)
    batch = fn(torch.cat((a, b)), torch.cat((a, a)))
    torch.testing.assert_close(batch, fn(b, a) / 2)


def test_multiple_scales_and_determinism(monkeypatch):
    calls = []
    stft = torch.stft

    def spy(y, **kwargs):
        calls.append(kwargs["n_fft"])
        return stft(y, **kwargs)

    monkeypatch.setattr(torch, "stft", spy)
    state = torch.get_rng_state()
    a, b = _tone(), _tone(440)
    loss = spectral.multiresolution_loss(a, b)
    assert sorted(calls) == sorted(2 * spectral.FFT_SIZES)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(loss, spectral.multiresolution_loss(a, b))


@pytest.mark.parametrize("shape", [(12800,), (1, 2, 12800), (0, 12800), (1, 2048), (1, 12801)])
def test_unmatched_or_invalid_shape(shape):
    with pytest.raises(ValueError):
        spectral.multiresolution_loss(torch.zeros(shape), _tone())
