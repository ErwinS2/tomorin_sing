"""CPU regressions for the four silk variants, without weights or training data."""
import pytest
import torch
from torch import nn

from cover import conditioner, harmonic as h, silk
from training import engine, silk_train
from vendor.rvc import models


@pytest.fixture(autouse=True)
def reproducible_cpu():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(204)
        torch.set_num_threads(2)
        try:
            yield
        finally:
            torch.set_num_threads(previous)


def base():
    return models.GeneratorNSF(192, "2", [3, 5], [(1, 3), (1, 3)], [20, 20],
                               8, [40, 40], gin_channels=4, sr=40000)


class TinySynth(nn.Module):
    """Keep the actual decoder and conditioner, omitting the large encoders."""
    def __init__(self, *config, is_half=False):
        super().__init__()
        self.dec = base()
        self.enc_q = nn.Linear(1, 1)
        self.enc_p = nn.Identity()
        self.enc_p.hidden_channels = 192

    def remove_weight_norm(self):
        self.dec.remove_weight_norm()


def nonzero_heads(control):
    # The production heads start at zero, which can hide a missing branch.
    for layer in (control.source, control.film, control.natural):
        nn.init.normal_(layer.weight, std=.08)
        nn.init.normal_(layer.bias, std=.08)


@torch.no_grad()
def test_a_loads_old_natural_exactly_and_d_requires_its_own_weights(monkeypatch):
    net = TinySynth()
    conditioner.attach(net, "pitch")
    h.attach(net)
    del net.enc_q
    nonzero_heads(net.dec.control)
    net.dec.control.rich[-1].bias.fill_(.8)
    checkpoint = dict(**conditioner.metadata(net), version="v2", f0=1,
                      config=engine.CONFIG, harmonic_version=h.VERSION, weight=net.state_dict())
    monkeypatch.setattr(models, "SynthesizerTrnMs768NSFsid", TinySynth)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: checkpoint)
    old, _ = h.load_synth("old", "cpu", "natural")
    new, rate = silk.load_synth("old", "cpu", "natural")
    assert rate == 40000 and not hasattr(new.dec.control, "rich")
    z, g = torch.randn(2, 192, 16), torch.randn(2, 4, 1)
    hz = torch.stack((torch.linspace(120, 700, 16), torch.full((16,), 245.)))
    hz[1, 4:7] = 0
    before = torch.get_rng_state()
    reference = old.dec(z, hz, g)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    assert torch.equal(new.dec(z, hz, g), reference)
    assert torch.equal(after, torch.get_rng_state())
    for mode in ("joint", "rich"):
        with pytest.raises(ValueError):
            silk.load_synth("old", "cpu", mode)


def test_joint_export_and_reload_do_not_accept_reference_modes(monkeypatch):
    net = TinySynth()
    conditioner.attach(net, "pitch")
    silk.attach(net)
    checkpoint = {}
    monkeypatch.setattr(engine, "_save", lambda path, state: checkpoint.update(state))
    monkeypatch.setattr(silk_train, "digest", lambda path: "test")
    monkeypatch.setattr(models, "SynthesizerTrnMs768NSFsid", TinySynth)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: checkpoint)
    silk_train.export(net, 1, 7)
    assert not any(k.startswith("enc_q.") for k in checkpoint["weight"])
    assert checkpoint["factors"] == list(silk.FACTORS)
    restored, _ = silk.load_synth("joint", "cpu", "joint")
    assert restored.dec.mode == "joint" and not restored.training
    assert torch.equal(restored.dec.control.periodicity.weight,
                       net.dec.control.periodicity.weight.half().float())
    for mode in ("natural", "clean", "smooth"):
        with pytest.raises(ValueError):
            silk.load_synth("joint", "cpu", mode)


@torch.no_grad()
def test_b_only_changes_periodic_and_noise_channels_c_only_smooths_controls():
    control = silk.Control(False)
    nonzero_heads(control)
    hz = torch.tensor([[220.] * 10 + [0.] * 3 + [660.] * 10])
    z = torch.randn(1, 192, hz.size(1))
    a, b, c = (control(z, hz, mode) for mode in ("natural", "clean", "smooth"))
    for i in (0, 4, 5, 6):
        assert torch.equal(a[i], b[i]) and torch.equal(a[i], c[i])
    assert torch.equal(a[1][:, 1:8], b[1][:, 1:8])
    assert torch.equal(a[2], b[2]) and torch.equal(a[3][:, :8], b[3][:, :8])
    voiced = a[5] > 0
    for delta in (b[1][:, :1] - a[1][:, :1], a[1][:, 8:] - b[1][:, 8:],
                  a[3][:, 8:] - b[3][:, 8:]):
        assert (delta[voiced] > 0).all() and not delta[~voiced].any()
    for i in (1, 2, 3):
        assert torch.equal(c[i], silk.smooth_frames(a[i], a[5], a[6]))
        assert not torch.equal(c[i], a[i])


@torch.no_grad()
def test_c_crossfade_stays_on_voiced_side_and_reuses_noise():
    hz = torch.tensor([[0., 240., 240., 240., 0.]])
    fade = silk.fades(hz).reshape(5, h.HOP)
    assert (fade[[0, 2, 4]] == 1).all()
    assert fade[1, 0] == 0 and fade[1, -1] == 1 and (fade[1].diff() >= 0).all()
    assert torch.equal(fade[1], fade[3].flip(0))
    src = base().m_source
    weights = torch.randn(1, 9, 5) * h.stable(hz)
    before = torch.get_rng_state()
    ref = h.excitation(src, hz, weights).reshape_as(fade)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    actual = silk.excitation(src, hz, weights).reshape_as(fade)
    assert torch.equal(after, torch.get_rng_state())
    assert torch.equal(ref[fade == 1], actual[fade == 1])
    assert not torch.equal(ref[fade == 0], actual[fade == 0])


def test_high_register_smoothing_protects_glides_and_only_reduces_spikes():
    hz = torch.tensor([[220.] * 16, [660.] * 16, [220.] * 8 + [660.] * 8])
    conf, high = silk.context(hz)
    spike = torch.zeros_like(conf)
    spike[:, :, 8] = 1
    smoothed = silk.smooth_frames(spike, conf, high)[:, 0, 8]
    assert 0 < smoothed[1] < smoothed[0] < smoothed[2] <= 1
    t = torch.arange(hz.size(1) * h.HOP) / engine.SR
    wave = torch.sin(2 * torch.pi * 660 * t)
    wave[8*h.HOP:9*h.HOP] += torch.sin(2 * torch.pi * 1320 * t[8*h.HOP:9*h.HOP])
    delta = silk.suppress_spikes(wave[None, None], hz[1:2], conf[1:2], high[1:2])
    assert torch.isfinite(delta).all() and (delta <= 0).all()
    assert delta[0, 1, 8] < 0


def test_silence_and_unvoiced_frames_are_safe_for_all_variants():
    hz = torch.zeros(1, 16)
    z = torch.zeros(1, 192, 16)
    silence = torch.zeros(1, 1, 16 * h.HOP)
    assert not silk.suppress_spikes(silence, hz, *silk.context(hz)).any()
    shared = base()
    reference = silk.Decoder(shared, False)
    joint = silk.Decoder(shared, True)
    nonzero_heads(reference.control)
    nonzero_heads(joint.control)
    before = torch.get_rng_state()
    for mode in silk.MODES:
        decoder = joint if mode == "joint" else reference
        decoder.mode = mode
        torch.set_rng_state(before)
        out = decoder(z, hz)
        if mode == "natural":
            baseline = out.detach()
        assert torch.isfinite(out).all() and torch.equal(out, baseline)
    pred = torch.zeros(1, engine.FFT // 2 + 1, 16, requires_grad=True)
    losses = silk_train.objectives(joint.supervision, pred, torch.zeros_like(pred), silence, silence)
    assert torch.isfinite(torch.stack(losses)).all()
    assert all(losses[i].item() == 0 for i in (0, 2, 3, 4))
    sum(losses).backward()
    assert torch.isfinite(pred.grad).all() and not pred.grad.any()


@torch.no_grad()
def test_temporal_losses_skip_voicing_boundaries_but_detect_within_note_jumps():
    hz = torch.full((1, 24), 250.)
    hz[:, 11:13] = 0
    level, src, _, gains, gate, conf, high, dyn, period = silk.Control(True)(
        torch.zeros(1, 192, 24), hz, "joint")
    aux = (level, src, gains, hz, gate, conf, high, dyn, period)
    wave = torch.full((1, 1, 24 * h.HOP), .1)
    target = torch.ones(1, engine.FFT // 2 + 1, 24)
    pred = target.clone()
    # Change the relative level of H1 only when the singer pauses.
    fundamental = round(250 * engine.FFT / engine.SR)
    pred[:, fundamental, :12] = 3
    shape, _, d1, d2, _, _ = silk_train.objectives(aux, pred, target, wave, wave)
    assert shape > 0 and d1 == d2 == 0
    pred[:, fundamental, 5] = 1
    _, _, d1, d2, _, _ = silk_train.objectives(aux, pred, target, wave, wave)
    assert d1 > 0 and d2 > 0


def test_joint_objectives_have_finite_gradients_through_decoder():
    decoder = silk.Decoder(base().requires_grad_(False), True).train()
    z = torch.randn(2, 192, engine.SEGMENT, requires_grad=True)
    hz = torch.tensor([[220.], [650.]]).expand(2, engine.SEGMENT).clone()
    hz[0, 9:13] = 0
    fake = decoder(z, hz)
    assert fake.shape == (2, 1, engine.SEGMENT * h.HOP)
    real = .08 * torch.randn_like(fake)
    window = torch.hann_window(engine.FFT)
    pred = engine._spectrum(fake[:, 0], window)
    target = engine._spectrum(real[:, 0], window)
    losses = silk_train.objectives(decoder.supervision, pred, target, real, fake)
    assert len(losses) == 6 and torch.isfinite(torch.stack(losses)).all()
    for derivative in losses[2:4]:
        grad, = torch.autograd.grad(derivative, pred, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    sum(losses).backward()
    ctl = decoder.control
    for parameter in (z, ctl.level.weight, ctl.source.weight, ctl.natural.weight, ctl.film.weight,
                      ctl.phrase[-1].weight, ctl.dynamics.weight, ctl.periodicity.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
