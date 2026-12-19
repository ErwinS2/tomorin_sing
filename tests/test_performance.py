"""CPU integration checks for the optional source and whole-phrase paths."""
import pytest
import torch
from torch import nn

from cover import conditioner, harmonic, performance as perf, silk, silk_ab
from vendor.rvc import models


@pytest.fixture
def model():
    previous = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(2)
        torch.random.default_generator.manual_seed(431)
        try:
            # Keep the actual v2 prior, posterior, flow, GeneratorNSF and 40k hop.
            trunk = models.SynthesizerTrnMs768NSFsid(
                17, perf.SEGMENT, 192, 16, 32, 2, 1, 3, 0., "2",
                [3, 5], [(1, 3), (1, 3)], [20, 20], 8, [40, 40],
                2, 4, 40000, is_half=False)
            conditioner.attach(trunk, "pitch")
            silk.attach(trunk)
            control = trunk.dec.control
            for head in (control.source, control.film, control.natural, control.dynamics):
                nn.init.normal_(head.weight, std=.06)
            yield perf.Performance(trunk).eval()
        finally:
            torch.set_num_threads(previous)


def example(frames=32):
    lengths = torch.tensor([frames-4, frames])
    hz = torch.tensor([220., 580.])[:, None].expand(2, frames).clone()
    hz[0, 12:16] = 0
    hz[0, -4:] = 0
    phone = torch.randn(2, frames, 768)
    pitch = torch.where(hz > 0, 110, 1)
    sid = torch.tensor([0, 1])
    acoustic = torch.zeros(2, frames, 3)
    acoustic[..., 1] = hz > 0
    cues = torch.zeros(2, frames, 4)
    cues[..., 0] = torch.linspace(0, 1, frames)
    cues[..., 1] = .82
    cues[:, -12:, 2] = 1.
    cues[..., 3] = .8
    return phone, lengths, pitch, hz, sid, acoustic, cues


def test_disabled_paths_match_d_plus_three_exactly_with_nonzero_heads(model):
    phone, lengths, pitch, hz, sid, acoustic, cues = example()
    args = phone, lengths, pitch, hz, sid
    options = dict(acoustic=acoustic, noise_scale=.48)
    for layer in (*model.planner.banks, model.planner.state, model.planner.arc):
        nn.init.normal_(layer.weight, std=.05)
    seed = torch.get_rng_state()
    reference = silk_ab.Variant(model.trunk, "gaps").infer(*args, **options)[0]
    after = torch.get_rng_state()
    torch.set_rng_state(seed)
    wave, path = model.infer(*args, **options, cues=cues, controls=perf.Controls(0., 0.))
    assert torch.equal(wave, reference)
    assert torch.equal(after, torch.get_rng_state())
    assert not path.gains.any() and not path.gain_db.any()


@torch.no_grad()
def test_source_and_expression_have_independent_controls_and_preserve_silence(model):
    phone, lengths, _, hz, _, acoustic, cues = example()
    z = torch.randn(2, 192, hz.size(1))
    g = torch.randn(2, 4, 1)
    seed = torch.get_rng_state()

    def decode(source, expression):
        torch.set_rng_state(seed)
        wave, _, path = model.decode(z, hz, phone, lengths, g, acoustic, cues,
                                     perf.Controls(source=source, expression=expression))
        assert torch.isfinite(wave).all()
        assert ((0 <= path.state) & (path.state <= 1)).all()
        for value in (path.register, path.state, path.gains, path.gain_db):
            assert not value.transpose(1, 2)[hz == 0].any()
        return wave, path

    original, _ = decode(0, 0)
    after = torch.get_rng_state()
    source, s = decode(1, 0)
    assert torch.equal(after, torch.get_rng_state())
    expression, e = decode(0, 1)
    both, b = decode(1, 1)
    assert s.gains.any() and not s.gain_db.any()
    assert e.gain_db.any() and not e.gains.any()
    assert torch.equal(e.gain_db, b.gain_db)
    assert torch.equal(e.state, b.state)
    assert (b.gain_db[:, :, 8] > 0).all()
    assert (b.gain_db[:, :, -9] < 0).all()
    assert perf.Controls(expression=0).guide_weight == pytest.approx(.74)
    assert perf.Controls().guide_weight == pytest.approx(.24)
    for a, other in ((original, source), (original, expression), (source, expression),
                     (source, both), (expression, both)):
        assert not torch.equal(a, other)

    # The baseline still synthesizes unvoiced noise. Preserve that exact signal.
    hz.zero_()
    assert torch.equal(decode(0, 0)[0], decode(1, 1)[0])


def test_registers_blend_continuously_including_near_c4():
    hz = torch.linspace(140, 850, 7101).unsqueeze(0)
    mix = perf.register_mix(hz)
    assert mix.shape == (1, 3, hz.size(1))
    torch.testing.assert_close(mix.sum(dim=1), torch.ones_like(hz))
    assert mix.min() >= 0 and mix.diff(dim=-1).abs().max() < .003
    assert mix.argmax(dim=1)[0, [0, 2200, -1]].tolist() == [0, 1, 2]
    assert not perf.register_mix(torch.zeros(1, 4)).any()


def test_training_crop_preserves_full_context_and_all_new_branches_receive_gradients(model):
    model.train()
    # At step zero the output heads intentionally hide the randomly initialized GRU.
    planner = model.planner
    for layer in (planner.state, planner.arc, *planner.banks):
        nn.init.normal_(layer.weight, std=.04)
    n = perf.SEGMENT + 17
    phone, lengths, pitch, hz, sid, acoustic, cues = example(n)
    phone.requires_grad_()
    spec = torch.rand(2, 17, n)
    starts = torch.tensor([6, 9])

    def choose(draw, limits):
        assert draw.shape == lengths.shape
        assert torch.equal(limits, lengths - perf.SEGMENT + 1)
        return starts

    wave, ids, mask, latent, aux, path = model(phone, lengths, pitch, hz, spec, sid,
                                                acoustic, cues, choose)
    assert torch.equal(ids, starts)
    assert wave.shape == (2, 1, perf.SEGMENT * harmonic.HOP)
    assert path.state.shape == (2, 3, n) and path.gain_db.shape == (2, 1, n)
    assert mask.shape == (2, 1, n) and all(a.shape == (2, 192, n) for a in latent)
    for i, start in enumerate(starts.tolist()):
        assert torch.equal(aux[3][i], hz[i, start:start + perf.SEGMENT])
    (wave*torch.randn_like(wave)).mean().backward()
    for param in (planner.phone[1].weight, planner.context.weight_ih_l0,
                  planner.context.weight_ih_l0_reverse, planner.state.weight,
                  planner.arc.weight, *(b.weight for b in planner.banks),
                  model.air.taps, model.air.gains, model.trunk.dec.control.source.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum() > 0
    # A waveform-only loss must see real context on both sides through the
    # bidirectional planner. Padding must never influence a real phrase.
    for i, start in enumerate(starts.tolist()):
        assert phone.grad[i, :start].abs().sum() > 0
        assert phone.grad[i, start+perf.SEGMENT:lengths[i]].abs().sum() > 0
        assert not phone.grad[i, lengths[i]:].any()


@pytest.mark.parametrize("kwargs", [dict(source=1.1), dict(expression=-.01), dict(follow=2.),
                                    dict(vibrato=float("nan")), dict(release=3.)])
def test_controls_reject_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        perf.Controls(**kwargs)


@torch.no_grad()
def test_last_voiced_frames_are_invariant_to_batch_padding(model):
    phone, lengths, _, hz, _, acoustic, cues = example(119)
    n = int(lengths[0])
    # A padding frame is different from a real pause. Place a sustained vowel
    # at the end and deliberately vary the values beyond its true endpoint.
    z = torch.randn(2, 192, hz.size(1))
    hz[0, n:] = 700.
    for layer in (*model.planner.banks, model.planner.state, model.planner.arc):
        nn.init.normal_(layer.weight, std=.08)
    ctl = perf.Controls()
    a, p, ca = model.curves(z, hz, phone, lengths, acoustic, cues, ctl)
    b, q, cb = model.curves(z[:1,:,:n], hz[:1,:n], phone[:1,:n], lengths[:1],
                            acoustic[:1,:n], cues[:1,:n], ctl)
    for left, right in zip((*a, p.state, p.gains, p.gain_db, ca),
                           (*b, q.state, q.gains, q.gain_db, cb), strict=True):
        torch.testing.assert_close(left[:1,:,:n], right)
        assert not left[0,:,n:].any()
    assert p.state[0, 0, n-1] > .5


def test_future_export_loader_round_trip_on_tiny_network(model, tmp_path, monkeypatch):
    from training import performance_train as pt
    from cover.performance_infer import load_trained
    config = [17, perf.SEGMENT, 192, 16, 32, 2, 1, 3, 0., "2",
              [3, 5], [[1, 3], [1, 3]], [20, 20], 8, [40, 40], 2, 4, 40000]
    monkeypatch.setattr(pt, "CONFIG", config)
    path = tmp_path / "fixture.pth"
    with pytest.raises(ValueError):
        pt.export(model, path, 0, 0)
    assert not path.exists()
    pt.export(model, path, 1, 1)
    loaded, sr = load_trained(path, "cpu")
    assert sr == 40000 and not hasattr(loaded.trunk, "enc_q") and not loaded.training
    phone, lengths, pitch, hz, sid, acoustic, cues = example(36)
    wave, _ = loaded.infer(phone, lengths, pitch, hz, sid, acoustic=acoustic,
                           cues=cues, controls=perf.Controls())
    assert wave.shape == (2, 1, 36*400) and torch.isfinite(wave).all()
