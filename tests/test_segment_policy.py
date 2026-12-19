"""CPU tests for the F0-only high note sampling experiment."""
import numpy as np
import pytest
import torch

from training import engine
from training.segments import choose, Coverage, resolve_policy, SegmentBatch
from vendor.rvc.commons import slice_segments
from vendor.rvc.models import SynthesizerTrnMs768NSFsid


def test_uniform_default_and_explicit_checkpoint_migration():
    assert resolve_policy(None) == "uniform"
    assert resolve_policy(None, {}) == "uniform"
    assert resolve_policy("high") == "high"
    assert resolve_policy(None, {"segment_policy": "high"}) == "high"
    with pytest.raises(ValueError):
        resolve_policy("uniform", {"segment_policy": "high"})
    with pytest.raises(ValueError):
        resolve_policy("high", {})
    with pytest.raises(ValueError):
        resolve_policy("typo")


def test_one_uniform_draw_mixture_and_no_padding_leak():
    u = (torch.arange(10000) + .5) / 10000
    choices = torch.zeros(len(u), 12, dtype=torch.bool)
    choices[:, 8:] = True  # positions 10, 11 invalid for all these rows.
    starts = torch.full((len(u),), 10)
    state = torch.get_rng_state()
    result, ref = choose(u, starts, choices)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(ref, (u * starts).long())
    # 70% uniform across ten bins. The two preferred bins share another 30%.
    assert torch.bincount(result).tolist() == [700] * 8 + [2200, 2200]
    for mask in (torch.zeros_like(choices), torch.ones_like(choices)):
        assert torch.equal(choose(u, starts, mask)[0], ref)


def test_short_quiet_outlier_and_boundary_notes():
    f0 = torch.full((7, 80), 200.)
    f0[0, :12] = 523.25
    f0[1, -12:] = 660.
    f0[2, 14:25] = 620.  # 110 ms is too short
    f0[3:, :30] = 640.
    f0[4, :30] = 1001.
    f0[5, :30] = 523.24
    f0[6, :30] = 620.
    wave = torch.full((7, 80 * engine.HOP), .2)
    wave[3, :30 * engine.HOP] = .001
    wave[6].zero_()
    b = SegmentBatch(wave, f0, engine.SEGMENT, engine.HOP)
    assert torch.where(b.preferred[0])[0].tolist() == [0]
    assert torch.where(b.preferred[1])[0].tolist() == [48]
    assert not b.preferred[2:].any()
    ids = b.select(torch.tensor([.9, .004, .22, .25, .37, .47, .59]), torch.full((7,), 49))
    assert ids[:2].tolist() == [0, 48]
    assert torch.equal(ids[2:], b.original[2:])


def _tiny_model():
    # Exercise the actual inherited F0 forward with tiny, transparent layers.
    g = SynthesizerTrnMs768NSFsid.__new__(SynthesizerTrnMs768NSFsid)
    torch.nn.Module.__init__(g)
    g.segment_size = engine.SEGMENT
    g.emb_g = lambda ds: torch.zeros(len(ds), 1)
    def prior(phone, pitch, lengths, *, acoustic=None):
        # This control exercises the original prior, with both branches absent.
        assert acoustic is None
        return None, None, None
    g.enc_p = prior
    g.enc_q = lambda y, lens, g: (y, y, y, y)
    g.flow = lambda z, mask, g: z
    g.dec = lambda z, pitchf, g: torch.cat([z, pitchf[:, None]], dim=1)
    return g


def test_real_f0_forward_keeps_latent_pitch_and_target_aligned_and_rng_equal():
    g = _tiny_model()
    f0 = torch.full((32, 100), 190.)
    f0[:25, 70:] = 570.
    wave = torch.ones((len(f0), 100 * engine.HOP))
    lengths = torch.full((len(f0),), 100)
    z = torch.arange(100).expand(len(f0), 1, 100).float()
    args = (None, lengths, None, f0, z, lengths, lengths * 0)
    torch.manual_seed(2026)
    baseline, ids, *_ = g(*args)
    expected_rng = torch.get_rng_state()
    torch.manual_seed(2026)
    b = SegmentBatch(wave, f0, engine.SEGMENT, engine.HOP)
    out, actual, *_ = g(*args, segment_selector=b.select)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(ids, b.original)
    assert torch.equal(out, slice_segments(torch.cat([z, f0[:, None]], 1), actual, engine.SEGMENT))
    assert torch.equal(baseline[25:], out[25:])
    coverage = Coverage("high")
    coverage.add(b, actual)
    state = coverage.state()
    assert state["windows"] == 32 and state["changed"] > 0
    assert state["c5_frames"] > state["uniform_c5_frames"]
    assert state["c5_frames"] == int((out[:, 1] >= 523.25).sum())
    resumed = Coverage("high", state)
    resumed.add(b, actual)
    assert resumed.state() == {k: v * 2 for k, v in state.items()}


def test_checkpoint_policy_partial_epoch_resume_and_new_branch(tmp_path, monkeypatch):
    data, out, other = (tmp_path / n for n in ("features", "run", "branch"))
    (data / "train").mkdir(parents=True)
    for i in range(3):
        f0 = np.full(100, 200., "f")
        f0[-22:] = 560.
        np.savez(data / "train" / f"{i}.npz", audio=np.full(100 * engine.HOP, .1, "f"),
                 f0=f0, phone=np.zeros((100, 768), "f"))

    def net(*a, **kw):
        return torch.nn.Linear(1, 1)

    def step(g, d, opt_g, opt_d, batch, window, mel, defer, coverage):
        b = SegmentBatch(batch[0], batch[1], engine.SEGMENT, engine.HOP)
        draw, starts = torch.rand(len(batch[0])), batch[4] - engine.SEGMENT + 1
        ids = b.select(draw, starts) if coverage.policy == "high" else (draw * starts).long()
        coverage.add(b, ids)
        return np.zeros(4, "f")

    monkeypatch.setattr(engine, "_step", step)
    monkeypatch.setattr(engine, "_load_base", lambda *a: None)
    monkeypatch.setattr(engine, "SynthesizerTrnMs768NSFsid", net)
    monkeypatch.setattr(engine, "MultiPeriodDiscriminatorV2", net)
    opts = dict(epochs=1, batch_size=2, save_every=1, device="cpu")
    monkeypatch.setenv("RVC_SEGMENT_POLICY", "high")
    engine.train(data, out, None, None, max_steps=1, **opts)
    cp = out / "resume.pt"
    partial = torch.load(cp, weights_only=True, map_location="cpu")
    assert partial["segment_coverage"]["windows"] == 2
    monkeypatch.setenv("RVC_SEGMENT_POLICY", "uniform")
    with pytest.raises(ValueError, match="窗口策略"):
        engine.train(data, out, None, None, resume=True, **opts)
    monkeypatch.delenv("RVC_SEGMENT_POLICY")
    engine.train(data, out, None, None, resume=True, **opts)
    full = torch.load(cp, weights_only=True, map_location="cpu")
    assert full["segment_policy"] == "high"
    assert full["segment_coverage"]["windows"] == 3
    engine.train(data, other, None, None, initialize_from=cp, **opts)
    branch = torch.load(other / "resume.pt", weights_only=True, map_location="cpu")
    assert branch["segment_policy"] == "uniform"
    assert branch["parent"]["segment_policy"] == "high"
    assert branch["segment_coverage"]["windows"] == 3
