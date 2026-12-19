"""P0 inference path, with no reliance on local model weights or a GPU."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence

import sing
from cover import silk, full_separation
from cover.performance import Controls
from cover.stage06 import StageVoice
from cover.voiced_motion import adapt, configure, voiced_delta


def test_edge_report_includes_last_partial_frame_and_reverse_changes():
    from training.p0_motion import edge_summary
    hz = np.array([0, 0, 220, 220, 225, 225, 0, 440, 0, 0, 0, 0, 0], dtype="f")
    a = np.array([0,0,1,3,2,1,3,2,2,0,0,0,0,3])
    b = np.array([0,0,3,1,1,1,3,2,2,0,0,0,0,2])
    result = edge_summary(hz, {"A_code": a, "B_code": b})
    assert result["onsets"] == result["offsets"] == 2
    assert result["original_phantom"] == 4 and not result["corrected_phantom"]
    assert result["all"] == dict(reference=8, newly_detected=2, newly_missed=1,
                                 newly_matched=2, newly_unmatched=1)
    assert result["within_30ms"]["newly_detected"] == result["remaining"]["newly_detected"] == 1
    with pytest.raises(ValueError):
        edge_summary(hz[:-1], {"A_code": a, "B_code": b})


def model():
    trunk = nn.Module()
    trunk.conditioning = "pitch"
    trunk.dec = nn.Module()
    trunk.dec.mode = "joint"
    trunk.dec.control = silk.Control(True)
    return StageVoice(trunk).eval().requires_grad_(False)


def inputs(hz):
    b, n = hz.shape
    return (torch.randn(b, 192, n), hz, torch.randn(b, n, 768), torch.full((b,), n),
            torch.randn(b, n, 4), torch.rand(b, n, 4), Controls())


def flattened(result):
    local, path, gap = result
    return [*local, *vars(path).values(), gap]


def test_only_true_motion_passes_across_all_registers():
    x = torch.tensor([[0., 110., 220., 0., 330., 0., 880., 440., 0.]])
    v = x > 0
    p = torch.log2(x.clamp_min(70) / 330) * v
    delta = voiced_delta(p, v)
    torch.testing.assert_close(delta, torch.tensor([[0., 0., 1., 0., 0., 0., 0., -1., 0.]]))
    assert voiced_delta(p[:, :1], v[:, :1]).item() == 0.
    assert torch.equal(voiced_delta(p[:, None], v[:, None])[:, 0], delta)
    with pytest.raises(ValueError):
        voiced_delta(p, v[:, :3])


def test_original_keeps_state_rng_and_all_voiced_bit_exact():
    base = model()
    state = torch.get_rng_state()
    original = (None, base, 40000, None)
    plan = {}
    assert configure(original, plan, "legacy") is original
    new = configure(original, plan, "voiced")[1]
    assert torch.equal(state, torch.get_rng_state()) and new is not base
    assert plan["pitch_motion"]["mode"] == "voiced" and len(plan["pitch_motion"]["sha256"]) == 64
    assert new.state_dict().keys() == base.state_dict().keys()
    original_state = base.state_dict()
    for name, value in new.state_dict().items():
        assert torch.equal(value, original_state[name])
    assert not new.training and not any(p.requires_grad for p in new.parameters())
    args = inputs(torch.linspace(95, 880, 37).repeat(2, 1))
    a, b = flattened(base.curves(*args)), flattened(new.curves(*args))
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    with pytest.raises(ValueError):
        adapt(new)


def test_all_three_branches_mask_both_edges_but_keep_slides():
    net = adapt(model())
    seen = {}
    def record(key):
        def capture(module, args):
            seen[key] = args[0]
        return capture
    net.trunk.dec.control.context.register_forward_pre_hook(record("local"))
    net.planner.context.register_forward_pre_hook(record("phrase"))
    net.delivery.register_forward_pre_hook(record("delivery"))
    hz = torch.tensor([[0., 180., 0., 220., 243., 290., 0., 330., 0., 570., 0., 0.]])
    args = inputs(hz)
    result = net.curves(*args)
    values = torch.zeros_like(hz)
    values[:, 4:6] = (hz[:, 4:6] / hz[:, 3:5]).log2().clamp(-.25, .25)
    torch.testing.assert_close(seen["local"][:, -1], values)
    torch.testing.assert_close(pad_packed_sequence(seen["phrase"], batch_first=True)[0][:,:, -2], values)
    torch.testing.assert_close(seen["delivery"][:, 2], values.abs() * 4)
    assert not result[1].confidence[:, 0][hz == 0].count_nonzero()
    assert all(torch.isfinite(t).all() for t in flattened(result))


def test_padding_cannot_produce_voicing():
    net = adapt(model())
    args = inputs(torch.full((2, 24), 400.))
    args[3][0] = 14
    first = net.curves(*args)
    assert first[1].confidence[0, :, 14:].count_nonzero() == 0
    args[1][0, 14:] = 0
    second = net.curves(*args)
    for a, b in zip(flattened(first), flattened(second), strict=True):
        assert torch.equal(a, b)


def test_command_line_option_is_scoped_to_e(tmp_path):
    song = tmp_path / "test.wav"
    song.touch()
    opt = ["--pitch-motion", "voiced"]
    assert sing.args_for([str(song), "--voice", "stage06", *opt]).pitch_motion == "voiced"
    assert sing.args_for([str(song), "--voice", "stage06", "--pitch-motion", "legacy"]).pitch_motion == "legacy"
    with pytest.raises(SystemExit):
        sing.args_for([str(song), "--voice", "silk", *opt])


@pytest.mark.parametrize("enabled", [True, False])
def test_stem_recovery_keeps_subtraction_and_cache_intact(enabled, monkeypatch):
    monkeypatch.setenv("RVC_THERMAL_GUARD", "1")
    tone = (.1 * np.sin(np.arange(88200)*2*np.pi*240/44100)).astype("f")
    main = np.column_stack((tone, -.8*tone))
    original = main.copy()
    dry = np.zeros_like(main)
    song, vocals = main*3, main*2
    args = SimpleNamespace(song="a", start=0, duration=None, lead=True, dereverb=enabled,
                           no_cache=False, instrumental=[])
    monkeypatch.setattr(full_separation, "extract",
                        lambda *a, **k: (song, vocals, main, dry if enabled else main, {"hit": True}))
    calls = []
    def retry(stereo, name, device, cb):
        assert name == full_separation.post.DRY and device == "cpu"
        calls.append(1)
        cb(1, 1)
        return stereo
    monkeypatch.setattr(full_separation.post, "separate_stage", retry)
    out, v, lead, guide, stats, _ = sing.prepare_stems(args, "cpu")
    assert np.array_equal(out-lead, song-original) and np.array_equal(v-lead, vocals-original)
    assert not dry.any() and np.array_equal(main, original)
    if enabled:
        assert len(calls) == 1 and stats["guide_integrity"]["changed"]
        np.testing.assert_array_equal(guide[:, 0], tone)
        np.testing.assert_array_equal(guide[:, 1], tone)
    else:
        assert guide is main and "guide_integrity" not in stats and not calls
