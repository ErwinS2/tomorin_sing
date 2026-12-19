"""CPU-only checks of the independent dynamics and the NSF source controls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cover import audio, fullness as body
from cover.source_split import SplitSource
from vendor.rvc.models import SourceModuleHnNSF


HOP = body.HOP


@pytest.fixture
def phrase():
    # Dips in an otherwise steady tone, including a vowel across the 10 s block.
    levels = np.ones(1200)
    for center, ratio in ((150, .4), (250, .2), (350, .08), (450, .04), (550, .2),
                          (650, .2), (750, .2), (850, .2), (1000, .2)):
        levels[center-25:center+25] = ratio
    hz = np.full(len(levels), 220, "f")
    hz[525:575] = 0
    hz[750] = 0
    hz[825:875] = 1100
    time = np.arange(len(hz)*HOP) / audio.SR
    x = (.25 * np.repeat(levels, HOP) * np.sin(2*np.pi*220*time)).astype("f")
    # A noisy consonant misclassified as voiced.
    x[625*HOP:675*HOP] = np.random.default_rng(3).normal(0, .04, 50*HOP)
    return x, hz


def test_dynamics_targets_quiet_vowels_and_preserves_timing_and_loudness(phrase):
    x, hz = phrase
    original, pitch = x.copy(), hz.copy()
    cfg = json.loads(body.PROFILE.read_text("utf8"))
    db = body.level_curve(x, hz, 5, cfg)
    assert db.shape == hz.shape and np.all((0 <= db) & (db <= 5))
    assert 0 < db[150] < db[250] == body.MAX_BOOST
    assert db[350] < db[150]  # quiet ending is protected
    assert not db[[50, 450, 550, 650, 749, 750, 751, 850]].any()
    plan = {"voice_semitones": 5}
    out = body.reshape_dynamics(x, hz, plan)
    assert out.shape == x.shape and out.dtype == np.float32 and np.isfinite(out).all()
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(hz, pitch)
    assert abs(audio.loudness(out) - audio.loudness(x)) < .01
    report = plan["vowel_dynamics"]
    assert report["clips"] == 163 and report["corpus"] == cfg["corpus_sha256"]
    assert report["boost_max_db"] == body.MAX_BOOST and report["level_trim_db"] < 0
    assert report["above_1db_s"] == np.count_nonzero(db > 1) / 100
    trim = np.float32(audio.gain(report["level_trim_db"]))
    # No gain leakage into a single unvoiced frame or the gap, except global trim.
    mask = np.repeat(hz == 0, HOP)
    np.testing.assert_array_equal(out[mask], x[mask] * trim)
    boundary = slice(10*audio.SR-2*HOP, 10*audio.SR+2*HOP)
    np.testing.assert_allclose(out[boundary], x[boundary]*trim*audio.gain(5), atol=1e-7)


def test_target_uses_transposed_pitch_and_log_frequency(phrase):
    x, hz = phrase
    cfg = {"bins": [{"hz": 220, "median_db": -6}, {"hz": 440, "median_db": -2}]}
    unshifted, half, octave = [body.level_curve(x, hz, step, cfg)[150] for step in (0, 6, 12)]
    assert 0 < unshifted < half < octave < body.MAX_BOOST
    assert half == pytest.approx((unshifted + octave) / 2, abs=.001)


@pytest.mark.parametrize("mode", ["silence", "unvoiced", "too_short_voicing"])
def test_no_new_voice_from_unusable_frames(phrase, mode):
    x, hz = phrase
    if mode == "silence":
        x[:] = 0
    else:
        hz[:] = 0
        if mode == "too_short_voicing":
            hz[240:259] = 220
    plan = {"voice_semitones": 5}
    np.testing.assert_array_equal(body.reshape_dynamics(x, hz, plan), x)
    assert plan["vowel_dynamics"]["boost_max_db"] == 0


@pytest.mark.parametrize("tail", [0, 1, 2, HOP-1, HOP, HOP+1, 2*HOP-1, 2*HOP])
def test_alignment_after_16k_rounding_and_even_frame_padding(phrase, tail):
    x, hz = phrase
    length = 2 * audio.SR + tail
    frames = (round(length * 16000 / audio.SR) + 319) // 320 * 2
    y = body.reshape_dynamics(x[:length], hz[:frames], {"voice_semitones": 5})
    assert len(y) == length and np.isfinite(y).all()


def test_excerpt_too_short_for_loudness_meter(phrase):
    dry, hz = phrase
    plan = {"voice_semitones": 5}
    y = body.reshape_dynamics(dry[:19*HOP], hz[:19], plan)
    np.testing.assert_array_equal(y, dry[:19*HOP])
    assert plan["vowel_dynamics"]["level_trim_db"] == 0


def test_invalid_guide_or_profile_fails_before_modifying_plan(phrase, monkeypatch):
    x, hz = phrase
    plan = {"voice_semitones": 5}
    for dry, f0 in ((x[:0], hz), (x[:, None], hz), (x, 220.), (x, hz[:, None]), (x, hz[:-4]),
                    (x, np.pad(hz, (0, 2))), (np.full_like(x, np.nan), hz),
                    (x, np.full_like(hz, np.inf))):
        with pytest.raises(ValueError):
            body.reshape_dynamics(dry, f0, plan)
    for clips, version in ((162, 1), (163, 2)):
        cfg = json.dumps(dict(clips=clips, version=version))
        monkeypatch.setattr(body, "PROFILE", SimpleNamespace(read_text=lambda *_: cfg))
        with pytest.raises(ValueError):
            body.reshape_dynamics(x, hz, plan)
    assert plan == {"voice_semitones": 5}


def test_source_gate_protects_edges_and_backs_off_for_high_notes_and_slides():
    hz = torch.full((4, 40), 220.)
    hz[1] = 880.
    hz[2, 20:] = 440.
    hz[3, [5, 15, 20, 31]] = torch.tensor([0., 69., 0., 1051.])
    g = body.VowelGate()(hz)
    assert g.shape == (4, 40, 2) and torch.isfinite(g).all()
    assert torch.all((1 <= g[..., 0]) & (g[..., 0] <= 1.55))
    assert torch.all((.65 <= g[..., 1]) & (g[..., 1] <= 1))
    assert torch.all(g[:, [0, -1]] == 1)
    for i in (5, 15, 20, 31):
        assert torch.all(g[3, i-1:i+2] == 1)
    torch.testing.assert_close(g[0, 20], torch.tensor([1.55, .65]))
    assert 1 < g[1, 20, 0] < g[0, 20, 0]
    assert g[0, 20, 1] < g[1, 20, 1] < 1
    assert g[2, 20, 0] < g[2, 21, 0]
    assert g[2, 20, 1] > g[2, 21, 1]
    assert torch.all(body.VowelGate()(hz[:, :2]) == 1)


@pytest.fixture
def net():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(165)
        dec = torch.nn.Module()
        dec.m_source = SourceModuleHnNSF(40000, is_half=False).eval()
        yield SimpleNamespace(conditioning="pitch", dec=dec)


def test_actual_source_keeps_unvoiced_samples_and_rng_identical(net):
    source = net.dec.m_source
    hz = torch.full((1, 35), 240.)
    hz[0, [0, 14, 23, 24, 25, -1]] = 0.
    state = torch.get_rng_state()
    ref = source(hz, 400)[0]
    final_state = torch.get_rng_state()
    torch.set_rng_state(state)
    with body.fuller_source(net):
        assert isinstance(net.dec.m_source, SplitSource)
        changed = net.dec.m_source(hz, 400)[0]
        with pytest.raises(ValueError):
            with body.fuller_source(net):
                pytest.fail("a nested gate must not be installed")
    assert net.dec.m_source is source and torch.equal(torch.get_rng_state(), final_state)
    mask = (hz == 0).repeat_interleave(400, dim=1)
    assert torch.equal(changed[mask], ref[mask])
    assert not torch.equal(changed[~mask], ref[~mask])


@pytest.mark.parametrize("failure", [False, True])
def test_convert_restores_model_after_success_and_failure(net, monkeypatch, failure):
    original = net.dec.m_source
    plan, cache, loaded = {}, {}, (None, net, 40000, None)
    marker = object()

    def fake_convert(*args, **kwargs):
        assert args[3] is plan and args[4] == "cpu"
        assert kwargs["loaded"] is loaded and kwargs["feature_cache"] is cache
        assert isinstance(net.dec.m_source.gate, body.VowelGate)
        if failure:
            raise RuntimeError("simulated decoder failure")
        return marker

    monkeypatch.setattr(body.voice, "convert", fake_convert)

    def run():
        return body.convert_source(None, None, None, plan, "cpu", .52, 0, None,
                                   loaded=loaded, feature_cache=cache)

    if failure:
        with pytest.raises(RuntimeError, match="simulated decoder failure"):
            run()
    else:
        assert run() is marker
        assert plan["source_control"] == dict(periodic_max=1.55, noise_min=.65, window_ms=130)
    assert net.dec.m_source is original
    net.conditioning = "energy"
    with pytest.raises(ValueError):
        run()
    assert net.dec.m_source is original
