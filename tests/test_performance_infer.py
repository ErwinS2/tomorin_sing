"""CPU tests of the phrase binding, guide following and strict loader."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cover import audio, conditioner, performance_infer as pi, phrase_plan, silk
from cover.performance import Controls, Performance, SEGMENT


class Probe(Performance):
    """Record generator inputs; use the actual voice.convert slicing and overlap."""
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.calls = []

    def infer(self, phone, lengths, pitch, f0, sid, *, acoustic, cues, controls, noise_scale):
        n = f0.size(1)
        assert n == lengths.item() == phone.size(1) == pitch.size(1)
        assert acoustic.shape == (1, n, 3)
        assert cues.shape == (1, n, 4)
        self.calls.append((f0[0].numpy(), cues[0].numpy(), controls, noise_scale))
        wave = cues[..., 1].repeat_interleave(400, dim=1).unsqueeze(1)
        return wave, None


def hubert(samples):
    frames = (samples.size(1) - 400)//320 + 1
    return SimpleNamespace(last_hidden_state=torch.zeros(1, frames, 3))


def run(cuts, controls, *, phrasing=False):
    # The first cut occurs on a long note, the second in an unvoiced gap.
    f0 = np.r_[np.full(205, 247.), np.zeros(32), np.full(128, 330.)].astype("f")
    x = np.sin(2*np.pi*247*np.arange(len(f0)*160)/16000).astype("f")
    model = Probe()
    cfg = dict(rvc_semitones=5, noise_scale=.51, phrasing=phrasing)
    progress = []
    with torch.random.fork_rng(devices=[]):
        y = pi.convert(x, f0, cuts, cfg, "cpu", 0, len(f0)*441,
                       lambda i, n: progress.append((i, n)),
                       loaded=(hubert, model, 40000, None), controls=controls)
    assert y.shape == (len(f0)*441,) and np.isfinite(y).all()
    assert progress == [(i+1, len(cuts)-1) for i in range(len(cuts)-1)]
    return f0, y, model.calls, cfg["performance"]


def test_disabling_expression_isolates_learned_source_from_release_setting():
    a = run([0, 365], Controls(expression=0., release=0.))
    b = run([0, 365], Controls(expression=0., release=2.))
    np.testing.assert_array_equal(a[2][0][1], b[2][0][1])
    assert a[3] == b[3]


@pytest.mark.parametrize("expression", [0., 1.])
def test_plans_once_before_chunking_for_identical_pitch_and_distinct_positions(expression):
    controls = Controls(expression=expression)
    cuts = [0, 101, 218, 365]
    orig, split, calls, stats = run(cuts, controls)
    _, full, _, full_stats = run([0, 365], controls)
    assert stats == full_stats and len(calls) == 3
    np.testing.assert_allclose(split, full, atol=1.e-6)
    factor = 2**(5/12)
    expected, cues = phrase_plan.plan(orig*factor, vibrato=expression)
    padded = np.pad(expected, 150, mode="reflect")
    grid = np.pad(cues, ((150, 150), (0, 0)), mode="reflect")
    for begin, (hz, values, options, scale) in zip(cuts, calls):
        a = max(0, begin-4)
        assert options == controls and scale == .51
        np.testing.assert_allclose(hz, padded[a:a+len(hz)], rtol=2.e-7)
        np.testing.assert_array_equal(values, grid[a:a+len(hz)])
        np.testing.assert_array_equal(hz == 0, padded[a:a+len(hz)] == 0)
    assert stats["tail_frames"] == int((cues[:, 2] > .1).sum())
    if expression:
        assert stats["vibrato_frames"] > 0 and 0 < stats["max_cents"] <= 18.01
    else:
        assert stats["vibrato_frames"] == 0 and stats["max_cents"] == 0


@pytest.mark.parametrize("cuts", [[1, 60], [0, 40, 20, 60], [0, 20, 20, 60], [0, 59], [0]])
def test_cut_grid_must_span_the_guide_exactly(cuts):
    with pytest.raises(ValueError, match="分块"):
        pi.PlannedVoice(Probe(), Controls(), np.zeros((60, 4)), np.ones(60), cuts)


@pytest.mark.parametrize("overrun", [False, True])
def test_pitch_slip_and_overflow_are_rejected_before_synthesis(overrun):
    model = Probe()
    f0 = np.linspace(180, 270, 60, dtype="f")
    bound = pi.PlannedVoice(model, Controls(), np.zeros((60, 4), "f"), f0, [0, 60])
    wrong = np.pad(f0, 151, mode="reflect")
    if not overrun:
        wrong = wrong[2:100]
    with pytest.raises(ValueError, match="错位"):
        bound.infer(None, None, None, torch.tensor(wrong)[None], None, acoustic=None)
    assert not model.calls


def test_legacy_phrasing_and_missing_chunks_are_rejected(monkeypatch):
    with pytest.raises(ValueError, match="旧乐句"):
        run([0, 365], Controls(), phrasing=True)
    monkeypatch.setattr(pi.voice, "convert", lambda *a, **kwargs: np.zeros(5))
    with pytest.raises(ValueError, match="分块数目"):
        run([0, 365], Controls())


def test_guide_influence_can_be_reduced_without_dropping_rest_gate():
    sr = audio.SR
    # One quiet and one strong second, with an intervening rest in the guide.
    tone = np.sin(2*np.pi*300*np.arange(3*sr)/sr).astype("f")
    ref = tone * np.repeat(np.array([.08, 0., .24], "f"), sr)
    guide = np.column_stack([ref, ref])
    raw = tone*.12
    baseline = pi.ride(guide, raw, Controls(expression=0.))
    np.testing.assert_array_equal(baseline, audio.ride_voice(guide, raw))
    ratios = []
    for y in (pi.ride(guide, raw, Controls(follow=0.)), pi.ride(guide, raw), baseline):
        assert y.shape == raw.shape and np.isfinite(y).all()
        assert not y[sr+sr//4:2*sr-sr//4].any()
        levels = audio.rms10(y)
        ratios.append(levels[230:270].mean()/levels[30:70].mean())
        assert audio.loudness(np.column_stack((y, y))) == pytest.approx(
            audio.loudness(guide), abs=.02)
    assert ratios[0] == pytest.approx(1., abs=.01)
    assert ratios[0] < ratios[1] < ratios[2]
    assert ratios[1] == pytest.approx(3.**.24, abs=.02)


def test_ride_rejects_empty_synthesis_or_mismatched_guide():
    source = np.ones((audio.SR, 2), "f")
    with pytest.raises(ValueError, match="未生成"):
        pi.ride(source, np.zeros(audio.SR, "f"))
    with pytest.raises(ValueError, match="时长"):
        pi.ride(source, np.ones(audio.SR-1, "f"))


def test_old_joint_d_export_is_not_a_trained_performance_model():
    # An in-memory header exercises torch.load(weights_only=True) without a real file.
    buf = BytesIO()
    cfg = [17, SEGMENT] + [1]*15 + [40000]
    torch.save(dict(version="v2", f0=1, config=cfg, conditioning="pitch",
                    condition_version=conditioner.VERSION, silk_version=silk.VERSION,
                    factors=list(silk.FACTORS), weight={}), buf)
    buf.seek(0)
    with pytest.raises(ValueError, match="独立训练"):
        pi.load_trained(buf, "cpu")
