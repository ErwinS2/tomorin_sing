from pathlib import Path

import numpy as np
import pytest
import torch

from training.attack_sampler import AttackSampler, EPOCHS, SIZE, attacks, summarize
from training.performance_train import Corpus
from training.window_history import WindowHistory


def corpus():
    """Synthetic in-memory examples, never reading or writing singer data."""
    data = Corpus.__new__(Corpus)
    data.clips, data.rows = {}, {}
    for i, freq in enumerate((220., 290., 390., 605.)):
        n = 256 + 25*i
        p = Path(f"example-{i}.npz")
        hz = np.zeros(n, dtype="f")
        hz[41:113] = hz[155:218] = freq
        wave = np.zeros(n*400, dtype="f")
        # Internal 8 kHz rise with a voiced continuation, away from F0 boundaries.
        wave[65*400:70*400] = .1*np.sin(np.arange(5*400)*2*np.pi*8000/40000)
        data.clips[p] = (wave, hz, np.zeros((n, 768), dtype="f"))
        data.rows[p] = dict(id=f"T00{i}", origin="真人歌曲分轨", group="train", status="已入训",
                            duplicate_of="", spots=[dict(label="气实转换", start=.49, end=1.28),
                                                    dict(label="轻声转强", start=1.2, end=2.)])
    data.files = list(data.rows)
    data.context = {p: np.zeros((len(x[1]), 4), dtype="f") for p, x in data.clips.items()}
    return data


def draw(history, data, values):
    history.start_batch()
    sizes = []
    for p in data.files:
        n = len(data.clips[p][1])
        history.register(p, n, 0, n)
        sizes.append(n-SIZE+1)
    return history.select(values, torch.tensor(sizes))


def test_real_batch_api_handles_mixed_clip_lengths_and_preserves_rng():
    data = corpus()
    state = torch.get_rng_state()
    sampler = AttackSampler(data)
    batch = data.batch(data.files, "cpu", torch.hann_window(2048), sampler)
    starts = batch.lengths - SIZE + 1
    us = torch.tensor([0., .25, .674, .999999])
    out = sampler.select(us, starts)
    assert out.shape == starts.shape and out.dtype == starts.dtype
    assert ((out >= 0) & (out < starts)).all()
    assert torch.equal(sampler.originals, (us * starts).long())
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("fixed", [None, 0., .999999])
def test_guarantees_event_and_frame_coverage_without_extra_draws(fixed):
    data = corpus()
    sampler, old = AttackSampler(data), WindowHistory(SIZE)
    gen = torch.Generator().manual_seed(2026)
    for _ in range(EPOCHS):
        values = torch.rand(4, generator=gen) if fixed is None else torch.full((4,), fixed)
        draw(sampler, data, values)
        draw(old, data, values)
        assert torch.equal(sampler.originals, old.originals)
    report = summarize(sampler, sampler)
    assert report["frames"] == report["covered"]
    assert report["draws"] == EPOCHS*len(data.files)
    assert report["events"]["气实转换"]["twice"] == 4
    assert report["events"]["轻声转强"]["twice"] == 4
    assert len([k for k in report["events"] if k.startswith("起声 ")]) == 4
    assert len([k for k in report["events"] if k.startswith("高频起音 ")]) == 4
    assert all(r["total"] == r["target_met"] for r in report["events"].values())
    for name in sampler.rows:
        assert np.array_equal(old.rows[name][1], sampler.rows[name][1])
        assert sampler.rows[name][0].sum() == SIZE*EPOCHS


def test_exact_resume_including_prior_windowhistory_state():
    data = corpus()
    gen = torch.Generator().manual_seed(421)
    sampler = AttackSampler(data)
    for _ in range(7):
        draw(sampler, data, torch.rand(4, generator=gen))
    saved = sampler.state()
    equivalent = WindowHistory(SIZE, saved)
    resumed = AttackSampler(data, equivalent.state())
    assert resumed.summary() == sampler.summary()
    for _ in range(EPOCHS-7):
        values = torch.rand(4, generator=gen)
        assert torch.equal(draw(sampler, data, values), draw(resumed, data, values))
    assert all(torch.equal(sampler.state()[k], v) for k, v in resumed.state().items())
    assert all(v[0].sum() == 7*SIZE for v in saved.values())


def test_invalid_metadata_or_history_is_rejected():
    data = corpus()
    sampler = AttackSampler(data)
    draw(sampler, data, torch.zeros(4))
    saved = sampler.state()
    saved[data.files[0].name][0, 0] += 1
    with pytest.raises(ValueError):
        AttackSampler(data, saved)
    data.rows[data.files[0]]["origin"] = "AI翻唱"
    with pytest.raises(ValueError, match="真人"):
        AttackSampler(data)


def test_subclip_coordinates_failed_batch_and_single_start():
    data = corpus()
    sampler = AttackSampler(data)
    sampler.start_batch()
    path = data.files[0]
    with pytest.raises(ValueError):
        sampler.register(Path("other") / path, 256, 0, 256)
    sampler.register(path, 256, 31, SIZE)
    with pytest.raises(ValueError):
        sampler.select(torch.tensor([.3]), torch.tensor([2]))
    with pytest.raises(ValueError):
        sampler.select(torch.tensor([float("nan")]), torch.tensor([1]))
    assert sampler.rows[path.name].sum() == 0
    assert sampler.select(torch.tensor([.9]), torch.tensor([1])).item() == 0
    assert np.array_equal(np.flatnonzero(sampler.rows[path.name][0]), np.arange(31, 31+SIZE))


def test_silence_has_no_events_and_bad_alignment_is_rejected():
    hz = np.zeros(200, dtype="f")
    x = np.zeros(200*400, dtype="f")
    assert list(attacks(x, hz)) == []
    with pytest.raises(ValueError):
        list(attacks(x[:-1], hz))
