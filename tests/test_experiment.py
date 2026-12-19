"""CPU only. No RVC network or real training runs in this suite."""
from collections import Counter
import json

import numpy as np
import pytest
import torch

from training import experiment as exp


def test_match_one_to_one_duration_and_pitch():
    real = [exp.Clip("low", 200, 55., 60., .9), exp.Clip("short", 120, 77., 80., .9),
            exp.Clip("long", 290, 77., 80., .9), exp.Clip("other", 190, 59., 65., .9)]
    extra = [exp.Clip("A", 277, 76., 80., .88), exp.Clip("B", 192, 55., 60., .92),
             exp.Clip("C", 199, 56., 60., .85), exp.Clip("D", 130, 78., 81., .9)]
    pairs = exp._match(real, extra)
    assert [a.path for a, b in pairs] == ["long", "low", "other", "short"]
    assert [b for a, b in pairs] == extra
    with pytest.raises(ValueError):
        exp._match(real[:1], extra)
    with pytest.raises(ValueError):
        exp._match(real, [])


def test_last_pair_can_use_a_different_anchor_even_in_tiny_datasets():
    real = [exp.Clip(f"r{i}", 200, 60., 70., .9) for i in range(5)]
    extra = [exp.Clip(f"x{i}", 220, 60., 70., .9) for i in range(5)]
    for n in range(1, 6):
        for seed in range(12):
            batches = exp._schedule(real, exp._match(real, extra[:n]), seed, 20, 60)
            assert all(len(set(s["A"] for s in b)) == len(b) for b in batches)


@pytest.mark.parametrize("n", [1, 8, 10, 12, 13, 15])
def test_schedule_coverage_equal_crops_and_reproducibility(n):
    real = [exp.Clip(f"r{i}", 120 + (i*73) % 309, 60., 70., .9) for i in range(131)]
    extra = [exp.Clip(f"x{i}", 130 + i*18, 60., 70., .9) for i in range(n)]
    lengths = {c.path: c.frames for c in real + extra}
    matches = exp._match(real, extra)
    for epoch in [20, 21, 22]:
        batches = exp._schedule(real, matches, 2026, epoch, 1320)
        assert batches == exp._schedule(real, matches, 2026, epoch, 1320)
        assert batches != exp._schedule(real, matches, 2027, epoch, 1320)
        assert len(batches) == (132 + n) // 2
        assert sum(len(b) == 1 for b in batches) == (131 + n) % 2
        assert Counter(s["B"] for b in batches for s in b) == Counter(lengths.keys())
        assert Counter(s["A"] for b in batches for s in b) == Counter(
            c.path for c in real + [a for a, _ in matches])
        for batch in batches:
            assert batch[0]["A"] == batch[0]["B"]
            assert len({s["A"] for s in batch}) == len(batch)
            cap = min(300, *(lengths[s[k]] for s in batch for k in "AB"))
            for slot in batch:
                assert slot["frames"] == cap
                for k in "AB":
                    assert 0 <= slot["start"] <= lengths[slot[k]] - cap


def _features(root, pitches):
    (root/"train").mkdir(parents=True)
    fragments = []
    for i, pitch in enumerate(pitches):
        frames = 118 + i * 11
        path = root/"train"/f"{i}.npz"
        np.savez(path, f0=np.full(frames, pitch, dtype="f"),
                 audio=np.repeat(np.arange(frames, dtype="f") / 1000, exp.engine.HOP),
                 phone=np.full((frames, 768), pitch, dtype="f"))
        fragments.append({"clip": path.name})
    report = root/"audit.json"
    report.write_text(json.dumps([{"split": "train", "fragments": fragments}]), "utf8")
    (root/"READY").write_text(exp.digest(report), "ascii")
    return sorted((root/"train").glob("*.npz"))


def _checkpoint(path, paths):
    state = {"batch_size": 2, "seed": 2026, "epoch": 20, "offset": 0,
             "steps": 20*((len(paths)+1)//2), "signature": exp.engine._signature(paths),
             "rng": torch.get_rng_state(), "cuda_rng": None}
    for key, value in (("g", 1.), ("d", 2.)):
        net = torch.nn.Linear(1, 1, bias=False)
        net.weight.data.fill_(value)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(.8, .99), eps=1e-9)
        moment = torch.full_like(net.weight, value)
        opt.state[net.weight] = {"step": torch.tensor(99.), "exp_avg": moment,
                                 "exp_avg_sq": moment.square()}
        state[key] = net.state_dict()
        state["opt_" + key] = opt.state_dict()
    path.parent.mkdir()
    torch.save(state, path)


def test_initialize_changed_set_and_resume_without_modifying_parent(tmp_path, monkeypatch):
    data = tmp_path/"new"
    old = _features(tmp_path/"old", [290, 355, 419])
    new = _features(data, [250, 389])
    cp = tmp_path/"original"/"resume.pt"
    _checkpoint(cp, old)
    original = exp.digest(cp)
    out = tmp_path/"run"
    steps = []

    def net(*args, **kwargs):
        return torch.nn.Linear(1, 1, bias=False)

    def update(g, d, opt_g, opt_d, *_):
        assert (g.weight.item(), d.weight.item()) == (1., 2.)
        for opt, p in ((opt_g, g.weight), (opt_d, d.weight)):
            assert opt.state[p]["step"].item() == 99 + len(steps)
            opt.state[p]["step"].add_(1)
        steps.append(opt_g.param_groups[0]["lr"])
        return np.ones(4)

    monkeypatch.setattr(exp.engine, "SynthesizerTrnMs768NSFsid", net)
    monkeypatch.setattr(exp.engine, "MultiPeriodDiscriminatorV2", net)
    monkeypatch.setattr(exp.engine, "_step", update)
    opts = dict(batch_size=2, save_every=1, device="cpu")
    with pytest.raises(ValueError):
        exp.engine.train(data, out, None, None, epochs=1, initialize_from=cp, resume=True, **opts)
    exp.engine.train(data, out, None, None, epochs=1, initialize_from=cp, **opts)
    exp.engine.train(data, out, None, None, epochs=2, resume=True, **opts)
    assert steps == [1e-4 * .999875**i for i in (20, 21)]
    state = torch.load(out/"resume.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == 2 and state["steps"] == 2
    assert state["signature"] == exp.engine._signature(new)
    assert state["parent"]["signature"] == exp.engine._signature(old)
    assert state["parent"]["sha256"] == exp.digest(cp) == original
    with pytest.raises(ValueError, match="相同的训练集"):
        exp.engine.train(tmp_path/"old", out, None, None, epochs=3, resume=True, **opts)


def test_experiment_restores_both_and_logs_identical_randomness(tmp_path, monkeypatch):
    source, extra, out = (tmp_path / name for name in ("source", "extra", "out"))
    paths = _features(source/"特征", [200, 220, 240, 300, 350])
    _features(extra, [215, 299])
    checkpoint = source/"模型"/"resume.pt"
    _checkpoint(checkpoint, paths)
    original = exp.digest(checkpoint)
    with pytest.raises(ValueError, match="断点"):
        exp._checkpoint(checkpoint, "bad", len(paths), torch.device("cpu"))
    calls = []

    def fake_net(*args, **kwargs):
        return torch.nn.Linear(1, 1, bias=False)

    def fake_step(g, d, opt_g, opt_d, batch, *_):
        for net, opt, val in ((g, opt_g, 1.), (d, opt_d, 2.)):
            group = opt.param_groups[0]
            assert group["lr"] == 2e-5 and group["betas"] == (.8, .99)
            state = opt.state[net.weight]
            assert state["step"].item() == 99 + len(calls) % 12
            assert state["exp_avg"].item() == val
            state["step"].add_(1)  # CPU optimizer state must be independent in B.
        wave, f0, phone, pitch, lengths, speaker = batch
        assert wave.shape == (len(lengths), f0.shape[1]*exp.engine.HOP)
        assert torch.equal(phone[:, :, 0], f0)
        assert f0.shape == pitch.shape and torch.all(lengths == f0.shape[1])
        assert not torch.any(speaker)
        calls.append((wave, f0, torch.rand(f0.shape)))
        return np.array([1., 2., 3., 4.])

    monkeypatch.setattr(exp.engine, "SynthesizerTrnMs768NSFsid", fake_net)
    monkeypatch.setattr(exp.engine, "MultiPeriodDiscriminatorV2", fake_net)
    monkeypatch.setattr(exp.engine, "_step", fake_step)
    exp.experiment(source, extra, out, 3, 2e-5, "cpu")
    assert exp.digest(checkpoint) == original
    assert len(calls) == 24
    for (wa, fa, ra), (wb, fb, rb) in zip(calls[:12], calls[12:]):
        assert torch.equal(wa, wb) and torch.equal(ra, rb) and torch.equal(fa[0], fb[0])
    assert sum(not torch.equal(a[1], b[1]) for a, b in zip(calls[:12], calls[12:])) == 6
    records = [json.loads((out/f"{branch}.json").read_text("utf8")) for branch in "AB"]
    assert records[0]["rng_sha256_by_step"] == records[1]["rng_sha256_by_step"]
    for k, record in zip("AB", records):
        assert record["model_sha256"] == exp.digest(out/f"{k}.pth")
        assert record["plan_sha256"] == exp.digest(out/"plan.json")
        assert record["history"][-1]["steps"] == 72
    with pytest.raises(FileExistsError):
        exp.experiment(source, extra, out, 3, 2e-5, "cpu")
    with pytest.raises(ValueError):
        exp.experiment(source, extra, source/"out", 3, 2e-5, "cpu")
    (extra/"train"/"not-reviewed.npz").write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="筛选记录"):
        exp.experiment(source, extra, tmp_path/"unreviewed", 3, 2e-5, "cpu")
    assert not (tmp_path/"unreviewed").exists()
    assert not list(out.glob("*.index")) and not (out/"resume.pt").exists()
