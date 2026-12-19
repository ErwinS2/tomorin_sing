"""Exercise the long-run controller with temporary data and a CPU-only FAISS index."""
import json
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import pytest
import torch

from assets import digest
from cover import voice
from training import engine, evaluate, longrun


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), "utf8")


def metrics(high=92, overall=94, gap=40, envelope=2.1):
    return {"high_notes": {"within_50_cents_pct": high, "longest_undetected_ms": gap},
            "all_notes": {"within_50_cents_pct": overall},
            "envelope": {"high_notes": {"mean_db": envelope}}}


def test_selection_prioritizes_high_notes_then_all_notes_gaps_and_envelope():
    reports = [metrics(91, 100, 0, 0), metrics(92, 93, 0, 0), metrics(gap=50, envelope=0),
               metrics(envelope=2.2), metrics()]
    scores = list(map(longrun.score, reports))
    assert all(a < b for a, b in zip(scores, scores[1:]))


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    home = tmp_path/"训练记录"/"净选"
    data, out = home/"特征", home/"模型"
    ref = tmp_path/"训练素材"/"分离"/"茜-双模型.wav"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(b"reference")
    for key, value in dict(ROOT=tmp_path, HOME=home, DATA=data, OUT=out,
                           BEST=out/"best.pth", STATE=home/"状态.json").items():
        monkeypatch.setattr(longrun, key, value)
    monkeypatch.setattr(longrun, "state", {}, raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path/"numba"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(faiss, "omp_set_num_threads", lambda _: None)
    monkeypatch.setattr(voice, "clean", lambda: None)
    monkeypatch.setattr(longrun, "verified", lambda key: tmp_path/key)

    # Distinct feature values reveal accidental inclusion of AI or validation data.
    audit, plan = [], []
    for i, (kind, title, split) in enumerate([
        ("真人", "曲目甲", "train"), ("AI", "曲目乙", "train"), ("真人", "茜", "holdout")
    ], 1):
        clip = f"{i}.npz"
        (data/split).mkdir(parents=True, exist_ok=True)
        np.savez(data/split/clip, phone=np.full((24, 768), i, dtype="f"))
        name, sha = title+".wav", f"{i:064x}"
        plan.append(dict(title=title, file=name, split=split, origin=kind, sha256=sha))
        audit.append(dict(split=split, name=name, sha256=sha, fragments=[{"clip": clip}, {}]))
    write(data/"audit.json", audit)
    write(data/"plan.json", plan)
    (data/"READY").write_text(digest(data/"audit.json"), "ascii")
    exp = SimpleNamespace(home=home, data=data, out=out, ref=ref, calls=[], evaluated=[],
                          interrupt=None, progress=[])

    def fake_train(inputs, output, g, d, *, epochs, resume, **params):
        assert inputs == data and output == out
        assert params == dict(batch_size=2, save_every=5, device="cuda")
        checkpoint = out/"resume.pt"
        start = int(checkpoint.read_text()) if resume else 0
        exp.calls.append((epochs, resume, start))
        if epochs == exp.interrupt:
            checkpoint.write_text(str(epochs-5))
            raise InterruptedError("stopped after checkpoint")
        print(f"第 {epochs}/{epochs} 轮 · 1/2 条 · 第 20 步", flush=True)
        exp.progress.append(longrun.status())
        checkpoint.write_text(str(epochs))
        result = out/"voice.pth"
        result.write_text(str(epochs))
        return result

    def fake_evaluate(source, model, index, device, rate):
        assert source == ref and index == out/"voice.index"
        assert device == "cuda" and rate == .52
        epoch = int(model.read_text())
        exp.evaluated.append(epoch)
        # Epoch 40 ties epoch 20. A tie must keep the earlier winner.
        return dict(metrics(92 if epoch in (20, 40) else 90), source_sha256=digest(source),
                    index_sha256=digest(index), model_sha256=digest(model), index_rate=rate)

    monkeypatch.setattr(engine, "train", fake_train)
    monkeypatch.setattr(evaluate, "evaluate", fake_evaluate)
    return exp


def restart():
    longrun.state = longrun.status()
    longrun.run()


def test_full_run_real_only_index_and_idempotent_restart(experiment):
    exp = experiment
    longrun.run()
    expected = list(range(10, 61, 10))
    assert exp.calls == [(n, n > 10, n-10) for n in expected]
    assert exp.evaluated == expected
    assert [row["pct"] for row in exp.progress] == [round((n-.5)/60*100, 2) for n in expected]
    assert all(row["status"] == "busy" and row["seen"] == 1 for row in exp.progress)
    index = faiss.deserialize_index(np.fromfile(exp.out/"voice.index", dtype="uint8"))
    assert index.ntotal == 12
    assert np.all(index.reconstruct_n(0, index.ntotal) == 1)
    state = longrun.status()
    assert (state["real"], state["ai"], state["clips"]) == (1, 1, 2)
    assert (state["status"], state["pct"], state["completed"]) == ("done", 100, 60)
    assert state["best"] == 20 and state["best_high"] == 92
    assert longrun.BEST.read_text() == "20" and (exp.out/"voice.pth").read_text() == "60"
    assert state["best_sha"] == digest(longrun.BEST) == read(exp.home/"评估-20.json")["model_sha256"]
    restart()
    assert longrun.status()["started"] == state["started"]
    assert len(exp.calls) == len(exp.evaluated) == 6
    assert not list(exp.home.rglob("*.tmp")) and not list(exp.home.rglob("*.part"))


def test_resume_after_later_winner_uses_last_checkpoint(experiment):
    exp = experiment
    exp.interrupt = 30
    with pytest.raises(InterruptedError):
        longrun.run()
    assert longrun.BEST.read_text() == "20" and longrun.status()["completed"] == 20
    exp.interrupt = None
    restart()
    assert exp.calls[3:] == [(30, True, 25), (40, True, 30), (50, True, 40), (60, True, 50)]
    assert exp.evaluated == [10, 20, 30, 40, 50, 60]
    assert longrun.status()["best"] == 20


def test_interrupted_best_publication_recovers_from_matching_export(experiment, monkeypatch):
    exp = experiment
    replace = Path.replace

    def interrupt(path, target):
        if target == longrun.BEST and path.read_text() == "20":
            raise InterruptedError("interrupted promotion")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            longrun.run()
    assert (exp.home/"评估-20.json").exists() and longrun.BEST.read_text() == "10"
    restart()
    assert longrun.BEST.read_text() == "20"
    assert exp.evaluated == [10, 20, 30, 40, 50, 60]


@pytest.mark.parametrize("change", ["gap", "reference", "index", "checkpoint", "weights", "audit"])
def test_inconsistent_history_stops_before_training(experiment, change):
    exp = experiment
    exp.interrupt = 40
    with pytest.raises(InterruptedError):
        longrun.run()
    if change == "gap":
        (exp.home/"评估-20.json").unlink()
    elif change == "reference":
        exp.ref.write_bytes(b"new reference")
    elif change == "index":
        (exp.out/"voice.index").write_bytes(b"different index")
    elif change == "checkpoint":
        (exp.out/"resume.pt").unlink()
    elif change == "weights":
        longrun.BEST.write_bytes(b"corrupt")
    else:
        audit = exp.data/"audit.json"
        audit.write_text(audit.read_text("utf8")+" ", "utf8")
        (exp.data/"READY").write_text(digest(audit), "ascii")
    exp.interrupt = None
    with pytest.raises((ValueError, RuntimeError)):
        restart()
    assert len(exp.calls) == 4 and exp.evaluated == [10, 20, 30]


@pytest.mark.parametrize("change", ["安靜", "搁浅", "茜", "only_real", "invalid_phone"])
def test_invalid_dataset_cannot_start_training(experiment, change):
    exp = experiment
    path = exp.data/"plan.json"
    plan = read(path)
    if change == "only_real":
        plan[1]["origin"] = "真人"
    elif change == "invalid_phone":
        np.savez(exp.data/"train"/"1.npz", phone=np.full((24, 768), np.nan, dtype="f"))
    else:
        plan[1]["title"] = change
    write(path, plan)
    with pytest.raises(ValueError):
        longrun.run()
    assert not exp.calls and not exp.evaluated
    assert not longrun.BEST.exists()
