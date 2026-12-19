import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from cover import full_separation, voice
from training import engine, evaluate, rounds


def read(path):
    return json.loads(path.read_text("utf8"))


def candidate_id(root, path):
    return hashlib.sha256(str(path.relative_to(root)).encode()).hexdigest()[:24]


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setattr(rounds, "ROOT", tmp_path)
    monkeypatch.setattr(voice, "clean", lambda: None)
    pool = tmp_path/"训练素材"/"候选"
    pool.mkdir(parents=True)
    ref = tmp_path/"训练素材"/"分离"/"茜-双模型.wav"
    ref.parent.mkdir()
    ref.write_bytes(b"reference")
    checkpoint = tmp_path/"训练记录"/"首轮"/"模型"/"resume.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"original")
    return SimpleNamespace(root=tmp_path, pool=pool, ref=ref, checkpoint=checkpoint)


def features(studio):
    data = studio.root/"训练记录"/"进阶"/"特征"
    (data/"train").mkdir(parents=True)
    np.savez(data/"train"/"01.npz", phone=np.ones((24, 768), dtype="f"))
    audit = data/"audit.json"
    audit.write_text(json.dumps([{"split": "train", "fragments": [{"clip": "01.npz"}]}]), "utf8")
    (data/"READY").write_text(rounds.digest(audit), "ascii")
    return data


@pytest.mark.parametrize("start", ["首轮", "预训练"])
def test_train_snapshot_loop(studio, monkeypatch, capsys, start):
    data = features(studio)
    weights = []

    def verified(name):
        path = studio.root / Path(name).name
        path.write_bytes(name.encode())
        weights.append(path)
        return path

    monkeypatch.setattr(rounds, "verified", verified)
    history = []

    def train(inputs, out, g, d, *, epochs, resume, initialize_from, **params):
        assert inputs == data and params == dict(save_every=2, device="cpu", batch_size=2)
        assert (out/"voice.index").is_file()
        if start == "预训练":
            assert [g, d] == weights
        else:
            assert g is d is None and not weights
        previous = out/"resume.pt"
        if resume:
            assert int(previous.read_text()) == epochs-2
        previous.write_text(str(epochs))
        history.append((epochs, resume, initialize_from))
        print(f"第 {epochs}/{epochs} 轮 · 1/2 条 · 第 75 步")
        path = out/"voice.pth"
        path.write_text(str(epochs))
        return path

    def evaluate_one(reference, model, index, device, rate):
        assert reference == studio.ref and device == "cpu" and rate == .52
        assert index == model.parent/"voice.index"
        assert model.name == f"voice-{model.read_text()}.pth"
        return {"model_sha256": rounds.digest(model), "high_notes": {"within_50_cents_pct": 97}}

    monkeypatch.setattr(engine, "train", train)
    monkeypatch.setattr(evaluate, "evaluate", evaluate_one)
    run = rounds.main(["--dataset", "进阶", "--parent", start, "--epochs", "2",
                       "--rounds", "3", "--device", "cpu"])
    assert run.parent == studio.root/"训练记录" and run.name.startswith("浏览器-")
    source = studio.checkpoint if start == "首轮" else None
    assert history == [(2, False, source), (4, True, None), (6, True, None)]
    assert studio.checkpoint.read_bytes() == b"original"
    config = read(run/"配置.json")
    assert config["title"] and config["dataset"] == "进阶" and config["parent"] == start
    for n in (2, 4, 6):
        model = run/"模型"/f"voice-{n}.pth"
        report = read(run/f"评估-{n}.json")
        assert int(model.read_text()) == n == report["epoch"]
        assert report["model_sha256"] == rounds.digest(model)
    lines = capsys.readouterr().out.splitlines()
    percentages = [int(line[1:line.index("%")]) for line in lines if "%]" in line]
    assert percentages == sorted(percentages)
    assert percentages[-1] == 100 and len(percentages) >= 12
    assert not list(run.rglob("*.part"))


def test_invalid_training_and_features_never_create_run(studio):
    data = features(studio)
    for args in [("--kind", "AI"), ("--dataset", "进阶"), ("--kind", "真人", "--dataset", "进阶"),
                 ("--dataset", "进阶", "--parent", "首轮", "--epochs", "-1", "--rounds", "2")]:
        with pytest.raises(SystemExit):
            rounds.main(list(args)+["--device", "cpu"])
    for ds, parent in (("../进阶", "首轮"), ("进阶", "../首轮"), ("进阶", str(studio.checkpoint))):
        with pytest.raises(ValueError):
            rounds.train_rounds(ds, parent, 1, 1, "cpu")
    (data/"READY").write_text("unverified", "ascii")
    with pytest.raises(ValueError):
        rounds.train_rounds("进阶", "首轮", 2, 3, "cpu")
    assert not list((studio.root/"训练记录").glob("浏览器-*"))


@pytest.mark.parametrize(("kind", "split"), [("真人", False), ("AI", True)])
def test_candidates_use_new_audited_directories(studio, monkeypatch, kind, split):
    source = studio.pool/"测试音频.wav"
    wave = .1*np.sin(2*np.pi*320*np.arange(44100*3)/44100)
    sf.write(source, np.column_stack([wave, wave]), 44100)
    sha = rounds.digest(source)
    source.with_suffix(".json").write_text(json.dumps({"title": "试听", "sha256": sha}), "utf8")
    calls = []

    def seven(chunk, device, update):
        assert device == "cpu"
        calls.append("seven")
        return chunk

    def separate_post(chunk, name, device, update):
        calls.append(name)
        return chunk * np.float32(.75)

    def analyze(stereo, device, step):
        assert device == "cpu" and step == 0
        x = .1*np.sin(2*np.pi*320*np.arange(16000*3)/16000)
        return x.astype("f"), np.full(300, 320, "f"), [], {}

    def hubert(tensor):
        return SimpleNamespace(last_hidden_state=torch.zeros((1, 150, 768)))

    monkeypatch.setattr(full_separation, "HOME", studio.root/"分轨库")
    monkeypatch.setattr(full_separation, "_seven", seven)
    monkeypatch.setattr(full_separation.post, "separate_stage", separate_post)
    monkeypatch.setattr(voice, "analyze", analyze)
    monkeypatch.setattr(voice, "load_hubert", lambda device: hubert)
    args = ["--kind", kind, "--ids", candidate_id(studio.root, source), "--device", "cpu"]
    if split:
        args.append("--separate")
    first, second = rounds.main(args), rounds.main(args)
    assert first != second
    assert calls == (["seven", full_separation.post.LEAD, full_separation.post.DRY] if split else [])
    for run in (first, second):
        manifest = studio.root/"训练素材"/f"{run.name}.json"
        row, = read(manifest)
        if split:
            assert row["separation_cache"]["hit"] == (run == second)
            assert row["separation"] == "full"
        track = manifest.parent/row["file"]
        assert (track != source) == split
        if split:
            np.testing.assert_array_equal(sf.read(track, dtype="float32")[0],
                                          sf.read(source, dtype="float32")[0] * .75 * .75)
        assert row["title"] == "试听" and row["source_sha256"] == sha
        assert row["sha256"] == rounds.digest(track)
        assert read(run/"配置.json")["kind"] == kind
        rounds.require_features(run/"特征")
    assert rounds.digest(source) == sha


def test_reject_missing_duplicate_holdout_and_tampered_candidates(studio):
    src = studio.pool/"real.wav"
    src.write_bytes(b"fake")
    code = candidate_id(studio.root, src)
    for ids in ([], [code, code], ["../real.wav"], ["a"*24]):
        with pytest.raises(ValueError):
            rounds.prepare_candidates("真人", ids, False, "cpu")
    copy = studio.pool/"copy.wav"
    copy.write_bytes(src.read_bytes())
    with pytest.raises(ValueError):
        rounds.prepare_candidates("AI", [code, candidate_id(studio.root, copy)], False, "cpu")
    src.write_bytes(studio.ref.read_bytes())
    with pytest.raises(ValueError, match="验证曲"):
        rounds.prepare_candidates("AI", [code], False, "cpu")
    src.write_bytes(b"changed")
    src.with_suffix(".json").write_text('{"sha256":"mismatch"}', "utf8")
    with pytest.raises(ValueError, match="校验失败"):
        rounds.prepare_candidates("真人", [code], False, "cpu")
    assert not list((studio.root/"训练记录").glob("浏览器-*"))


def test_linked_candidates_cannot_escape(studio, monkeypatch):
    link = studio.pool/"link.wav"
    try:
        link.symlink_to(studio.checkpoint)
    except OSError:
        # Standard Windows accounts may not have permission to make symlinks.
        link.touch()
        real = Path.resolve
        monkeypatch.setattr(Path, "resolve", lambda p: studio.checkpoint if p == link else real(p))
    with pytest.raises(ValueError):
        rounds.prepare_candidates("真人", [candidate_id(studio.root, link)], False, "cpu")
