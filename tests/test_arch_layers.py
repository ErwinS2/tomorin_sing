"""Independent CPU tests; no real dataset or HuBERT weights are loaded."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from assets import digest
from cover.layer_mix import LayerMix
from training import arch_layers as layers
from training.prepare import features


def test_layer_mix_starts_as_identity_with_two_trainable_gates_and_no_rng_change():
    state = torch.random.get_rng_state()
    mixer = LayerMix()
    assert torch.equal(state, torch.random.get_rng_state())
    assert sum(p.numel() for p in mixer.parameters()) == 1536
    gen = torch.Generator().manual_seed(123)
    x, six, nine = torch.randn(3, 2, 4, 768, generator=gen)
    out = mixer(x, six.half(), nine.half())
    assert torch.equal(out, x)
    out.square().mean().backward()
    assert torch.isfinite(mixer.gates.grad).all()
    assert (mixer.gates.grad.abs().sum(1) > 0).all()


def test_layer_mix_limits_perturbation_per_frame_and_cancels_scale():
    mixer = LayerMix()
    with torch.no_grad():
        mixer.gates[0].fill_(1.)
        mixer.gates[1].fill_(-1.)
    gen = torch.Generator().manual_seed(55)
    x, six, nine = torch.randn(3, 2, 5, 768, generator=gen)
    x[0, 1] = 0
    six[1, 0] = nine[1, 0] = 0
    out = mixer(x, six, nine)
    assert not torch.equal(out, x)
    assert ((out-x).norm(dim=-1) <= .200001*x.norm(dim=-1)).all()
    assert torch.equal(out[0, 1], x[0, 1]) and torch.equal(out[1, 0], x[1, 0])
    torch.testing.assert_close(mixer(x, six * 5, nine * .1), out)
    torch.testing.assert_close(mixer(x[:, 1:3], six[:, 1:3], nine[:, 1:3]), out[:, 1:3])
    with pytest.raises(ValueError):
        mixer(x, six[:, :-1], nine)
    with pytest.raises(ValueError):
        mixer(x[..., :2], six[..., :2], nine[..., :2])


class FakeHubert:
    def __init__(self):
        self.inputs = []

    def __call__(self, chunk, output_hidden_states=False):
        self.inputs.append(chunk.clone())
        # Like HuBERT, the final convolution can lose a frame near the tail.
        h = chunk[:, :-320:320, None].expand(-1, -1, 768)
        states = tuple(h + i for i in range(13))
        return SimpleNamespace(last_hidden_state=states[12],
                               hidden_states=states if output_hidden_states else None)


@pytest.mark.parametrize("start,end", [(0, 120), (63, 186), (191, 320)])
def test_exact_original_hubert_context_and_odd_frame_alignment(start, end):
    x = np.linspace(-1, 1, 320 * 160, dtype="f")
    hubert = FakeHubert()
    expected = features(hubert, x, start, end, "cpu")
    six, nine, last = layers.extract(hubert, x, start, end, "cpu")
    assert torch.equal(*hubert.inputs)
    np.testing.assert_array_equal(last, expected)
    np.testing.assert_allclose(six, expected - 6, atol=1e-6)
    np.testing.assert_allclose(nine, expected - 3, atol=1e-6)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    folder = tmp_path / "特征"
    train = folder / "train"
    train.mkdir(parents=True)
    materials = tmp_path / "训练素材"
    materials.mkdir()
    monkeypatch.setattr(layers, "FEATURES", folder)
    monkeypatch.setattr(layers, "MATERIALS", materials)
    source = materials / "source.wav"
    source.write_bytes(b"source")
    hubert = FakeHubert()
    x = np.linspace(-.88, .88, 200*160, dtype="f")
    monkeypatch.setattr(layers, "_source_audio", lambda path: x)
    monkeypatch.setattr(layers.voice, "load_hubert", lambda device: hubert)
    plan = [dict(file=source.name, sha256=digest(source), split="train")]
    row = dict(sha256=digest(source), split="train", fragments=[])
    hashes = {}
    for name, start, end in [("a.npz", 3, 103), ("b.npz", 103, 200)]:
        phone = features(hubert, x, start, end, "cpu")
        wave = np.linspace(-.3, .5, (end-start)*400, dtype="f")
        np.savez(train / name, phone=phone, audio=wave)
        hashes[name] = digest(train / name)
        row["fragments"].append(dict(start=start/100, end=end/100, clip=name))
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf8")
    (folder / "audit.json").write_text(json.dumps([row]), encoding="utf8")
    receipt = dict(feature_sha256=hashes, plan_sha256=digest(folder / "plan.json"),
                   audit_sha256=digest(folder / "audit.json"))
    (folder.parent / "数据核验.json").write_text(json.dumps(receipt), encoding="utf8")
    hubert.inputs.clear()
    return tmp_path / "experiment", source, hubert


def test_cache_resume_verify_corruption_and_repair(corpus, monkeypatch):
    root, _, hubert = corpus
    folder = root / "layers"
    with monkeypatch.context() as patch:
        original = layers.extract

        def interrupt(*args):
            if hubert.inputs:
                raise RuntimeError("interrupted")
            return original(*args)

        patch.setattr(layers, "extract", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            layers.build(root)
    assert (folder / "a.npz").exists() and not (folder / "b.npz").exists()
    result = layers.build(root)
    assert len(hubert.inputs) == 2
    assert result["summary"]["from_source"] == 2
    assert result["summary"]["frames"] == 197
    assert result["summary"]["last_relative_l2_max"] == 0.
    assert result["files"] == {p.name: digest(p) for p in folder.glob("*.npz")}
    six, nine = layers.load_layers(folder / "b.npz", 97)
    assert six.dtype == nine.dtype == np.float16
    assert six.shape == nine.shape == (97, 768)
    manifest = folder / "manifest.json"
    timestamp = manifest.stat().st_mtime_ns
    assert layers.build(root, verify=True) == layers.build(root) == result
    assert manifest.stat().st_mtime_ns == timestamp and len(hubert.inputs) == 2
    (folder / "a.npz").write_bytes(b"bad-cache")
    with pytest.raises(ValueError, match="摘要"):
        layers.build(root, verify=True)
    assert (folder / "a.npz").read_bytes() == b"bad-cache"
    assert layers.build(root) == result and len(hubert.inputs) == 3


def test_missing_original_uses_only_npz_and_records_difference(corpus):
    root, source, hubert = corpus
    source.unlink()
    report = layers.build(root)
    assert report["summary"]["fallback"] == ["a.npz", "b.npz"]
    assert report["summary"]["last_relative_l2_max"] > 0
    assert layers.build(root, verify=True) == report
    source.write_bytes(b"source")
    assert layers.build(root)["summary"]["from_source"] == 2
    assert len(hubert.inputs) == 4


def test_modified_original_and_misaligned_features_fail_closed(corpus, monkeypatch):
    root, source, _ = corpus
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="原片摘要"):
        layers.build(root)
    source.write_bytes(b"source")
    monkeypatch.setattr(layers, "_source_audio", lambda _: np.ones(200*160, "f"))
    with pytest.raises(ValueError, match="末层相对误差"):
        layers.build(root)
    assert not (root / "layers" / "a.npz").exists()
