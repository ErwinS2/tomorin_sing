import json
from types import SimpleNamespace

import pytest
import torch

import assets
from cover.addons import FeaturePath, LayerMix, MultiLayerHubert, RetrievalCorrection, consistency_loss
from sing import args_for


def test_packed_features_only_use_final_block_for_index():
    hidden = [torch.randn(1, 22, 768) for _ in range(13)]
    def hubert(x, output_hidden_states):
        assert output_hidden_states
        return SimpleNamespace(last_hidden_state=hidden[-1], hidden_states=hidden)
    packed = MultiLayerHubert(hubert)(None).last_hidden_state
    copy = packed.clone()
    class Index:
        def blend(self, last, pitch, rate):
            assert last.is_contiguous() and torch.equal(last, hidden[-1])
            return last * rate
    idx = Index()
    baseline = FeaturePath(idx).blend(packed, None, .52)
    layers, adapter = LayerMix(), RetrievalCorrection()
    for mod in (layers, adapter):
        path = FeaturePath(idx, mod)
        with pytest.raises(ValueError):
            path.blend(packed, None, .5)
        assert torch.equal(path.blend(packed, None, .52), baseline)
        path.blend(packed, None, .52).square().mean().backward()
        torch.optim.AdamW(mod.parameters(), lr=.001).step()
        assert not torch.equal(path.blend(packed, None, .52), baseline)
    assert torch.equal(copy, packed)
    assert torch.equal(FeaturePath(idx).blend(packed, None, .52), baseline)


def test_correction_bound_and_teacher_kl():
    mod = RetrievalCorrection()
    with torch.no_grad():
        mod.layers[-1].weight.fill_(10.)
    x = torch.randn(2, 40, 768)
    x[0,0].zero_()
    pred = mod(x)
    assert torch.isfinite(pred).all()
    assert ((pred-x).norm(dim=-1) <= .15001*x.norm(dim=-1)).all()
    mask = torch.tensor([[[1., 0.]]])
    z = torch.zeros_like(mask)
    teacher = (z, z, mask)
    assert consistency_loss(teacher, teacher).item() == 0
    student = (torch.tensor([[[2., 9.]]]), z, mask)
    assert consistency_loss(student, teacher).item() == 2.


def test_experiment_requires_pinned_model_and_index(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    folder = tmp_path / "训练记录"
    model = folder / assets.LOCAL_MODELS["archBoth"]
    index = folder / "新训163/模型/voice.index"
    for p in model, index:
        p.parent.mkdir(parents=True)
        p.write_bytes(b"demo")
    cfg = {"arms":{"D":"both"}, "index":assets.digest(index)}
    meta = {"D":{"result":{"mode":"both", "weights":assets.digest(model), "steps":164}}}
    for file, obj in (("训练配置.json", cfg), ("训练完成.json", meta)):
        (model.parent.parent/file).write_text(json.dumps(obj), "utf8")
    assert assets.local_voice("archBoth") == (model, index)
    assert assets.architecture_preset("archBoth")["conditioning"] == "both"
    index.write_bytes(b"changed")
    with pytest.raises(ValueError):
        assets.architecture_preset("archBoth")


def test_cli_offers_pitch_and_the_20_epoch_fallback(tmp_path, monkeypatch):
    import ddsp_pack
    monkeypatch.setattr(ddsp_pack, "HOME", tmp_path / "models/ddsp-v2")
    from cover import v1_infer
    monkeypatch.setattr(v1_infer, "ROOT", tmp_path)
    p = tmp_path / "song.wav"
    p.touch()
    song = str(p)
    args = args_for([song])
    assert args.index_rate == .52 and args.voice == "stage06" and args.fullness == "natural"
    assert (args.backing_mode, args.mix_mode) == ("parts", "ensemble")
    assert args_for([song, "--voice", "harmonic"]).voice == "harmonic"
    assert args.quality == "full" and args.lead and args.dereverb
    assert args_for([song,"--voice","selected"]).index_rate == .55
    # The CLI alias high selects the high-register generator, never the old augmentation run.
    assert args_for([song, "--voice", "high"]).voice == "stage20"
    for name in set(assets.VOICE_LABELS) - {"archPitch", "harmonic", "silk", "selected", "stage06", "high"}:
        with pytest.raises(SystemExit):
            args_for([song, "--voice", name])
    for quality in ("quick", "studio", "ensemble"):
        with pytest.raises(SystemExit):
            args_for([song, "--quality", quality])
    for option in ("dynamics", "source", "both"):
        assert args_for([song,"--voice","archPitch","--fullness",option]).fullness == option
        with pytest.raises(SystemExit):
            args_for([song,"--voice","selected","--fullness",option])
    backing = tmp_path / "band.wav"
    backing.touch()
    guide = args_for([song,"--backing",str(backing)])
    assert guide.quality == "guide" and not guide.lead and not guide.dereverb
    assert (guide.backing_mode, guide.mix_mode, guide.ai_harmony) == ("parts", "ensemble", False)
