import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cover import conditioner as c, voice
from cover.conditions import acoustic_features
from training import engine as e
from vendor.rvc.models import TextEncoder


@pytest.mark.parametrize("mode", ["pitch", "energy", "both"])
def test_residual_is_neutral_and_only_learns_the_requested_inputs(mode):
    encoder = TextEncoder(768, 8, 8, 32, 2, 1, 3, 0).eval()
    args = (torch.randn(2, 10, 768), torch.ones(2, 10, dtype=torch.long), torch.tensor([10, 7]))
    cond = torch.randn(2, 10, 3)
    original = encoder(*args)
    state = torch.get_rng_state()
    net = SimpleNamespace(enc_p=encoder)
    c.attach(net, mode)
    assert torch.equal(state, torch.get_rng_state())
    assert c.mode_from(c.metadata(net)) == mode
    result = encoder(*args, acoustic=cond)
    assert all(torch.equal(a, b) for a, b in zip(original, result))
    with pytest.raises(ValueError):
        encoder(*args)
    with pytest.raises(ValueError):
        encoder(*args, acoustic=cond[:, :-1])
    result[0].square().sum().backward()
    branch = encoder.acoustic
    for path in branch.children():
        assert path[-1].weight.grad.norm() > 0
    torch.optim.SGD(branch.parameters(), lr=.0001).step()
    assert not torch.equal(original[0], encoder(*args, acoustic=cond)[0])
    for i in range(3):
        copy = cond.clone()
        copy[..., i] += 1
        same = torch.equal(encoder(*args, acoustic=cond)[0], encoder(*args, acoustic=copy)[0])
        assert same == ((mode == "pitch" and i == 2) or (mode == "energy" and i < 2))


def test_cropping_does_not_renormalize_energy(tmp_path):
    wave = np.random.default_rng(3).normal(0, .2, 360*400).astype("f").clip(-1, 1)
    pitch = np.linspace(130, 780, 360, dtype="f")
    path = tmp_path / "test.npz"
    np.savez(path, audio=wave, f0=pitch, phone=np.ones((360, 768), "f"))
    regular = e._batch([path], "cpu", random.Random(2026))
    extended = e._batch([path], "cpu", random.Random(2026), conditioned=True)
    assert all(torch.equal(a,b) for a,b in zip(regular, extended[:6]))
    start = random.Random(2026).randrange(61)
    assert np.array_equal(extended[-1][0].numpy(), acoustic_features(wave, 40000, pitch)[start:start+300])


def test_load_rejects_unknown_or_incomplete_modes():
    assert c.mode_from({}) == "none"
    for state in ({"conditioning":"both"}, {"conditioning":"garbage", "condition_version":1}):
        with pytest.raises(ValueError):
            c.mode_from(state)


def test_inference_uses_transposed_pitch_and_exact_overlap(monkeypatch):
    seen = []
    class Net:
        conditioning = "both"
        def infer(self, feats, length, pitch, f0, spk, acoustic):
            assert f0.shape[1] == feats.shape[1] == acoustic.shape[1]
            seen.append(acoustic[0].numpy())
            return (torch.zeros(1, 1, feats.shape[1]*400),)
    def hubert(x):
        return SimpleNamespace(last_hidden_state=torch.zeros(1, x.shape[1]//320-1, 768))
    monkeypatch.setattr(voice, "resample", lambda x, *_: x)
    wave = np.linspace(-.9, .9, 240*160, dtype="f")
    pitch = np.full(240, 220, dtype="f")
    pitch[120:140] = 0
    voice.convert(wave, pitch, [0, 120, 240], {"rvc_semitones":12}, "cpu", 0, 96000,
                  lambda *_: None, loaded=(hubert, Net(), 40000, None))
    expected = acoustic_features(wave, 16000, 2*pitch)
    assert np.array_equal(seen[0][150:274], expected[:124])
    assert np.array_equal(seen[1][150:274], expected[116:])


def test_conditioned_resume_keeps_optimizer_groups_and_random_draws(tmp_path, monkeypatch):
    class G(nn.Module):
        def __init__(self, *args, **kw):
            super().__init__()
            self.enc_p = nn.Linear(1, 1)
            self.enc_p.hidden_channels = 1
        def forward(self, phone, lengths, pitch, f0, spec, lens, speakers, acoustic=None):
            x = self.enc_p(f0[..., None]/300)
            if acoustic is not None:
                x = self.enc_p.acoustic(x, acoustic)
            fake = x[:, :32, 0].repeat_interleave(400, dim=-1)[:,None]
            z = x.transpose(1,2)
            mask = torch.ones_like(z)
            return fake, lengths-32, None, mask, (z, z, z*.5, z*.01, z, z*.1)
    class D(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.tensor(.01))
        def forward(self, real, fake):
            r, f = real*self.w, fake*self.w
            return [r], [f], [[r]], [[f]]
    monkeypatch.setattr(e, "SynthesizerTrnMs768NSFsid", G)
    monkeypatch.setattr(e, "MultiPeriodDiscriminatorV2", D)
    monkeypatch.setattr(e, "_load_base", lambda *_: None)
    data = tmp_path/"train"
    data.mkdir()
    for i in range(2):
        np.savez(data/f"{i}.npz", audio=np.linspace(-.4,.4,40000,dtype="f"),
                 f0=np.full(100,220,dtype="f"),phone=np.ones((100,768),"f"))
    def run(tag, **opts):
        e.train(tmp_path, tmp_path/tag, None, None, epochs=1, batch_size=1, save_every=1, device="cpu", **opts)
        return torch.load(tmp_path/tag/"resume.pt", weights_only=True)
    run("base")
    options = dict(conditioning="both", initialize_from=tmp_path/"base"/"resume.pt")
    ref = run("ref", **options)
    run("split", max_steps=1, **options)
    with pytest.raises(ValueError, match="架构"):
        run("split", resume=True, conditioning="pitch")
    actual = run("split", resume=True)
    assert c.mode_from(actual) == "both"
    a,b = actual["opt_g"]["param_groups"]
    assert b["lr"] == a["lr"]*c.LR_FACTOR
    for key in ("g", "d", "rng"):
        torch.testing.assert_close(ref.pop(key), actual.pop(key), rtol=0, atol=0)
    for key in ("opt_g", "opt_d"):
        torch.testing.assert_close(ref[key].pop("state"), actual[key].pop("state"), rtol=0, atol=0)
    assert ref == actual
