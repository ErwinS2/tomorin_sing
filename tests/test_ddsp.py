"""DDSP 2.0 invariants. No downloaded assets, private recordings or CUDA required."""

from hashlib import sha256
import zipfile

import numpy as np
import pytest
import torch

import ddsp_pack as pack
from sing import args_for
from cover.ddsp.acoustic import register
from cover.ddsp.protection import envelope
from cover.ddsp.runtime import cutpoints, phase_start
from cover.ddsp.support import compensate


def test_register_moves_only_the_acoustic_reference():
    f0 = torch.tensor([440.0, 800.0, 1100.0, 1400.0]).view(4, 1, 1).expand(4, 100, 1)
    before = f0.clone()
    reference = register(f0)
    assert torch.equal(f0, before)
    assert torch.equal(f0[:2], reference[:2])
    assert reference[2, 25, 0].item() == pytest.approx(980.0, abs=0.1)
    torch.testing.assert_close(reference[2:], f0[2:] / 2 ** (2 / 12))


def test_phase_and_cuts_follow_the_song_across_chunks():
    f0 = torch.linspace(400.0, 1400.0, 241).view(1, -1, 1)
    phase = phase_start(f0)
    increments = (f0[:, :-1].double() * 512 + torch.diff(f0.double(), dim=1) * 256.5) / 44100.0
    expected = increments.cumsum(1).remainder(1.0)
    assert phase[0, 0, 0] == 0.0
    torch.testing.assert_close(phase[:, 1:], expected.float())
    controls = np.ones((3800, 11), dtype=np.float32)
    controls[880:910, 1] = 0.0
    cuts = cutpoints(controls)
    assert cuts[0] == 0 and cuts[-1] == len(controls)
    assert 880 <= cuts[1] < 910 and max(np.diff(cuts)) <= 1290


def test_pre_vocoder_support_needs_a_stable_fundamental_and_a_real_loss():
    controls = torch.zeros((6, 96, 11))
    controls[:, :, 0] = 1200.0
    controls[:, :, 2:5] = 1.0
    controls[1, :, 0] = 540.0
    controls[2, :, 9] = 1.0
    controls[3, :, 10] = 1.0
    controls[4, :, 2] = 0.0
    centers = torch.arange(100.0, 12900.0, 100.0)
    prior = torch.full((6, 96, 128), -10.0)
    prior[:, :, 11] = 1.0
    mel = prior - 2.0
    mel[5] = prior[5]
    out, amount = envelope(mel, prior, controls, centers)
    assert torch.equal(out[1:], mel[1:])
    assert torch.equal(out[:, :6], mel[:, :6])
    assert 0 < amount[0, 60].item() <= 8.5001
    assert (out - mel)[0, 60, 11] > (out - mel)[0, 60, 17] > 0.0


def test_weak_sustain_does_not_copy_guide_or_fill_rests():
    h = np.repeat([440.0, 0.0, 1200.0, 0.0], [80, 20, 125, 15]).astype("f")
    source = np.repeat(h, 441)
    x = (0.12 * np.sin(2 * np.pi * np.cumsum(source, dtype=np.float64) / 44100)).astype("f")
    x[source == 0.0] = 0.0
    dry = x.copy()
    dry[source > 1000] *= 0.32
    out, report = compensate(dry, x, h)
    other, _ = compensate(dry, -x, h)
    assert np.array_equal(out, other)
    # Linear interpolation between 10 ms frame centres starts half a hop early.
    attack = int(117.5 * 441)
    assert np.array_equal(out[:attack], dry[:attack])
    assert np.array_equal(out[source < 950], dry[source < 950])
    assert 0 < report["affected"] < 125 and 0 < report["peak"] <= 6.11
    assert np.std(out) > np.std(dry)
    for pitch in (h * 0, h * 0.5):
        assert np.array_equal(compensate(dry, x, pitch)[0], dry)
    assert np.array_equal(compensate(dry, x, h, strength=0.0)[0], dry)
    with pytest.raises(ValueError):
        compensate(dry, x[:-1], h)


def test_install_exact_members_and_reject_conflicts(tmp_path, monkeypatch):
    home = tmp_path / "models"
    archive = tmp_path / "test.zip"
    data = b"model"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("singer.pt", data)
        z.writestr("../outside.txt", b"ignored")
    monkeypatch.setattr(pack, "HOME", home)
    monkeypatch.setattr(pack, "SOURCES", {archive.name: ("offline", pack.digest(archive))})
    monkeypatch.setattr(
        pack,
        "FILES",
        {
            "singer.pt": (archive.name, "singer.pt", len(data), sha256(data).hexdigest()),
        },
    )
    pack.install(tmp_path)
    assert pack.resolve()["singer.pt"].read_bytes() == data
    assert not (tmp_path / "outside.txt").exists()
    bad = b"wrong"
    (home / "singer.pt").write_bytes(bad)
    with pytest.raises(ValueError, match="校验失败"):
        pack.resolve()
    with pytest.raises(ValueError, match="拒绝覆盖"):
        pack.install(tmp_path)
    assert (home / "singer.pt").read_bytes() == bad


def test_ddsp_cli_flags_are_independent(tmp_path):
    source = tmp_path / "vocal.wav"
    source.touch()
    base = [str(source), "--voice", "ddsp", "--pitch", "12"]
    a = args_for(base)
    assert a.index_rate == 0 and a.ddsp_protect and a.ddsp_support
    assert not a.literal_backing
    a = args_for(base + ["--no-ddsp-protect"])
    assert not a.ddsp_protect and a.ddsp_support
    a = args_for(base + ["--no-ddsp-support"])
    assert a.ddsp_protect and not a.ddsp_support
    for extra in (["--index-rate", ".52"], ["--noise-scale", ".3"], ["--body-dynamics"]):
        with pytest.raises(SystemExit):
            args_for(base + extra)
    with pytest.raises(SystemExit):
        args_for([str(source), "--voice", "regular", "--ddsp-support"])
