"""No models or GPU needed. Check only synthetic metadata and in-memory doubles."""
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from training import features10 as f


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "ROOT", tmp_path)
    root = tmp_path/"训练记录"/"数据集10"
    monkeypatch.setattr(f, "HOME", root)
    (root/"净化").mkdir(parents=True)
    return root


def sample(uid, kind, seconds=1.23, freq=234):
    n = round(100*seconds)
    path = f.HOME/"净化"/(uid+".wav")
    y = (.4*np.cos(2*np.pi*freq*np.arange(n*400)/40000)).astype("f")
    sf.write(path, y, 40000, subtype="FLOAT")
    row = dict(id=uid, kind=kind, title="一首歌", sha256=f.digest(path),
               file=path.relative_to(f.ROOT).as_posix(), frames=n)
    f.write(path.with_suffix(".json"), row)
    return row


class Pitch:
    def __init__(self, hz):
        self.hz = hz

    def infer_from_audio(self, x, thred):
        assert thred == .03
        n = len(x)//160
        assert n >= 300
        hz = np.full(n+1, self.hz, dtype="f")
        hz[:100] = hz[n-100:] = 72
        return hz


class Encoder:
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, x):
        frames = int(x.shape[-1]//320)-1
        values = torch.arange(frames).float()[None, :, None]+self.offset
        return SimpleNamespace(last_hidden_state=values.expand(-1, -1, 768))


def mock_extractor(hz=640, offset=1):
    encoder = object.__new__(f.Extractor)
    encoder.pitch = Pitch(hz)
    encoder.hubert = Encoder(offset)
    return encoder


def test_odd_length_extracts_exact_grid_and_keeps_high_f0(home):
    row = sample("T001", "real")
    assert f.ensure(row, lambda: mock_extractor(1040))
    assert not f.ensure(row, lambda: pytest.fail("cache hit loaded models"))
    dest, receipt = f.locations(row)
    hz, bank = f.verify_clip(dest, row)
    assert hz.shape == (123,) and np.all(hz == 1040.)
    assert bank.shape == (62, 768)
    np.testing.assert_array_equal(bank[:,0], np.arange(62)+26)
    assert f.read(receipt)["statistics"]["above_1000_s"] == 1.23


def test_cache_is_replaced_when_cleaned_audio_changes(home):
    first = sample("T001", "real")
    assert f.ensure(first, mock_extractor)
    dest, _ = f.locations(first)
    original = f.digest(dest)
    second = sample("T001", "real", freq=257)
    with pytest.raises(ValueError, match="摘要"):
        f.waveform(first)
    assert f.ensure(second, mock_extractor)
    assert f.digest(dest) != original
    dest.write_bytes(b"partial")
    assert f.ensure(second, mock_extractor)
    f.verify_clip(dest, second)


@pytest.mark.parametrize("changes", [
    dict(id="../T1"), dict(kind="ai"), dict(frames=99), dict(split="holdout"),
    dict(sha256="0"*64), dict(file="../../a.wav"), dict(title=""),
])
def test_reject_invalid_metadata(changes, home):
    row = sample("T001", "real")
    with pytest.raises(ValueError):
        f.source(dict(row, **changes))


def test_reject_non_mono_wrong_rate_or_truncated(home):
    row = sample("T001", "real")
    p = f.source(row)
    y = f.waveform(row)
    for source, sr in ((y, 44100), (np.stack([y,y], 1), 40000), (y[:-1], 40000),
                       (y*0, 40000), (y*3, 40000)):
        sf.write(p, source, sr, subtype="FLOAT")
        with pytest.raises(ValueError):
            f.waveform(dict(row, sha256=f.digest(p)))


def test_selection_requires_exact_matching_records_and_real(home):
    r = sample("T001", "real")
    a = sample("A001", "ai", freq=425)
    for rows in ([r, r], [dict(r, title="other")], [a], []):
        f.write(home/"入选.json", rows)
        with pytest.raises(ValueError):
            f.selected()
    assert list(f.incoming("ai")) == [a]


def test_publish_validates_real_only_and_excludes_unselected(home):
    r = sample("T001", "real")
    a = sample("A001", "ai", freq=440)
    s = sample("S001", "synthetic", freq=535)
    other = sample("T002", "real", freq=312)
    for i, row in enumerate((r,a,s,other)):
        f.ensure(row, lambda: mock_extractor(200+i*170, i*100))
    f.write(home/"入选.json", [r,a,s])
    args = Namespace(finalize=False, watch=True, kind=None, timeout=1)
    result = f.run(args)
    assert result["vectors"]==62 and result["clips"]==3
    assert result["by_kind"]["real"]["c5_frames"] == 0
    assert result["by_kind"]["synthetic"]["c5_frames"] == 123
    assert [e["id"] for e in result["entries"] if e["index_range"]] == ["T001"]
    assert {p.stem for p in (home/"特征/train").glob("*.npz")} == {"T001","A001","S001"}
    assert f.verify()==f.publish(f.selected())==result
    assert np.all(f.voice.Retrieval(home/"voice.index").vectors[:,0]<100)
    f.write(home/"入选.json", [r,a])
    with pytest.raises(ValueError):
        f.verify()
    new = f.publish(f.selected())
    assert new["clips"]==2 and not (home/"特征/train/S001.npz").exists()
    assert len(list((home/"特征").glob("历史-*/train/S001.npz"))) == 1


def test_reject_tampered_train_and_extra_waveform(home):
    row = sample("T001", "real")
    f.write(home/"入选.json", [row])
    f.ensure(row, mock_extractor)
    f.publish(f.selected())
    folder = home/"特征/train"
    (folder/"extra.npz").write_bytes(b"extra")
    with pytest.raises(ValueError):
        f.verify()
    f.publish(f.selected())
    (folder/"T001.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="缓存过期"):
        f.verify()
