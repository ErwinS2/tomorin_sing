import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from cover import melodyne


@pytest.fixture
def song(tmp_path):
    folder = tmp_path / "结果"
    folder.mkdir()
    dest = tmp_path / "输入"
    count = 65536 + 31
    report = dict(input="周杰伦-搁浅.m4a", sample_rate=44100, samples_per_channel=count)
    (folder / "处理记录.json").write_text(json.dumps(report), "utf8")
    for name, value in [("01_原人声", .25), ("02_原伴奏", .9), ("03_主唱", .1),
                        ("04_和声", .35), ("07_混音用伴奏", .6)]:
        sf.write(folder / f"{name}.wav", np.full((count, 2), value, "f"), 44100, subtype="FLOAT")
    return folder, dest


def test_independent_float_pair_reuse_and_edit_protection(song):
    folder, dest = song
    a, b = melodyne.export_pair(folder, dest)
    assert a.parent == b.parent == dest and len(list(dest.iterdir())) == 2
    assert "周杰伦-搁浅" in a.name and "导唱" in a.name and "伴奏" in b.name
    for path, src in [(a, folder / "01_原人声.wav"), (b, folder / "02_原伴奏.wav")]:
        assert not src.samefile(path)
        assert sf.info(path).subtype == "FLOAT"
        np.testing.assert_array_equal(sf.read(path)[0], sf.read(src)[0])
    assert (a, b) == melodyne.export_pair(folder, dest)
    with sf.SoundFile(a, "r+") as f:
        f.seek(-1, 2)
        f.write(np.zeros((1, 2), "f"))
    edited = a.read_bytes()
    second = melodyne.export_pair(folder, dest)
    assert not set(second) & {a, b}
    assert a.read_bytes() == edited
    assert second == melodyne.export_pair(folder, dest)
    second[1].unlink()
    third = melodyne.export_pair(folder, dest)
    assert not set(second) & set(third) and second[0].exists()


def test_lead_keeps_unshifted_harmony_in_backing_and_preserves_float_over_one(song):
    folder, dest = song
    (folder / "处理记录.json").write_text(json.dumps({"input": "原唱.mp3", "lead_only": True}), "utf8")
    (folder / "01_原人声.wav").unlink()
    a, b = melodyne.export_pair(folder, dest)
    np.testing.assert_allclose(sf.read(a)[0], .1)
    np.testing.assert_allclose(sf.read(b)[0], 1.25)
    assert (a, b) == melodyne.export_pair(folder, dest)


def test_never_reuses_hard_links_or_corrupt_wav(song, monkeypatch):
    folder, dest = song
    a, b = melodyne.export_pair(folder, dest)
    # A sandbox may forbid creating hard links. Simulate a second link in stat.
    real_stat = Path.stat

    def linked_stat(path, **kwargs):
        info = real_stat(path, **kwargs)
        if path != a:
            return info
        values = list(info)
        values[3] = 2  # st_nlink
        return os.stat_result(values)

    monkeypatch.setattr(Path, "stat", linked_stat)
    other = melodyne.export_pair(folder, dest)
    assert a not in other
    other[0].write_bytes(b"bad")
    assert not set(other) & set(melodyne.export_pair(folder, dest))
    assert other[0].read_bytes() == b"bad" and b.exists()


@pytest.mark.parametrize("problem", ["missing", "short", "rate", "nonfinite"])
def test_rejects_bad_stems_without_partial_export(song, problem):
    folder, dest = song
    b = folder / "02_原伴奏.wav"
    if problem == "missing":
        b.unlink()
    else:
        data, rate = sf.read(b)
        if problem == "short":
            data = data[:-1]
        elif problem == "rate":
            rate = 48000
        else:
            data[-1] = np.nan
        sf.write(b, data, rate, subtype="FLOAT")
    with pytest.raises(ValueError):
        melodyne.export_pair(folder, dest)
    assert not list(dest.iterdir())


def test_exe_is_only_the_requested_path(monkeypatch):
    expected = Path(r"C:\Program Files\Celemony\Melodyne 5\Melodyne.exe")
    monkeypatch.setattr(Path, "is_file", lambda p: p == expected)
    assert melodyne.melodyne_exe() == expected
    monkeypatch.setattr(Path, "is_file", lambda p: False)
    assert melodyne.melodyne_exe() is None
