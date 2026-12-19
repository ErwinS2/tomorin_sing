"""Small stand-alone archive fixture. Never reads the user's songs."""
import json
import os
import wave
from urllib.parse import unquote

import pytest

from training import archive08 as ar


@pytest.fixture
def library(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    monkeypatch.setattr(ar, "ROOT", root)
    monkeypatch.setattr(ar, "ARCHIVE", root / "音频归档")
    ar._verified.cache_clear()
    return root


def sample(path, value=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 8000, 8000, "NONE", "uncompressed"))
        f.writeframes(bytes([value, 0])*8000)
    return path


def source(library):
    return sample(library / "训练记录/制作04-整曲融合/试听/H.wav")


@pytest.fixture
def hardlinks(library):
    # Windows AppContainer does not allow CreateHardLink even in its own Temp.
    probe = library/"support"
    probe.touch()
    try:
        os.link(probe,library/"support.link")
    except PermissionError:
        pytest.skip("The OS denies hard links in the test directory")


def player_fixture(library):
    # File serving also works after an original path is retired. Exercise the
    # reader on copied WAVs without requiring a hard-link-enabled filesystem.
    source(library)
    data=ar.scan()
    row=next(ar._tracks(data))
    sample(ar.ARCHIVE/row["path"])
    (ar.ARCHIVE/ar.INDEX).write_text(json.dumps(data),encoding="utf8")
    return data


def test_closed_discovery_leaves_other_jobs_and_inputs_alone(library):
    before = source(library)
    for name in ("输入/声源.wav","训练素材/抽听.wav","分轨库/试听/H.wav",
                 "训练记录/架构07/试听/1/E_dry.wav","训练记录/新模型/试听/旧歌.wav",
                 "训练记录/纯净微调/抽听.wav","输出/浪漫血液_K整曲融合/05_AI干声.wav",
                 "输出/新成品/新作.wav","输出/陌生速听.wav","mv_penguin/sample.wav"):
        sample(library / name)
    plan = ar.scan()
    assert not ar.ARCHIVE.exists() and plan["total"]==1
    assert next(ar._tracks(plan))["source"]==before.relative_to(library).as_posix()


def test_index_and_links(library, hardlinks):
    a=source(library)
    b=sample(a.with_name("K.wav"))
    c=sample(library/"输出/安静 经典与精训对照.wav", value=5)
    digests = {f:ar._hash(f) for f in (a,b,c)}
    result = ar.build()
    assert (result["total"],result["unique"])==(3,2)
    assert result["initial_files"]==3 and result["consolidated_paths"]==1
    assert result["initial_bytes"]-result["physical_bytes"]==a.stat().st_size
    assert a.samefile(b) and not a.samefile(c)
    assert result == ar.verify() == ar.build()
    directory=unquote((ar.ARCHIVE/"目录.md").read_text("utf8"))
    for row in ar._tracks(result):
        old = library/row["source"]
        assert ar._hash(old)==digests[old]
        dest = ar.resolve_track(row["id"])
        assert dest.is_absolute() and dest.is_relative_to(ar.ARCHIVE)
        assert dest.samefile(old) and row["path"] in directory
        assert row["seconds"] == 1 and row["sha256"] == digests[old]
    a.unlink()
    assert b.exists() and ar.resolve_track(next(ar._tracks(result))["id"]).exists()


def test_resolver_rejects_paths_or_index_tampering(library):
    data=player_fixture(library)
    for key in ("../source.wav","1"*24,"a"*23,None):
        with pytest.raises(FileNotFoundError):
            ar.resolve_track(key)
    row=next(ar._tracks(data))
    row["path"]="../输出/别的音频.wav"
    (ar.ARCHIVE/ar.INDEX).write_text(json.dumps(data),encoding="utf8")
    with pytest.raises(ValueError):
        ar.resolve_track(row["id"])


def test_changed_bytes_or_lost_link(library):
    row=next(ar._tracks(player_fixture(library)))
    dest=ar.resolve_track(row["id"])
    dest.unlink()
    sample(dest,5)
    with pytest.raises(ValueError):
        ar.verify()
    with pytest.raises(ValueError):
        ar.resolve_track(row["id"])


def test_no_merging_if_duplicates_are_linked_outside_inventory(library, hardlinks):
    a=source(library)
    b=sample(a.with_name("K.wav"))
    os.link(a,library/"excluded.wav")
    with pytest.raises(ValueError):
        ar.build()
    assert not a.samefile(b) and not (ar.ARCHIVE / ar.INDEX).exists()


def test_does_not_union_editable_exports(library):
    a=source(library)
    b=sample(library/"输出/安静 经典与精训对照.wav")
    with pytest.raises(ValueError):
        ar._consolidate(ar.scan())
    assert not a.samefile(b) and ar._hash(a)==ar._hash(b)
