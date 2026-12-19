"""Exercises the offline restore contract without any real weights."""
import hashlib
from zipfile import ZipFile

import pytest

import voicepack as vp


@pytest.fixture
def package(tmp_path, monkeypatch):
    payload = {"voice/index": b"one", "voice/weight": b"two"}
    files = {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in payload.items()}
    monkeypatch.setattr(vp, "FILES", files)
    monkeypatch.setattr(vp, "resolve", lambda voice: None)
    source = tmp_path / "source"
    monkeypatch.setattr(vp, "ROOT", source)
    for key, value in payload.items():
        path = source / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    archive = tmp_path / "voice.zip"
    vp.export(archive)
    with pytest.raises(FileExistsError):
        vp.export(archive)
    monkeypatch.setattr(vp, "ROOT", tmp_path / "fresh")
    return archive, payload


def test_restore_idempotent(package):
    archive, payload = package
    vp.restore(archive)
    vp.restore(archive)
    assert {key: (vp.ROOT / key).read_bytes() for key in payload} == payload


def test_preflight_conflict(package):
    archive, _ = package
    conflict = vp.ROOT / "voice/weight"
    conflict.parent.mkdir(parents=True)
    conflict.write_bytes(b"old")
    with pytest.raises(ValueError, match="已有不同文件"):
        vp.restore(archive)
    assert conflict.read_bytes() == b"old"
    assert not (vp.ROOT / "voice/index").exists()


@pytest.mark.parametrize("name, content", [
    ("../unexpected", b"no"),
    ("voice/weight", b"bad"),
    ("voice/weight", b"bad size"),
])
def test_reject_unexpected_content_before_writing(package, name, content):
    archive, payload = package
    payload[name] = content
    with ZipFile(archive, "w") as out:
        for key, value in payload.items():
            out.writestr(key, value)
    with pytest.raises(ValueError):
        vp.restore(archive)
    assert not vp.ROOT.exists()
