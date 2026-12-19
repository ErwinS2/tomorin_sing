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


def test_descriptive_archive_names_restore_to_existing_paths(package, monkeypatch):
    archive, payload = package
    aliases = {"voice/index": "weights/voice.index", "voice/weight": "weights/singer.pth"}
    monkeypatch.setattr(vp, "ARCHIVE_NAMES", aliases)
    with ZipFile(archive, "w") as out:
        for key in reversed(list(payload)):
            out.writestr(aliases[key], payload[key])
    vp.restore(archive)
    assert {key: (vp.ROOT / key).read_bytes() for key in payload} == payload
    assert not (vp.ROOT / "weights").exists()


def test_partial_rename_is_rejected(package, monkeypatch):
    archive, payload = package
    aliases = {"voice/index": "weights/voice.index", "voice/weight": "weights/singer.pth"}
    monkeypatch.setattr(vp, "ARCHIVE_NAMES", aliases)
    with ZipFile(archive, "w") as out:
        out.writestr("weights/voice.index", payload["voice/index"])
        out.writestr("voice/weight", payload["voice/weight"])
    with pytest.raises(ValueError, match="文件清单"):
        vp.restore(archive)
    assert not vp.ROOT.exists()


def test_install_and_offline_reuse(package, monkeypatch):
    archive, payload = package
    calls = []

    def download(path, url, sha):
        calls.append((url, sha))
        path.parent.mkdir(parents=True)
        path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(vp, "download", download)
    vp.install()
    vp.install()
    assert calls == [(vp.URL, vp.SHA256)]
    assert {key: (vp.ROOT / key).read_bytes() for key in payload} == payload


def test_reject_mixed_receipts(package, monkeypatch):
    archive, payload = package
    other = {key: (3, hashlib.sha256(b"new").hexdigest()) for key in payload}
    monkeypatch.setattr(vp, "PUBLIC", other)
    with ZipFile(archive, "w") as out:
        out.writestr("voice/index", b"one")
        out.writestr("voice/weight", b"new")
    with pytest.raises(ValueError, match="发布记录"):
        vp.restore(archive)
    assert not vp.ROOT.exists()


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
