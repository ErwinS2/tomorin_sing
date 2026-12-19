import json
import pytest
from training import vocal_listen as player


def setup_catalog(tmp_path, monkeypatch):
    home = tmp_path / "训练素材" / "发声分类"
    home.mkdir(parents=True)
    monkeypatch.setattr(player, "ROOT", tmp_path)
    monkeypatch.setattr(player, "HOME", home)
    def install(*entries):
        items = []
        for key, path in entries:
            (tmp_path / path).write_bytes(b"RIFF")
            items.append(dict(id=key, listen=path, group="web", title="气声"))
        (home / "分类结果.json").write_text(json.dumps(items), encoding="utf8")
        return player.bundle()
    return install


def test_player_only_maps_allowed_clips(tmp_path, monkeypatch):
    setup = setup_catalog(tmp_path, monkeypatch)
    path = "训练素材/片段.wav"
    page, clips = setup(("W001", path))
    assert clips == {"/audio/W001.wav": tmp_path / path}
    assert b"/audio/W001.wav" in page and b"__RECORDS__" not in page
    assert "网络候选" in page.decode("utf8")
    with pytest.raises(ValueError):
        setup(("W001", path), ("W001", path))


@pytest.mark.parametrize("entry", [
    ("W001", "其他.wav"), ("W001", "训练素材/候选.json"),
    ("W/01", "训练素材/候选.wav"), ("W001", "训练素材/../其他.wav")
])
def test_player_rejects_non_catalog_paths(tmp_path, monkeypatch, entry):
    with pytest.raises(ValueError):
        setup_catalog(tmp_path, monkeypatch)(entry)
