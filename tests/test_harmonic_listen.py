import json
import re
from types import SimpleNamespace

import pytest
import soundfile as sf

from training import body_listen, harmonic_listen as trial


def test_loopback_routes_and_labels_are_isolated():
    original = body_listen.Player.allowed.copy()
    app = trial.player()
    routes = app.Player.allowed
    assert app.PORT == 17866 and app.BASE == trial.BASE
    assert "/harmonic_compare.js" in routes and "/body_compare.js" not in routes
    assert routes["/manifest.json"][1] == trial.SITE / "manifest.json"
    audio = [p for mime, p in routes.values() if mime == "audio/wav"]
    assert len(audio) == 52 and all(p.is_relative_to(trial.SITE / "audio") for p in audio)
    assert body_listen.Player.allowed == original and body_listen.PORT == 17864
    assert body_listen.LABELS["B"][0] == "自主力度"
    assert app.LABELS["B"][0] == "上轮组合"
    # Inspect the handler without opening a socket or publishing local files.
    errors = []
    request = SimpleNamespace(headers={"Host": "127.0.0.1:17864"}, path="/../private",
                              send_error=errors.append, allowed=routes)
    app.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17866"
    app.Player.do_GET(request)
    assert errors == [403, 404]


def test_pack_reuses_verified_quartets_and_embeds_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "BASE", tmp_path)
    monkeypatch.setattr(trial, "SITE", tmp_path / "site")
    monkeypatch.setattr(trial, "OUT", tmp_path / "offline.html")
    app = trial.player()
    monkeypatch.setattr(trial, "player", lambda: app)
    monkeypatch.setattr(sf, "info", lambda _: SimpleNamespace(
        frames=16*44100, channels=2, samplerate=44100, subtype="PCM_24"))
    monkeypatch.setattr(app, "room_table", lambda _: dict.fromkeys("ABCD", [1.] * 31))
    for i in range(4):
        files = {}
        folder = trial.SITE / "audio" / str(i)
        folder.mkdir(parents=True)
        for name in app.FILES:
            path = folder / (name + ".wav")
            path.write_bytes(f"sample-{i}-{name}".encode())
            files[name] = dict(sha256=app.digest(path), lufs=-18, dbtp=-1.2)
        row = dict(title=f"片段 {i}</script>", artist="原唱", start=13, duration=16,
                   review=[dict(offset_s=4, duration_s=.5)], checks=dict(files=files))
        work = trial.BASE / "work" / str(i)
        work.mkdir(parents=True)
        (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    trial.pack()
    page = trial.OUT.read_text("utf8")
    assert page.count('id="audio/') == 52 and 'src="./' not in page and 'href="./' not in page
    assert "xiaodeng.harmonic.v1." in page and "xiaodeng.body.v1." not in page
    assert 'id="room"' in page and "多谐波架构对照" in page
    assert "共用权重" in page and "歌声饱满度对照" not in page
    manifest = app.read(trial.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)) == manifest
    assert len(manifest["songs"]) == 4 and manifest["room"] == 8
    for song in manifest["songs"]:
        versions = song["variants"]
        assert [v["name"] for v in versions] == ["原清浊", "上轮组合", "自然档", "饱满档"]
        assert all(v["gains"][8] == 1 and v["room"].endswith("_room.wav") for v in versions)
    # An inconsistent later render must not replace the usable listening page.
    (folder / "D_room.wav").write_bytes(b"modified")
    with pytest.raises(ValueError, match="D_room"):
        trial.pack()
    assert trial.OUT.read_text("utf8") == page
