import json
import re
from types import SimpleNamespace

import pytest
import soundfile as sf

from training import body_listen, harmonic_listen, silk_listen as trial


def test_routes_are_trial_only_and_old_players_keep_their_settings():
    previous = harmonic_listen.player()
    current = trial.player()
    assert current.PORT == 17868 and current.BASE == trial.BASE
    assert previous.PORT == 17866 and previous.LABELS["D"][0] == "饱满档"
    assert body_listen.PORT == 17864 and body_listen.LABELS["D"][0] == "两者结合"
    assert "/harmonic_compare.js" in previous.Player.allowed
    routes = current.Player.allowed
    assert "/silk_compare.js" in routes and "/harmonic_compare.js" not in routes
    assert routes["/manifest.json"][1] == trial.SITE / "manifest.json"
    waves = [path for mime, path in routes.values() if mime == "audio/wav"]
    assert len(waves) == 52 and all(p.is_relative_to(trial.SITE / "audio") for p in waves)
    errors = []
    request = SimpleNamespace(headers={"Host": "127.0.0.1:17866"}, path="/../work/0/metrics.json",
                              send_error=errors.append, allowed=routes)
    current.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17868"
    current.Player.do_GET(request)
    assert errors == [403, 404]


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "BASE", tmp_path)
    monkeypatch.setattr(trial, "SITE", tmp_path / "site")
    monkeypatch.setattr(trial, "OUT", tmp_path / "offline.html")
    app = trial.player()
    monkeypatch.setattr(trial, "player", lambda: app)
    monkeypatch.setattr(sf, "info", lambda _: SimpleNamespace(
        frames=16*44100, channels=2, samplerate=44100, subtype="PCM_24"))
    monkeypatch.setattr(app, "room_table", lambda _: dict.fromkeys("ABCD", [1.] * 31))
    for i in range(4):
        folder = trial.SITE / "audio" / str(i)
        folder.mkdir(parents=True)
        files = {}
        for name in app.FILES:
            path = folder / (name + ".wav")
            path.write_bytes(f"sample-{i}-{name}".encode())
            files[name] = dict(sha256=app.digest(path), lufs=-18, dbtp=-1.2)
        row = dict(title=f"试听 {i}</script>", artist="原唱", start=40, duration=16,
                   review=[dict(offset_s=8.4, duration_s=.4, score=3),
                           dict(offset_s=.32, duration_s=.4, score=2)],
                   checks=dict(files=files))
        work = trial.BASE / "work" / str(i)
        work.mkdir(parents=True)
        (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    return app


def test_default_dry_blind_votes_review_order_and_self_contained_page(session):
    trial.pack()
    page = trial.OUT.read_text("utf8")
    manifest = session.read(trial.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)) == manifest
    assert page.count('id="audio/') == 52 and 'src="./' not in page and 'href="./' not in page
    assert "去毛刺四版试听" in page and "饱满档" not in page and "rich" not in page
    assert "xiaodeng.silk.v1." in page and "xiaodeng.body." not in page and "xiaodeng.harmonic." not in page
    assert 'let track = "dry", lastTrack = "dry"' in page
    assert "盲听" in page and "entry.blind ? manifest.room : room" in page
    assert 'id="room"' in page and "原自然版疑似有毛刺" in page
    assert len(manifest["songs"]) == 4 and manifest["room"] == 8
    for song in manifest["songs"]:
        assert song["review"] == [{"offset_s": 8.4, "duration_s": .4}, {"offset_s": .32, "duration_s": .4}]
        assert [v["name"] for v in song["variants"]] == ["原自然版", "周期与噪声", "谐波与清浊", "五项联合"]
        assert all(v["gains"][8] == 1 and v["room"].endswith("_room.wav") for v in song["variants"])


def test_bad_audio_or_out_of_bounds_marker_does_not_publish(session):
    metrics = trial.BASE / "work" / "3" / "metrics.json"
    row = session.read(metrics)
    original = metrics.read_bytes()
    row["review"][0]["offset_s"] = 15.91
    metrics.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match="标记"):
        trial.pack()
    metrics.write_bytes(original)
    (trial.SITE / "audio" / "3" / "D_dry.wav").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="D_dry"):
        trial.pack()
    assert not trial.OUT.exists() and not (trial.SITE / "manifest.json").exists()
