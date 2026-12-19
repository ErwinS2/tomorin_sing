import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import soundfile as sf

from training import silk_ab_listen as trial, silk_listen


def test_trial_isolated_from_original_d_and_loopback_only():
    app = trial.player()
    assert app.PORT == 17870 and app.BASE == trial.ROOT / "训练记录" / "D版毛刺对照"
    assert trial.OUT == trial.ROOT / "输出" / "D版毛刺对照.html"
    previous = silk_listen.player()
    assert previous.PORT == 17868 and previous.LABELS["D"][0] == "五项联合"
    assert previous.Player.allowed["/"][1].parent == silk_listen.SITE
    routes = app.Player.allowed
    assert routes["/"][1].parent == trial.SITE
    assert routes["/manifest.json"][1] == trial.SITE / "manifest.json"
    waves = [path for mime, path in routes.values() if mime == "audio/wav"]
    assert len(waves) == 52 and all(p.is_relative_to(trial.SITE / "audio") for p in waves)
    errors = []
    request = SimpleNamespace(headers={"Host": "127.0.0.1:17868"}, path="/../work/0/metrics.json",
                              allowed=routes, send_error=errors.append)
    app.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17870"
    app.Player.do_GET(request)
    assert errors == [403, 404]


def test_offline_pack_keeps_d_review_order_and_excludes_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "BASE", tmp_path)
    monkeypatch.setattr(trial, "SITE", tmp_path / "site")
    monkeypatch.setattr(trial, "OUT", tmp_path / "offline.html")
    package = trial._package()
    app = package.player()
    monkeypatch.setattr(trial, "_package", lambda: package)
    monkeypatch.setattr(package, "player", lambda: app)
    monkeypatch.setattr(sf, "info", lambda _: SimpleNamespace(
        frames=16*44100, channels=2, samplerate=44100, subtype="PCM_24"))
    monkeypatch.setattr(app, "room_table", lambda _: dict.fromkeys("ABCD", [1.] * 31))
    for i in range(4):
        folder = trial.SITE / "audio" / str(i)
        folder.mkdir(parents=True)
        files = {}
        for name in app.FILES:
            path = folder / (name + ".wav")
            path.write_bytes(f"audio-{i}-{name}".encode())
            files[name] = dict(sha256=app.digest(path), lufs=-18, dbtp=-1.2)
        work = trial.BASE / "work" / str(i)
        work.mkdir(parents=True)
        row = dict(title=f"试听 {i}</script>", artist="原唱", start=40, duration=16,
                   review=[dict(offset_s=8, duration_s=.4, score=3),
                           dict(offset_s=.3, duration_s=.4, score=2)], checks=dict(files=files))
        (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    trial.pack()
    page = trial.OUT.read_text("utf8")
    manifest = app.read(trial.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)) == manifest
    assert page.count('id="audio/') == 52 and 'src="./' not in page and 'href="./' not in page
    assert "D版毛刺对照" in page and "D 原版疑似有毛刺" in page and "原自然版" not in page
    assert "xiaodeng.silk-ab.v1." in page and "xiaodeng.silk.v1." not in page
    assert 'let track = "dry", lastTrack = "dry"' in page
    assert len(manifest["songs"]) == 4 and manifest["room"] == 8
    for song in manifest["songs"]:
        assert song["review"] == [{"offset_s": 8, "duration_s": .4}, {"offset_s": .3, "duration_s": .4}]
        assert [v["id"] for v in song["variants"]] == list("ABCD")
        assert [v["name"] for v in song["variants"]] == ["D 原版", "稳态降噪", "谐波间降噪", "两项联合"]
        assert all(v["gains"][8] == 1 and v["room"].endswith("_room.wav") for v in song["variants"])
    (folder / "A_dry.wav").write_bytes(b"altered")
    with pytest.raises(ValueError, match="A_dry"):
        trial.pack()
    assert trial.OUT.read_text("utf8") == page


@pytest.mark.skipif(not shutil.which("node"), reason="Node is required for the UI state test")
def test_blind_labels_and_vote_do_not_leak_then_reveal_without_switching_audio():
    # Execute the real render, shuffle and vote functions with a minimal DOM.
    # Stop before the network entry point, without starting a browser or a server.
    _, js = trial.templates()
    variants = [dict(id=k, name=v[0], description=v[1], dry=k + "_dry.wav")
                for k, v in trial.LABELS.items()]
    setup = """
const assert = require("node:assert/strict");
const element = () => ({firstChild:{}, lastChild:{}, setAttribute(){},
                        querySelector(){return this}, getContext(){return this}});
const fields = {}, buttons = Array.from({length:4}, element);
const document = {getElementById: id => fields[id] ??= element(),
  querySelectorAll: s => s === "#versions button" ? buttons : []};
const localStorage = {getItem(){return null}, setItem(){}};
Math.random = () => 0;
"""
    probe = """
song = {variants: VARIANTS, token:"test"};
manifest = {songs:[song], room:8};
entry = historyFor(song);
decisions.set(song, entry);
selected = "A";
room = 27;
vote("A");
toggleBlind();
assert.equal(entry.order.join(""), "BCDA");
assert.equal(roomLevel(), 8);
assert.equal(fields.room.disabled, true);
assert.equal(fields.choice.textContent.includes("已选"), false);
assert.deepEqual(buttons.map(b => String(b.firstChild.textContent)), ["1","2","3","4"]);
assert.ok(buttons.every(b => b.lastChild.textContent === "盲听版"));
select(2);
vote(selected);
assert.equal(fields.choice.textContent, "已选 · 版本 3");
for (const field of ["now","choice","detail","prefer"]) {
  for (const v of song.variants) assert.ok(!fields[field].textContent.includes(v.name));
}
const before = path();
toggleBlind();
assert.equal(path(), before);
assert.equal(roomLevel(), 8);
assert.equal(entry.order.join(""), "ABCD");
assert.equal(fields.choice.textContent, "已选 · 4 · 两项联合（盲听 3）");
assert.deepEqual(buttons.map(b => b.lastChild.textContent), song.variants.map(v => v.name));
select(0);
assert.equal(path(), "A_dry.wav");
toggleBlind();
assert.ok(!fields.now.textContent.includes("盲听 3"));
return;
""".replace("VARIANTS", json.dumps(variants, ensure_ascii=False))
    start = js.index('fetchOK("./manifest.json").then')
    result = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"],
                            input=setup + js[:start] + probe + js[start:], encoding="utf8",
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
