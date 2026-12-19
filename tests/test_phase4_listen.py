import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import soundfile as sf

from training import performance_listen, phase4_listen as trial


def test_eight_songs_use_a_separate_allowlist():
    preview = performance_listen.player()
    app = trial.player()
    assert app.PORT == 17874
    assert app.BASE == trial.ROOT / "训练记录" / "架构05-声源与乐句" / "八首对照"
    assert trial.OUT == trial.ROOT / "输出" / "八首重训与咬字对照.html"
    assert preview.PORT == 17873 and preview.LABELS["C"][0] == "仅乐句表达"
    assert "/audio/7/D_dry.wav" not in preview.Player.allowed
    routes = app.Player.allowed
    assert routes == app.routes()
    assert routes["/"][1] == trial.SITE / "phase4_compare.html"
    assert routes["/phase4_compare.js"][1] == trial.SITE / "phase4_compare.js"
    assert len([p for mime, p in routes.values() if mime == "audio/wav"]) == 104
    for i in range(8):
        for key in app.FILES:
            name = f"audio/{i}/{key}.wav"
            assert routes["/" + name] == ("audio/wav", trial.SITE / name)
    errors = []
    request = SimpleNamespace(headers={"Host": "127.0.0.1:17873"}, allowed=routes,
                              path="/../work/7/metrics.json", send_error=errors.append)
    app.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17874"
    app.Player.do_GET(request)
    request.path = "/audio/8/orig.wav"
    app.Player.do_GET(request)
    assert errors == [403, 404, 404]


def test_pack_verifies_all_tracks_and_exposes_only_public_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "BASE", tmp_path)
    monkeypatch.setattr(trial, "SITE", tmp_path / "site")
    monkeypatch.setattr(trial, "OUT", tmp_path / "out" / "trial.html")
    app = trial.player()
    monkeypatch.setattr(trial, "player", lambda: app)
    monkeypatch.setattr(app, "room_table", lambda paths: {k: [1.]*31 for k in app.LABELS})
    monkeypatch.setattr(sf, "info", lambda path: SimpleNamespace(
        frames=16*44100, samplerate=44100, channels=2, subtype="PCM_24"))
    for i in range(8):
        dest = trial.SITE / "audio" / str(i)
        dest.mkdir(parents=True)
        files = {}
        for key in app.FILES:
            path = dest / (key + ".wav")
            path.write_bytes(f"stub-{i}-{key}".encode())
            files[key] = dict(sha256=app.digest(path), lufs=-20., dbtp=-1.1)
        row = dict(artist="测试", title=f"{i}</script>", start=30.+i, duration=16,
                   checks={"files": files}, review=[dict(offset_s=.2, duration_s=.5, score=99)])
        if i:
            row["pitch"] = i - 4
        work = tmp_path / "work" / str(i)
        work.mkdir(parents=True)
        (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    trial.main(["--pack"])
    page = trial.OUT.read_text("utf8")
    manifest = app.read(trial.SITE / "manifest.json")
    assert json.loads(re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)) == manifest
    assert page.count('id="audio/') == 104
    assert 'src="./' not in page and 'href="./' not in page
    for term in ("字头和相邻元音", "独立重训", "声源＋乐句", "xiaodeng.phase4.v1.", "原曲参考"):
        assert term in page
    for term in ("翻唱升 5", "尚未重训", "推理预览", "xiaodeng.performance.v1."):
        assert term not in page
    assert len(manifest["songs"]) == 8
    for i, song in enumerate(manifest["songs"]):
        assert song["pitch"] == (i - 4 if i else 5)
        assert song["start"] == 30 + i
        assert [v["id"] for v in song["variants"]] == list("ABCD")
        assert [v["name"] for v in song["variants"]] == ["D＋3 基准", "声源＋乐句", "独立重训", "字头保护"]
        assert song["review"] == [dict(offset_s=.2, duration_s=.5)]
    (dest / "D_mix.wav").write_bytes(b"modified")
    with pytest.raises(ValueError, match="D_mix"):
        trial.pack()
    assert trial.OUT.read_text("utf8") == page


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for UI state test")
def test_last_song_updates_pitch_markers_blind_order_and_tracks():
    _, js = trial.templates()
    variants = [dict(id=k, name=name, description=description, dry=k+"_dry.wav", mix=k+"_mix.wav")
                for k, (name, description) in trial.LABELS.items()]
    setup = """
const assert = require("node:assert/strict");
const element = () => ({firstChild:{}, lastChild:{}, dataset:{}, children:[], setAttribute(){},
  querySelector(){return this}, getContext(){return this},
  replaceChildren(){this.children = []}, append(b){this.children.push(b)}});
const fields = {}, buttons = Array.from({length:4}, element);
const document = {getElementById: id => fields[id] ??= element(), createElement: element,
  querySelectorAll: s => s === "#versions button" ? buttons : []};
const localStorage = {getItem(){return null}, setItem(){}};
Math.random = () => 0;
"""
    probe = r"""
manifest = {songs: Array.from({length:8}, (_,i) => ({
  variants: VARIANTS, token: String(i), pitch:i===7 ? -2 : 5, start:30, duration:16,
  original:"orig.wav", review:[{offset_s:.1,duration_s:.2}, {offset_s:15.8,duration_s:.2}]
})), voice:"小灯", rate:52, room:8};
for (const s of manifest.songs) decisions.set(s, historyFor(s));
(async () => {
  await openSong(manifest.songs[0]);
  assert.match(fields.settings.textContent, /\+5 半音/);
  await openSong(manifest.songs[7]);
  render();
  assert.match(fields.settings.textContent, /-2 半音/);
  assert.equal(fields.count.textContent, "已选 0 / 8");
  assert.deepEqual(fields.spots.children.map(b => b.loopStart), [0,14]);
  assert.equal(buttons.map(b=>b.firstChild.textContent).join(""), "ABCD");
  assert.equal(path(), "A_dry.wav");
  chooseTrack("mix");
  room = 17;
  toggleBlind();
  assert.equal(roomLevel(), 8);
  assert.ok(buttons.every(b => b.lastChild.textContent === "盲听版"));
  assert.equal(buttons.map(b=>b.firstChild.textContent).join(""), "1234");
  select(2);
  vote(selected);
  assert.equal(fields.choice.textContent, "已选 · 版本 3");
  assert.equal(path(), "D_mix.wav");
  chooseTrack("original");
  assert.equal(path(), "orig.wav");
  chooseTrack("original");
  toggleBlind();
  assert.equal(path(), "D_mix.wav");
  assert.equal(entry.order.join(""), "ABCD");
  assert.equal(fields.choice.textContent, "已选 · D · 字头保护（盲听 3）");
})().catch(err => {console.error(err); process.exitCode = 1});
return;
""".replace("VARIANTS", json.dumps(variants, ensure_ascii=False))
    # Stop before DOM navigation and audio decoding. No server or model required.
    js = js.replace("const url = new URL(location.href);", "return;")
    start = js.index('fetchOK("./manifest.json").then')
    result = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"],
                            input=setup+js[:start]+probe+js[start:], encoding="utf8",
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
