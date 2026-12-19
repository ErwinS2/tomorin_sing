import json
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import soundfile as sf

from training import performance_listen as preview, silk_ab_listen


def test_only_preview_files_can_be_served():
    previous = silk_ab_listen.player()
    app = preview.player()
    assert app.PORT == 17873
    assert app.BASE == preview.ROOT / "训练记录" / "架构05-声源与乐句" / "推理预览"
    assert preview.OUT == preview.ROOT / "输出" / "声源与乐句预览.html"
    assert previous.PORT == 17870 and previous.LABELS["A"][0] == "D 原版"
    assert previous.Player.allowed["/"][1].parent == silk_ab_listen.SITE
    routes = app.Player.allowed
    assert routes["/"][1] == preview.SITE / "performance_compare.html"
    assert routes["/performance_compare.js"][1] == preview.SITE / "performance_compare.js"
    for song in range(4):
        for key in app.FILES:
            name = f"audio/{song}/{key}.wav"
            assert routes["/"+name] == ("audio/wav", preview.SITE / name)
    assert len([p for mime, p in routes.values() if mime == "audio/wav"]) == 52
    errors = []
    request = SimpleNamespace(headers={"Host": "127.0.0.1:17870"}, allowed=routes,
                              path="/../work/0/metrics.json", send_error=errors.append)
    app.Player.do_GET(request)
    request.headers["Host"] = "127.0.0.1:17873"
    app.Player.do_GET(request)
    assert errors == [403, 404]


def test_preview_pack_uses_verified_audio_and_public_times(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, "BASE", tmp_path)
    monkeypatch.setattr(preview, "SITE", tmp_path / "site")
    monkeypatch.setattr(preview, "OUT", tmp_path / "out" / "preview.html")
    app = preview.player()
    monkeypatch.setattr(preview, "player", lambda: app)
    monkeypatch.setattr(app, "room_table", lambda paths: {k: [1.]*31 for k in app.LABELS})
    monkeypatch.setattr(sf, "info", lambda path: SimpleNamespace(
        frames=16*44100, samplerate=44100, channels=2, subtype="PCM_24"))
    for i in range(4):
        dest = preview.SITE / "audio" / str(i)
        dest.mkdir(parents=True)
        files = {}
        for key in app.FILES:
            path = dest / (key + ".wav")
            path.write_bytes(f"stub-{i}-{key}".encode())
            files[key] = dict(sha256=app.digest(path), lufs=-20., dbtp=-1.1)
        row = dict(artist="测试", title=f"{i}</script>", start=30., duration=16,
                   checks={"files": files}, review=[dict(offset_s=.2, duration_s=.5, score=99)])
        work = tmp_path / "work" / str(i)
        work.mkdir(parents=True)
        (work / "metrics.json").write_text(json.dumps(row), encoding="utf8")
    preview.main(["--pack"])
    page = preview.OUT.read_text("utf8")
    manifest = app.read(preview.SITE / "manifest.json")
    assert manifest["preview"] and not manifest["retrained"]
    assert json.loads(re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)) == manifest
    assert page.count('id="audio/') == 52
    assert 'src="./' not in page and 'href="./' not in page
    for s in ("冻结的 D 版权重", "尚未重训", "3 号谐波间降噪", "xiaodeng.performance.v1."):
        assert s in page
    assert "毛刺" not in page and "xiaodeng.silk" not in page
    assert len(manifest["songs"]) == 4
    for song in manifest["songs"]:
        assert [v["id"] for v in song["variants"]] == list("ABCD")
        assert [v["name"] for v in song["variants"]] == ["D＋3 基准", "仅新声源", "仅乐句表达", "声源＋乐句"]
        assert song["review"] == [dict(offset_s=.2, duration_s=.5)]
    (dest / "C_dry.wav").write_bytes(b"modified")
    with pytest.raises(ValueError, match="C_dry"):
        preview.pack()
    assert preview.OUT.read_text("utf8") == page


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for UI state test")
def test_blind_round_trip_keeps_selection_and_restores_order():
    _, js = preview.templates()
    variants = [dict(id=k, name=name, description=description, dry=k+"_dry.wav")
                for k, (name, description) in preview.LABELS.items()]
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
selected = entry.order[0];
assert.equal(entry.blind, false);
assert.equal(entry.order.join(""), "ABCD");
assert.equal(path(), "A_dry.wav");
toggleBlind();
assert.equal(entry.order.join(""), "BCDA");
assert.ok(buttons.every(b => b.lastChild.textContent === "盲听版"));
select(1);
vote(selected);
assert.equal(fields.choice.textContent, "已选 · 版本 2");
const active = path();
toggleBlind();
assert.equal(path(), active);
assert.equal(entry.order.join(""), "ABCD");
assert.equal(fields.choice.textContent, "已选 · 3 · 仅乐句表达（盲听 2）");
return;
""".replace("VARIANTS", json.dumps(variants, ensure_ascii=False))
    start = js.index('fetchOK("./manifest.json").then')
    result = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"],
                            input=setup+js[:start]+probe+js[start:], encoding="utf8",
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
