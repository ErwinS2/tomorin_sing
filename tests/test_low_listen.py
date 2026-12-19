import io
import json
import re
import shutil
import subprocess
from urllib.parse import unquote

import numpy as np
import pytest
import soundfile as sf

from training import low_listen as low
from training import vocal_listen


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    home = tmp_path / "训练素材" / "低音寻声"
    home.mkdir(parents=True)
    monkeypatch.setattr(low, "ROOT", tmp_path)
    monkeypatch.setattr(low, "HOME", home)
    rows = [
        dict(id="L001", title="低处延音", group="网上新录音", status="优先复核",
             hz=247.1, duration=3.5, spots=[dict(label="长元音", start=.87, end=2.02)],
             note="</script>试听", listen="训练素材/低音寻声/低音 #1%.wav"),
        dict(id="T039", title="原片", group="原训练集", status="对照",
             listen="训练素材/发声分类/训练片段试听/T039.wav"),
    ]
    for index, row in enumerate(rows):
        path = tmp_path / row["listen"]
        path.parent.mkdir(parents=True, exist_ok=True)
        signal = np.zeros((28000, 2), dtype="float32")
        if index == 0:
            signal[0, 0] = .25
            signal[14000, 1] = -.5
        sf.write(path, signal, 8000)

    def write(data):
        (home / "低音清单.json").write_text(json.dumps(data), encoding="utf-8-sig")
    write(rows)
    return rows, write


def records(html):
    data = re.search(r'<script id="catalog" type="application/json">(.*?)</script>', html, re.S)
    return json.loads(data.group(1))


def test_offline_and_served_catalog_share_annotations(catalog):
    rows, _ = catalog
    page = low.main(["--pack"])
    assert page == low.HOME / "低音复听.html"
    html = page.read_text(encoding="utf8")
    assert "<title>小灯 · 低音长元音复听</title>" in html
    assert "目标低音区间的基频中位数" in html and "</script>试听" not in html
    assert 'params.get("q")' in html and '["status","group"]' in html and "setLoop(s)" in html
    local = records(html)
    assert 'id="waveSeek"' in html and 'id="waveBand"' in html
    assert len(local[0]["peaks"]) == 320
    assert local[0]["peaks"][0] == 15 and local[0]["peaks"][160] == 30
    assert sum(local[0]["peaks"]) == 45
    assert local[1]["duration"] == 3.5 and not any(local[1]["peaks"])
    assert "%23" in local[0]["listen"] and "%25" in local[0]["listen"]
    assert unquote(local[1]["listen"]) == "../发声分类/训练片段试听/T039.wav"
    for key in ("id", "group", "status", "hz", "note", "spots"):
        assert local[0][key] == rows[0][key]
    html, paths = low.bundle()
    remote = records(html.decode("utf8"))
    for a, b, raw in zip(local, remote, rows, strict=True):
        url = f"/audio/{raw['id']}.wav"
        assert b == dict(a, listen=url)
        assert paths[url] == low.ROOT / raw["listen"]


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for waveform control checks")
def test_waveform_seek_loop_and_change(catalog):
    rows = records(low.bundle()[0].decode("utf8"))
    setup = """
const assert = require("node:assert/strict");
const fields = {};
const $ = id => fields[id] ??= {setAttribute(k,v) { this[k] = v; }};
const audio = {currentTime:0, paused:true, addEventListener(k,fn) { this[k] = fn; }};
let pending = null, current = rows[0], spot = current.spots[0];
function play() { audio.paused = false; }
function setLoop() { spot = null; }
function seek(t) { audio.currentTime = t; }
function cancelAnimationFrame() {}
function requestAnimationFrame(fn) { return 1; }
"""
    probe = """
drawWave(current);
assert.ok($("waveLabel").textContent.includes("0.87–2.02 秒 · 持续 1.15 秒"));
assert.ok($("waveLow").d.includes("M160.5 3v60"));
assert.ok($("waveBody").d.includes("M0.5 18v30"));
slider.value = 1.75;
slider.oninput();
assert.ok(spot);
assert.equal($("waveHead").transform, "translate(160 0)");
slider.value = 3;
slider.oninput();
slider.onclick();
assert.equal(spot, null);
assert.equal(audio.currentTime, 3);
assert.ok(!audio.paused);
audio.currentTime = 3.25;
audio.playing();
assert.equal($("waveTime").textContent, "3.25 / 3.50 秒");
current = rows[1];
audio.currentTime = 0;
drawWave(current);
assert.equal($("waveBand").width, 0);
assert.equal($("waveHead").transform, "translate(0 0)");
"""
    result = subprocess.run([shutil.which("node"), "--v8-pool-size=1", "-"],
                            input="const rows = " + json.dumps(rows) + ";\n" + setup + low.WAVE_JS + probe,
                            capture_output=True, encoding="utf8", timeout=10)
    assert result.returncode == 0, result.stderr


def test_invalid_manifest(catalog):
    rows, write = catalog
    (low.ROOT / "外部.wav").write_bytes(b"RIFF")
    for invalid in ({"rows": rows}, [None], rows * 2, [dict(rows[0], id="../L")]):
        write(invalid)
        with pytest.raises(ValueError):
            low.bundle()
    for path in ("外部.wav", "训练素材/../外部.wav", "训练素材/低音寻声/低音清单.json",
                 "https://example.org/audio.wav", str(low.ROOT / rows[0]["listen"])):
        write([dict(rows[0], listen=path)])
        with pytest.raises(ValueError):
            low.pack()
    assert not (low.HOME / "低音复听.html").exists()


def test_dedicated_port_host_range_and_allowlist_without_socket(catalog, monkeypatch):
    class FakeServer:
        def __init__(self, address, handler):
            assert address == ("127.0.0.1", 17872)
            self.handler = handler

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def get(self, route, port=17872):
            request = object.__new__(self.handler)
            request.server, request.command, request.path = self, "GET", route
            request.headers = {"Host": f"127.0.0.1:{port}", "Range": "bytes=0-3"}
            request.wfile = io.BytesIO()
            codes = []
            request.send_error = request.send_response = codes.append
            request.send_header = lambda key, val: None
            request.end_headers = lambda: None
            request.do_GET()
            return codes[0], request.wfile.getvalue()

        def serve_forever(self):
            assert self.get("/audio/L001.wav") == (206, b"RIFF")
            assert self.get("/audio/L001.wav", 17871)[0] == 403
            assert self.get("/audio/W001.wav")[0] == 404
            assert self.get("/?status=优先复核&q=L001") == (206, b"<!do")

    monkeypatch.setattr(low, "ThreadingHTTPServer", FakeServer)
    assert vocal_listen.PORT == 17871
    low.main([])
    assert vocal_listen.PORT == 17871
