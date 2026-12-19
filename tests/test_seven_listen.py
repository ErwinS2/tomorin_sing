"""Only temporary stereo tones and an ephemeral loopback port."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
from threading import Thread

import numpy as np
import pytest
import soundfile as sf

from training import seven_listen as seven


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(seven, "BASE", tmp_path)
    folder = tmp_path / "试听"
    folder.mkdir()
    for song in ("0", "1"):
        dest = folder/song
        dest.mkdir()
        t = np.arange(44100 * (16+int(song))) * (2 * np.pi / 44100)
        for version, hz in (("E", 440), ("F", 550)):
            tone = np.sin(t*hz)*.05
            for mode, gain in (("dry", 1.), ("mix", .9)):
                sf.write(dest/f"{version}_{mode}.wav", np.column_stack((tone, tone))*gain, 44100, subtype="PCM_24")
    return folder


@pytest.fixture
def server(pair):
    with ThreadingHTTPServer(("127.0.0.1", 0), seven.player()) as listener:
        thread = Thread(target=listener.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield listener
        finally:
            listener.shutdown()
            thread.join(5)


def test_strict_format_and_alignment(pair):
    assert seven.PORT == 17881
    path = pair / "0" / "F_dry.wav"
    sf.write(path, np.zeros((44100 * 16 - 1, 2)), 44100, subtype="PCM_24")
    with pytest.raises(ValueError, match="采样点"):
        seven.player()
    sf.write(path, np.zeros((44100 * 16, 2)), 44100, subtype="PCM_16")
    with pytest.raises(ValueError, match="立体声"):
        seven.player()
    path.unlink()
    with pytest.raises(ValueError, match="生成"):
        seven.player()


def test_pair_only_and_revision_guard(server, pair):
    def request(path, method="GET", headers=None):
        conn = HTTPConnection(*server.server_address, timeout=5)
        try:
            conn.request(method, path, headers=headers or {})
            reply = conn.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            conn.close()

    assert request("/", headers={"Host": "localhost:17879"})[0] == 403
    for target in ("/audio/0/E.wav", "/../E_mix.wav", "/audio/%2e%2e/F_mix.wav", "/audio/2/E_mix.wav", "/work/metrics.json"):
        assert request(target)[0] == 404
    assert request("/?at=3.1&end=5.1")[2] == (seven.UI / "seven_compare.html").read_bytes()
    for path in pair.glob("*/*.wav"):
        route = "/audio/" + path.relative_to(pair).as_posix()
        status, headers, body = request(route)
        assert status == 200 and body == path.read_bytes()
        assert headers["Content-Type"] == "audio/wav" and headers["X-Audio-Revision"]
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert request(route, "HEAD")[2] == b""
        os.utime(path, (1000000, 1000000))
        assert request(route)[0] == 409


def test_reuse_existing_listener(server, monkeypatch):
    from unittest.mock import Mock
    import webbrowser
    monkeypatch.setattr(seven, "PORT", server.server_port)
    opened = Mock()
    monkeypatch.setattr(webbrowser, "open", opened)
    seven.main(["--serve", "--open"])
    opened.assert_called_once_with(f"http://127.0.0.1:{server.server_port}/")


@pytest.mark.skipif(not os.environ.get("ARCH_BROWSER"), reason="optional headless browser test")
def test_synchronized_switches_and_loop(server):
    script = Path(__file__).with_name("seven_browser.js")
    url = f"http://127.0.0.1:{server.server_port}/"
    subprocess.run(["node", str(script), url], check=True, timeout=120)
