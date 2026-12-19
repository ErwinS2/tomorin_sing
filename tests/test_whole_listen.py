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

from training import whole_listen as whole


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(whole, "BASE", tmp_path)
    folder = tmp_path / "试听"
    folder.mkdir()
    for version, hz in (("H", 440), ("K", 550)):
        tone = np.sin(np.arange(44100 * 16) * (2 * np.pi * hz / 44100)) * .05
        sf.write(folder / f"{version}.wav", np.column_stack((tone, tone)), 44100, subtype="PCM_24")
    return folder


@pytest.fixture
def server(pair):
    with ThreadingHTTPServer(("127.0.0.1", 0), whole.player()) as listener:
        thread = Thread(target=listener.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield listener
        finally:
            listener.shutdown()
            thread.join(5)


def test_strict_format_and_alignment(pair):
    assert whole.PORT == 17880
    path = pair / "K.wav"
    sf.write(path, np.zeros((44100 * 16 - 1, 2)), 44100, subtype="PCM_24")
    with pytest.raises(ValueError, match="采样点"):
        whole.player()
    sf.write(path, np.zeros((44100 * 16, 2)), 44100, subtype="PCM_16")
    with pytest.raises(ValueError, match="立体声"):
        whole.player()
    path.unlink()
    with pytest.raises(ValueError, match="生成"):
        whole.player()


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
    for target in ("/J.wav", "/../H.wav", "/%2e%2e/K.wav", "/work/metrics.json"):
        assert request(target)[0] == 404
    assert request("/?at=3.1&end=5.1")[2] == (whole.UI / "whole_compare.html").read_bytes()
    for name in ("H.wav", "K.wav"):
        path = pair / name
        status, headers, body = request("/" + name)
        assert status == 200 and body == path.read_bytes()
        assert headers["Content-Type"] == "audio/wav" and headers["X-Audio-Revision"]
        assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert request("/" + name, "HEAD")[2] == b""
        os.utime(path, (1000000, 1000000))
        assert request("/" + name)[0] == 409


@pytest.mark.skipif(not os.environ.get("ARCH_BROWSER"), reason="optional headless browser test")
def test_synchronized_switches_and_loop(server):
    script = Path(__file__).with_name("whole_browser.js")
    url = f"http://127.0.0.1:{server.server_port}/"
    subprocess.run(["node", str(script), url], check=True, timeout=80)
