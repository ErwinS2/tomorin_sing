"""Local, full-song H/K comparison. No library index or offline WAV copies."""
import argparse
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import urlsplit

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "训练记录" / "制作04-整曲融合"
UI = ROOT / "studio"
PORT = 17880


def player():
    routes = {
        "/": ("text/html; charset=utf-8", UI / "whole_compare.html"),
        "/whole_compare.js": ("text/javascript; charset=utf-8", UI / "whole_compare.js"),
        "/whole_compare.css": ("text/css; charset=utf-8", UI / "whole_compare.css"),
        "/stem_compare.css": ("text/css; charset=utf-8", UI / "stem_compare.css"),
        "/cover.svg": ("image/svg+xml", UI / "cover.svg"),
    }
    frames = None
    revisions = {}
    for version in ("H", "K"):
        path = BASE / "试听" / f"{version}.wav"
        if not path.is_file() or not path.resolve().is_relative_to(BASE.resolve()):
            raise ValueError(f"请先生成试听文件 {path}")
        info = sf.info(path)
        if (info.format not in ("WAV", "WAVEX") or info.subtype != "PCM_24"
                or info.samplerate != 44100 or info.channels != 2 or info.frames < 44100):
            raise ValueError(f"需要 44.1 kHz、24 位立体声 WAV 文件 {path}")
        if frames is not None and frames != info.frames:
            raise ValueError("两版的采样点数量不一致，请先对齐首尾。")
        frames = info.frames
        revisions[path] = path.stat().st_mtime_ns
        routes[f"/{version}.wav"] = ("audio/wav", path)

    class Player(BaseHTTPRequestHandler):
        def do_GET(self):
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            resource = routes.get(urlsplit(self.path).path)
            if resource is None:
                return self.send_error(404)
            mime, path = resource
            if not path.is_file():
                return self.send_error(404)
            stat = path.stat()
            if path in revisions and stat.st_mtime_ns != revisions[path]:
                return self.send_error(409, "Audio changed. Restart the comparison server.")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(stat.st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            if path in revisions:
                self.send_header("X-Audio-Revision", str(revisions[path]))
            self.end_headers()
            if self.command != "HEAD":
                try:
                    with path.open("rb") as source:
                        copyfileobj(source, self.wfile)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        do_HEAD = do_GET

        def log_message(self, *args):
            pass

    return Player


def running():
    """Check this project's existing player before reusing its port."""
    conn = HTTPConnection("127.0.0.1", PORT, timeout=2)
    try:
        conn.request("GET", "/")
        reply = conn.getresponse()
        page = (UI/"whole_compare.html").read_bytes()
        return reply.status == 200 and reply.read(len(page)+1) == page
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="《浪漫血液》人声与伴奏整曲等响对照")
    parser.add_argument("--serve", action="store_true", required=True, help="在本机提供试听")
    parser.add_argument("--open", action="store_true", help="打开或复用本机试听页")
    args = parser.parse_args(argv)
    url = f"http://127.0.0.1:{PORT}/"
    if args.open:
        import webbrowser
        if running():
            webbrowser.open(url)
            return
    try:
        handler = player()
    except (ValueError, sf.LibsndfileError) as error:
        parser.error(str(error))
    with ThreadingHTTPServer(("127.0.0.1", PORT), handler) as server:
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
