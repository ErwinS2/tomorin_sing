"""Validated full-song pairs. Standalone E/F, with E/Classic also available in Studio."""
import argparse
import hashlib
import json
import math
import re
import secrets
from collections import OrderedDict
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from threading import Lock
from urllib.parse import urlsplit

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "训练记录" / "架构07"
UI = ROOT / "studio"
PORT = 17881
PAGES = {"/": "seven_compare.html", **{"/"+item: item for item in (
    "seven_compare.js", "seven_compare.css", "whole_compare.css", "stem_compare.css",
    "cover.svg", "sunset.svg", "romance.svg", "nocturne.svg")}}
MIME = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml"}


def _regular(path, root):
    # All components must resolve to exactly the intended file, including
    # parent folders on Windows where directory junctions are common.
    return (not root.is_symlink() and not root.is_junction() and path.is_file()
            and not path.is_symlink() and path.resolve()==root.resolve()/path.relative_to(root))


def _revision(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def tracks(base, manifest=None, versions="EF"):
    """Freeze the exact eight WAV names and timelines. Check delivery hashes in Studio."""
    if versions not in ("EF", "EC"):
        raise ValueError("未知试听组")
    routes = {}
    revisions = {}
    for song in ("0", "1"):
        frames = None
        for mode in ("mix", "dry"):
            levels = []
            for version in versions:
                key = f"{song}/{version}_{mode}.wav"
                path = base/"试听"/key
                if not _regular(path, base):
                    raise ValueError(f"请先生成试听文件 {path}")
                revisions[path] = _revision(path)
                info = sf.info(path)
                if (info.format not in ("WAV", "WAVEX") or info.subtype != "PCM_24"
                        or info.samplerate != 44100 or info.channels != 2 or info.frames < 44100):
                    raise ValueError(f"需要 44.1 kHz、24 位立体声 WAV 文件 {path}")
                if frames is not None and frames != info.frames:
                    raise ValueError(f"同曲的两版干声与混音采样点数量不一致，请对齐首尾 {path}")
                frames = info.frames
                if manifest is not None:
                    record = manifest[song+"/"+mode]["versions"][version]
                    with path.open("rb") as handle:
                        digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    if (record["frames"] != frames or record["sha256"] != digest
                            or _revision(path) != revisions[path] or
                            not math.isfinite(record["output_peak"]) or record["output_peak"] > -1.1):
                        raise ValueError("试听文件与整曲验收记录不一致")
                    levels.append(record["output_lufs"])
                routes["/audio/"+key] = path
            if levels and (not all(map(math.isfinite,levels)) or abs(levels[0]-levels[1])>.01):
                raise ValueError("两版响度不匹配")
    return routes, revisions


class StudioPairs:
    """Mounted at /listen/. Numbered trials never send the version key before reveal."""
    def __init__(self, base, versions="EF"):
        if versions not in ("EF", "EC"):
            raise ValueError("未知试听组")
        self.versions = versions
        self.base = base
        self.lock = Lock()
        self.rounds = OrderedDict()
        self.routes = None

    def _prepare(self):
        if self.routes is not None:
            return
        audit = self.base/"试听"/"验收.json"
        if not _regular(audit, self.base):
            raise ValueError("找不到整曲验收记录")
        revision = _revision(audit)
        data = audit.read_bytes()
        routes, revisions = tracks(self.base, json.loads(data), self.versions)
        # All users get the same opaque collection revision for both choices.
        self.revision = hashlib.sha256(data).hexdigest()
        revisions[audit] = revision
        self.revisions = revisions
        self.routes = routes

    def start(self, song):
        if type(song) is not int or song not in (0, 1):
            raise ValueError("曲目无效")
        with self.lock:
            self._prepare()
            token = secrets.token_hex(16)
            self.rounds[token] = (song, self.versions[::-1] if secrets.randbits(1) else self.versions)
            if len(self.rounds)>128:
                self.rounds.popitem(last=False)
        return dict(token=token)

    def reveal(self, token):
        with self.lock:
            if not isinstance(token, str) or token not in self.rounds:
                raise ValueError("本轮盲听已过期，请刷新页面")
            return dict(order=list(self.rounds[token][1]))

    def audio(self, route):
        match = re.fullmatch(r"/trial/([a-f0-9]{32})/([12])_(mix|dry)\.wav", route)
        if not match and not re.fullmatch(r"/audio/[01]/["+self.versions+r"]_(mix|dry)\.wav",route):
            return None
        with self.lock:
            if match:
                token, slot, mode = match.groups()
                if token not in self.rounds:
                    return None
                song, order = self.rounds[token]
                route = f"/audio/{song}/{order[int(slot)-1]}_{mode}.wav"
            self._prepare()
            path = self.routes[route]
            for source in (path, self.base/"试听"/"验收.json"):
                if not _regular(source,self.base) or _revision(source) != self.revisions[source]:
                    raise ValueError("音轨已更新，请重启工作室")
            return path, self.revision


def player():
    routes = {name: (MIME[Path(item).suffix], UI/item) for name,item in PAGES.items()}
    files, revisions = tracks(BASE)
    routes.update({name: ("audio/wav", path) for name,path in files.items()})

    class Player(BaseHTTPRequestHandler):
        def do_GET(self):
            port = self.server.server_port
            if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self.send_error(403)
            resource = routes.get(urlsplit(self.path).path)
            if resource is None:
                return self.send_error(404)
            mime, path = resource
            if not _regular(path, BASE if path in revisions else UI):
                return self.send_error(404)
            if path in revisions and _revision(path) != revisions[path]:
                return self.send_error(409, "Audio changed. Restart the comparison server.")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            if path in revisions:
                self.send_header("X-Audio-Revision", str(revisions[path][0]))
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
        page = (UI/"seven_compare.html").read_bytes()
        return reply.status == 200 and reply.read(len(page)+1) == page
    except (OSError, HTTPException):
        return False
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="架构 07 · 两首升 7 半音的干声与混音等响对照")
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
