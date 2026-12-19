"""Serve only the published listening page and the listed WAVs on loopback."""
import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser

HERE = Path(__file__).resolve().parents[1]/"训练记录"/"架构11"/"字头解耦"/"试听"
PORT = 17916


def catalog(root=HERE):
    record = json.loads((root/"验收.json").read_text("utf8"))
    files = {"/":("index.html", record["html"])}
    for song in record["songs"]:
        for item in song["versions"].values():
            name = item["file"]
            if not re.fullmatch(r"[0-3]/(G|P|N|PN|T)\.wav",name):
                raise ValueError("未知音频")
            files["/"+name] = name,item["sha256"]
    verified = {}
    for route,(name,expected) in files.items():
        path = root/name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("试听目录外的文件")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
                raise ValueError("试听文件发生改变 "+name)
        verified[route] = path,path.stat().st_mtime_ns
    return verified


class Player(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.headers.get("Host")!=self.server.authority or self.headers.get("Sec-Fetch-Site")=="cross-site":
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route=="/index.html":
            route="/"
        if route not in self.server.files:
            return self.send_error(404)
        path,stamp = self.server.files[route]
        if path.stat().st_mtime_ns!=stamp:
            return self.send_error(409)
        size = path.stat().st_size
        lo,hi = 0,size-1
        span = self.headers.get("Range")
        if span:
            match = re.fullmatch(r"bytes=(\d{1,14})-(\d{0,14})",span)
            if not match:
                return self.send_error(416)
            lo,hi = int(match[1]),min(int(match[2] or hi),hi)
            if not lo<=hi:
                return self.send_error(416)
        count = hi-lo+1
        self.send_response(206 if span else 200)
        self.send_header("Content-Type","audio/wav" if route!="/" else "text/html; charset=utf-8")
        self.send_header("Content-Length",str(count))
        self.send_header("Accept-Ranges","bytes")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        if span:
            self.send_header("Content-Range",f"bytes {lo}-{hi}/{size}")
        self.end_headers()
        if self.command=="HEAD":
            return
        try:
            with path.open("rb") as f:
                f.seek(lo)
                while count:
                    chunk = f.read(min(count,262144))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    count -= len(chunk)
        except ConnectionError:
            pass

    do_HEAD = do_GET


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--open",action="store_true")
    args = p.parse_args()
    url = f"http://127.0.0.1:{PORT}/"
    with ThreadingHTTPServer(("127.0.0.1",PORT), Player) as server:
        server.authority = urlsplit(url).netloc
        server.files = catalog()
        print(url,flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()
