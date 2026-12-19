"""Serve the self-contained onset comparison on this machine only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "输出" / "搁浅字头消融.html"
PORT = 17875


class Listener(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        data = PAGE.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    if not PAGE.is_file():
        raise SystemExit("请先运行 training.onset_listen")
    with ThreadingHTTPServer(("127.0.0.1", PORT), Listener) as server:
        server.serve_forever()
