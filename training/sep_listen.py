"""Package and serve the two local listening comparisons, never the source library."""
import argparse
import base64
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "训练记录" / "分离三方案"
SITE = BASE / "site"
UI = ROOT / "studio"
PORT = 17863
TRACKS = ("vocals", "dry", "mix")
LABELS = {
    "A": ("现有双模型", "BS-RoFormer 317 和 Mel-Band RoFormer 各占一半，全部人声参与变声。"),
    "B": ("完整流程", "Ugamii 七模型 → anvuew 提取主唱 → Sucial V2 去混响。原和声保留在伴奏里。"),
    "C": ("仅七模型", "Ugamii 按频率融合七份人声，直接送入变声，包含和声与原混响。"),
}
STATIC = {
    "/": ("text/html; charset=utf-8", UI / "stem_compare.html"),
    "/stem_compare.css": ("text/css; charset=utf-8", UI / "stem_compare.css"),
    "/stem_compare.js": ("text/javascript; charset=utf-8", UI / "stem_compare.js"),
    "/manifest.json": ("application/json; charset=utf-8", SITE / "manifest.json"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def publish():
    songs, settings = [], None
    for i in range(2):
        work = BASE / "work" / str(i)
        metrics = read(work / "metrics.json")
        cfg = metrics["settings"]
        if settings is not None and cfg != settings:
            raise ValueError("变声参数不一致")
        settings = cfg
        s = {k: metrics["meta"][k] for k in ("title", "artist", "start", "duration")}
        paths = {}
        for name in ["orig", "harmony", "reverb"] + [k+"_"+t for k in LABELS for t in TRACKS]:
            relative = f"audio/{i}/{name}.wav"
            if digest(SITE / relative) != metrics["checks"]["files"][name]["sha256"]:
                raise ValueError(f"试听文件已变更 {relative}")
            paths[name] = relative
        variants = [dict(id=k, name=name, description=desc,
                         **{t: paths[k+"_"+t] for t in TRACKS}) for k, (name,desc) in LABELS.items()]
        changes = metrics["analysis"]["changes"]
        review = changes["C->B"]["review"]
        if s["title"] == "说好的幸福呢":
            # Auditioned examples of doubling and consonants, not energy minima.
            review = [dict(offset_s=t, duration_s=.5) for t in (6., 10.5, 12.)]
            note = "这几处的和声轨也能听到歌词。切换 B 和 C，再听最终混音，判断原声叠唱是否影响小灯的音色。"
        else:
            note = "这段几乎没有分出和声，和声轨很轻。标记处去混响后变轻，留意长音结束到下一次换气之间的声音。"
        songs.append(dict(**s, variants=variants, original=paths["orig"], harmony=paths["harmony"],
                          reverb=paths["reverb"], review=review, reviewNote=note))
    if settings["preset"] != "tuned163" or settings["rate"] != .52 or settings["pitch"] != 5:
        raise ValueError("试听参数不符")
    manifest = dict(voice="小灯 · 同集微调 163 · 检索 52%", pitch=settings["pitch"], songs=songs)
    p = SITE / "manifest.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(p)


def files():
    result = STATIC.copy()
    for i in range(2):
        for name in ["orig", "harmony", "reverb"] + [k+"_"+t for k in LABELS for t in TRACKS]:
            route = f"/audio/{i}/{name}.wav"
            result[route] = ("audio/wav", SITE / route[1:])
    return result


def standalone():
    """One local fallback for when the transient HTTP service stops."""
    out = ROOT / "输出" / "人声分离三方案试听.html"
    tmp = out.with_suffix(".tmp")
    html = STATIC["/"][1].read_text("utf8")
    css = STATIC["/stem_compare.css"][1].read_text("utf8")
    js = STATIC["/stem_compare.js"][1].read_text("utf8")
    html = html.replace('<link rel="stylesheet" href="./stem_compare.css">', '<style>'+css+'</style>')
    html = html.replace('<script src="./stem_compare.js" defer></script>', '')
    body, end = html.split("</body>")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(body)
        data = STATIC["/manifest.json"][1].read_text("utf8").replace("<", r"\u003c")
        f.write('<script type="application/json" id="asset-./manifest.json">'+data+"</script>\n")
        for name,(type_,path) in files().items():
            if type_ == "audio/wav":
                f.write(f'<script type="application/octet-stream" id="asset-{name[1:]}">')
                f.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                f.write("</script>\n")
        f.write("<script>"+js+"</script>\n</body>"+end)
    tmp.replace(out)
    print(out, flush=True)


class Player(BaseHTTPRequestHandler):
    routes = files()

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        item = self.routes.get(urlsplit(self.path).path)
        if not item:
            return self.send_error(404)
        type_, path = item
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", type_)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--serve", action="store_true")
    options = ap.parse_args()
    if options.pack:
        publish()
        standalone()
    if options.serve:
        with ThreadingHTTPServer(("127.0.0.1", PORT), Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()
