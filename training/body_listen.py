"""Package the four-way RVC trial and serve only its listening files on loopback."""
import argparse
import base64
import hashlib
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from training.sep_listen import ROOT, UI, digest, read


BASE = ROOT / "训练记录" / "饱满度实验"
SITE = BASE / "site"
OUT = ROOT / "输出" / "歌声饱满度四方案试听.html"
PORT = 17864
ROOM = 8
LABELS = {
    "A": ("原清浊", "保留连续音高与清浊基线，作为其他三版的参照。"),
    "B": ("自主力度", "只加入自主力度。对比 A，听一句中轻声到重音的变化。"),
    "C": ("周期与噪声", "只加入周期与噪声控制。对比 A，听长音的厚度和换气处的质感。"),
    "D": ("两者结合", "同时加入自主力度和周期与噪声控制。听重音是否饱满，轻声是否仍然自然。"),
}
TRACKS = ("dry", "mix", "room")
FILES = ["orig"] + [f"{k}_{t}" for k in LABELS for t in TRACKS]
STYLES = ("stem_compare.css", "body_compare.css")


def routes():
    result = {
        "/": ("text/html", UI / "body_compare.html"),
        "/body_compare.js": ("text/javascript", UI / "body_compare.js"),
        "/manifest.json": ("application/json", SITE / "manifest.json"),
    }
    for name in STYLES:
        result["/" + name] = ("text/css", UI / name)
    for i in range(4):
        for name in FILES:
            route = f"/audio/{i}/{name}.wav"
            result[route] = ("audio/wav", SITE / route[1:])
    return result


def room_table(paths):
    """Preserve static 8% mixes exactly. Match the other positions before switching."""
    import numpy as np
    import soundfile as sf
    from cover import audio

    levels, limits = {}, {}
    steps = range(31)
    for key in LABELS:
        base = sf.read(paths[key + "_mix"], dtype="float32")[0]
        wet = sf.read(paths[key + "_room"], dtype="float32")[0]
        if not np.isfinite(wet).all() or not np.any(wet):
            raise ValueError(f"{key} 湿声音轨异常")
        levels[key] = []
        knots = [0, ROOM, steps[-1]]
        peaks = []
        for percent in steps:
            y = base + wet * (percent / ROOM - 1)
            level = audio.loudness(y)
            if not math.isfinite(level):
                raise ValueError(f"{key} 混音响度异常")
            levels[key].append(level)
            if percent in knots:
                peaks.append(audio.gain(audio.true_peak(y)))
        # The maximum absolute sample after linear oversampling is convex in wet gain.
        # Interpolate linear amplitudes between measured endpoints to bound every step.
        limits[key] = 20 * np.log10(np.interp(steps, knots, peaks))
    target = min(v[ROOM] for v in levels.values())
    gains = [[] for _ in LABELS]
    for p in steps:
        common = min(target, *(levels[k][p] - limits[k][p] - 1.05 for k in LABELS))
        for row, k in zip(gains, LABELS, strict=True):
            row.append(1.0 if p == ROOM else audio.gain(common - levels[k][p]))
    return dict(zip(LABELS, gains, strict=True))


def song(i):
    import soundfile as sf

    row = read(BASE / "work" / str(i) / "metrics.json")
    info = {k: row[k] for k in ("artist", "title", "start", "duration")}
    if info["duration"] != 16:
        raise ValueError("试听长度必须为 16 秒")
    paths, hashes, levels = {}, [], []
    for name in FILES:
        path = paths[name] = SITE / "audio" / str(i) / (name + ".wav")
        check = row["checks"]["files"][name]
        props = sf.info(path)
        if (digest(path) != check["sha256"] or props.frames != info["duration"] * 44100
                or props.samplerate != 44100 or props.channels != 2 or props.subtype != "PCM_24"):
            raise ValueError(f"试听文件与记录不符 {path}")
        hashes.append(check["sha256"])
        if not name.endswith("_room"):
            if not math.isfinite(check["lufs"]) or not check["dbtp"] <= -1:
                raise ValueError(f"试听电平异常 {path}")
            levels.append(check["lufs"])
    if max(levels) - min(levels) > .025:
        raise ValueError(f"{info['title']} 的试听轨响度不一致")
    gains = room_table(paths)
    refs = {k: p.relative_to(SITE).as_posix() for k, p in paths.items()}
    review = []
    for point in row.get("review", []):
        start, length = point["offset_s"], point["duration_s"]
        if not (0 <= start < start + length <= info["duration"] + 1e-6):
            raise ValueError("试听差异标记超出片段")
        review.append(dict(offset_s=start, duration_s=length))
    versions = [dict(id=k, name=name, description=desc, gains=gains[k],
                     **{t: refs[k + "_" + t] for t in TRACKS})
                for k, (name, desc) in LABELS.items()]
    token = hashlib.sha256("".join(hashes).encode()).hexdigest()[:24]
    print(info["title"], "已核验 13 条音轨并计算混响试听增益", flush=True)
    return dict(**info, original=refs["orig"], variants=versions, review=review, token=token)


def pack():
    songs = [song(i) for i in range(4)]
    manifest = dict(voice="小灯 · 连续音高与清浊", pitch=5, rate=52, room=ROOM, songs=songs)
    text = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2)
    tmp = SITE / "manifest.tmp"
    tmp.write_text(text, encoding="utf8")
    tmp.replace(SITE / "manifest.json")

    html = (UI / "body_compare.html").read_text("utf8")
    for name in STYLES:
        css = (UI / name).read_text("utf8")
        html = html.replace(f'<link rel="stylesheet" href="./{name}">', '<style>' + css + '</style>')
    html = html.replace('<script src="./body_compare.js" defer></script>', '')
    first, end = html.split("</body>")
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(first)
        f.write('<script type="application/json" id="manifest">' + text.replace("<", r"\u003c") + "</script>\n")
        for route, (mime, path) in routes().items():
            if mime == "audio/wav":
                f.write(f'<script type="application/octet-stream" id="{route[1:]}">')
                f.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                f.write("</script>\n")
        js = (UI / "body_compare.js").read_text("utf8")
        f.write("<script>" + js + "</script>\n</body>" + end)
    tmp.replace(OUT)
    print(OUT, flush=True)


class Player(BaseHTTPRequestHandler):
    allowed = routes()

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        item = self.allowed.get(urlsplit(self.path).path)
        if not item or not item[1].is_file():
            return self.send_error(404)
        mime, path = item
        self.send_response(200)
        self.send_header("Content-Type", mime if mime == "audio/wav" else mime + "; charset=utf-8")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(path.read_bytes())
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    do_HEAD = do_GET

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="饱满度四方案对照试听")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    if args.pack:
        pack()
    if args.serve:
        if not (SITE / "manifest.json").exists():
            parser.error("请先用 --pack 生成试听清单")
        with ThreadingHTTPServer(("127.0.0.1", PORT), Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()
