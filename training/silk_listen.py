"""Independent four-way anti-buzz audition. Keep earlier comparisons untouched."""
import argparse
import base64
from http.server import ThreadingHTTPServer
import json

from training import body_listen, harmonic_listen


ROOT = body_listen.ROOT
BASE = ROOT / "训练记录" / "架构04-去毛刺"
SITE = BASE / "site"
OUT = ROOT / "输出" / "去毛刺四版试听.html"
PORT = 17868
LABELS = {
    "A": ("原自然版", "沿用上一轮 C 的自然档。先听长音、起音和换气，找出听起来发刺的位置。"),
    "B": ("周期与噪声", "只调整周期与噪声控制。对比 A，听长音里的细碎杂声和换气声。"),
    "C": ("谐波与清浊", "只调整谐波平滑与清浊过渡。对比 A，听辅音接元音时是否平顺，字尾是否完整。"),
    "D": ("五项联合", "使用五项改进联合重训的独立模型。对比前三版，听毛刺减少时咬字和气声是否保留。"),
}


def player():
    # The factory returns an isolated copy, including the room-gain table, WAV
    # validators and loopback handler. Refresh its route allowlist for this trial.
    app = harmonic_listen.player()
    app.BASE, app.SITE, app.LABELS, app.PORT = BASE, SITE, LABELS, PORT
    routes = app.routes()
    routes["/"] = ("text/html", SITE / "silk_compare.html")
    routes.pop("/body_compare.js")
    routes["/silk_compare.js"] = ("text/javascript", SITE / "silk_compare.js")
    app.Player.allowed = routes
    return app


def _adapt(text, substitutions):
    for old, new in substitutions.items():
        if old not in text:
            raise ValueError(f"原播放器模板已变化，未找到 {old!r}")
        text = text.replace(old, new)
    return text


def templates():
    html = _adapt((body_listen.UI / "body_compare.html").read_text("utf8"), {
        "歌声饱满度对照": "去毛刺四版试听",
        "body_compare.js": "silk_compare.js",
        "点选差异位置，循环试听附近两秒。时间从选段起点算起。":
            "黄色标记对应原自然版疑似有毛刺的位置。点击时间循环附近两秒，按 1–4 切换版本。",
        "循环试听变化明显的位置": "循环试听毛刺可疑点",
    })
    js = _adapt((body_listen.UI / "body_compare.js").read_text("utf8"), {
        "xiaodeng.body.v1.": "xiaodeng.silk.v1.",
        'let track = "mix", lastTrack = "mix"': 'let track = "dry", lastTrack = "dry"',
        "先听起音和换气，再听长音是否扎实。切换编号时，留意弱字会不会突然发虚，齿音有没有变硬。":
            "先听长音里的细小沙响，再听字头和尾音。留意刺耳感是否减轻，辅音和气声是否也被削弱。",
        "听主唱在伴奏里的位置。重音能否站稳，轻声和尾音是否仍有层次？切换方案时进度与混响保持一致。":
            "把同一处放回伴奏里听。比较高音有没有刺耳的嗡声，再听轻声和咬字是否清楚。",
        "原唱保留原调。听一句的重音、收尾和换气，再按 R 回到翻唱的同一位置。":
            "原曲保留原调。对照同一处的齿音和换气，按 R 切回翻唱，分辨毛刺是否也出现在原录音中。",
        "对照同一句，选出你更喜欢的方案。":
            "在同一句里，选出听起来顺滑、咬字也清楚的一版。",
        'pen.fillStyle = "#fff";': '''for (const spot of song.review || []) {
      const start = spot.offset_s / duration * w;
      const width = Math.max(3, spot.duration_s / duration * w);
      pen.fillStyle = "#ffd38b33";
      pen.fillRect(start, 0, width, h);
      pen.fillStyle = "#ffd38b";
      pen.fillRect(start, 0, width, 4);
    }
    pen.fillStyle = "#fff";''',
    })
    return html, js


def pack():
    app = player()
    # The metrics producer ranks candidate windows from the baseline. Preserve
    # that order, and expose only times, never variant scores, in blind mode.
    songs = [app.song(i) for i in range(4)]
    data = dict(voice="小灯 · 去毛刺", pitch=5, rate=52, room=app.ROOM, songs=songs)
    manifest = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    html, js = templates()
    for name, content in (("silk_compare.html", html), ("silk_compare.js", js),
                          ("manifest.json", manifest)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)
    for name in app.STYLES:
        css = (app.UI / name).read_text("utf8")
        html = _adapt(html, {f'<link rel="stylesheet" href="./{name}">': "<style>" + css + "</style>"})
    html = _adapt(html, {'<script src="./silk_compare.js" defer></script>': ""})
    first, end = html.split("</body>")
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(first)
        f.write('<script type="application/json" id="manifest">' + manifest.replace("<", r"\u003c") + "</script>\n")
        for route, (mime, path) in app.Player.allowed.items():
            if mime == "audio/wav":
                f.write(f'<script type="application/octet-stream" id="{route[1:]}">')
                f.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                f.write("</script>\n")
        f.write("<script>" + js + "</script>\n</body>" + end)
    tmp.replace(OUT)
    print(OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="去毛刺四版试听")
    parser.add_argument("--pack", action="store_true", help="核验四首歌、生成试听清单和离线页")
    parser.add_argument("--serve", action="store_true", help="仅在本机提供试听服务")
    args = parser.parse_args()
    if args.pack:
        pack()
    if args.serve:
        if not (SITE / "manifest.json").is_file():
            parser.error("请先用 --pack 生成试听清单")
        with ThreadingHTTPServer(("127.0.0.1", PORT), player().Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()
