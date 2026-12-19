"""Compare eight matched excerpts across D+3, frozen D and the retrained model."""
import argparse
import base64
from http.server import ThreadingHTTPServer
import json

from training import performance_listen, silk_listen


ROOT = performance_listen.ROOT
BASE = ROOT / "训练记录" / "架构05-声源与乐句" / "八首对照"
SITE = BASE / "site"
OUT = ROOT / "输出" / "八首重训与咬字对照.html"
PORT = 17874
SONGS = range(8)
LABELS = {
    "A": ("D＋3 基准", "原 D 版搭配 3 号谐波间降噪。听一句开头的辅音和元音怎样衔接。"),
    "B": ("声源＋乐句", "冻结原 D 版权重，启用新声源和乐句规划。听轻声转实声时的厚度和收尾。"),
    "C": ("独立重训", "从官方通用底模独立重训，加入字头训练。对比 B，听辅音是否清楚、长音是否饱满。"),
    "D": ("字头保护", "在 C 的基础上开启推理时的字头保护。对比 C，听字头有没有变硬，齿音会不会刺耳。"),
}


def player():
    # Keep the previous four-song trial's port and file allowlist independent.
    app = silk_listen.player()
    app.BASE, app.SITE, app.LABELS, app.PORT = BASE, SITE, LABELS, PORT
    routes = app.routes()
    routes["/"] = ("text/html", SITE / "phase4_compare.html")
    routes.pop("/body_compare.js")
    routes["/phase4_compare.js"] = ("text/javascript", SITE / "phase4_compare.js")
    for i in SONGS:
        for key in app.FILES:
            name = f"audio/{i}/{key}.wav"
            routes["/" + name] = ("audio/wav", SITE / name)
    app.Player.allowed = routes
    app.routes = routes.copy
    return app


def templates():
    html, js = performance_listen.templates()
    html = silk_listen._adapt(html, {
        "声源与乐句预览": "八首重训与咬字对照",
        "performance_compare.js": "phase4_compare.js",
        "<strong>推理预览</strong>　四版均使用冻结的 D 版权重，尚未重训，均保留 3 号谐波间降噪。":
            "<strong>四版等响试听</strong>　按 1–4 从左到右切换版本。点「盲听本曲」可打乱顺序，隐藏版本名称。",
        "黄色标记是建议复听的片段。": "黄色标记是建议复听的字头，时间从选段起点算起。",
        "循环试听乐句片段": "循环试听字头和相邻元音",
        "</head>": """<style>
    #songs button { min-width: 0; padding-block: 5px }
    #songs span { min-width: 0; overflow-wrap: anywhere }
    @media (max-width: 800px) {
      #songs small { display: none }
      #songs button { min-height: 36px }
    }
  </style>
</head>""",
    })
    # Refresh the key on each switch, even when a deep link opens the eighth song.
    settings = '$("settings").textContent = manifest.voice + " · " + pitch + " · 检索 " + manifest.rate + "%";'
    js = silk_listen._adapt(js, {
        "xiaodeng.performance.v1.": "xiaodeng.phase4.v1.",
        "先听低音的厚度，再听带气的轻起怎样转入实声。留意颤音是否顺滑、尾音是否收得自然。":
            "先听字头能不能辨清，再听辅音接入元音时有没有突兀的气声或擦响。也留意长音的厚度。",
        "把同一句放回伴奏，比较重音位置和整句力度。注意轻声会不会被盖住，长音有没有发硬。":
            "把这句放回伴奏里，听轻声的字头有没有被盖住，重音和尾音是否自然。",
        "原曲保留原调。听原唱的轻重变化与收尾，按 R 切回翻唱的同一位置。":
            "原曲保留原调。对照同一处的咬字和换气，按 R 切回翻唱。",
        "翻唱升 5 个半音，检索 52%，混音保留原和声。": "混音保留原和声。",
        "循环试听此处附近两秒，数字键切换方案": "循环试听这个字头附近两秒，数字键切换方案",
        'return number(id) + " · " + variant(id).name': 'return id + " · " + variant(id).name',
        "b.firstChild.textContent = i + 1;": "b.firstChild.textContent = entry.blind ? i + 1 : id;",
        'pitch = manifest.pitch ? (manifest.pitch > 0 ? "+" : "") + manifest.pitch + " 半音" : "原调";': "",
        settings: "",
        "song = s;": '''song = s;
    pitch = s.pitch ? (s.pitch > 0 ? "+" : "") + s.pitch + " 半音" : "原调";
    ''' + settings,
    })
    return html, js


def _song(app, i):
    metrics = app.read(BASE / "work" / str(i) / "metrics.json")
    pitch = metrics.get("pitch", 5)
    if type(pitch) not in (int, float) or not float(pitch).is_integer():
        raise ValueError("移调必须是整数半音")
    song = dict(app.song(i), pitch=int(pitch))
    # Keep the original suggestions and include residual problems as well as improvements.
    report = BASE / "字头复核.json"
    if report.is_file():
        row = app.read(report)["songs"][i]
        if row["title"] != song["title"] or row["review"] != metrics["review"]:
            raise ValueError("复核记录与音轨不一致")
        for t, c, d in zip(row["offsets"], row["results"]["C"]["excess_db"],
                           row["results"]["D"]["excess_db"], strict=True):
            if max(c, d) <= 6 or any(abs(s["offset_s"] + s["duration_s"]/2 - t) < .42
                                     for s in song["review"]):
                continue
            if .1 <= t <= song["duration"] - .1:
                song["review"].append(dict(offset_s=round(t-.075, 3), duration_s=.15))
        song["review"].sort(key=lambda spot: spot["offset_s"])
    return song


def pack():
    app = player()
    songs = [_song(app, i) for i in SONGS]
    manifest = json.dumps(dict(voice="小灯", pitch=songs[0]["pitch"], rate=52, room=app.ROOM, songs=songs),
                          ensure_ascii=False, allow_nan=False, indent=2)
    html, js = templates()
    for name, content in (("phase4_compare.html", html), ("phase4_compare.js", js),
                          ("manifest.json", manifest)):
        dest = SITE / name
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(dest)

    # Embed a track at a time to avoid buffering the whole 104-track page.
    for name in app.STYLES:
        style = (app.UI / name).read_text("utf8")
        html = silk_listen._adapt(html, {f'<link rel="stylesheet" href="./{name}">':
                                         "<style>" + style + "</style>"})
    html = silk_listen._adapt(html, {'<script src="./phase4_compare.js" defer></script>': ""})
    start, end = html.split("</body>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as handle:
        handle.write(start)
        handle.write('<script type="application/json" id="manifest">' +
                     manifest.replace("<", r"\u003c") + "</script>\n")
        for route, (mime, path) in app.Player.allowed.items():
            if mime == "audio/wav":
                handle.write(f'<script type="application/octet-stream" id="{route[1:]}">')
                handle.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                handle.write("</script>\n")
        handle.write("<script>" + js + "</script>\n</body>" + end)
    tmp.replace(OUT)
    print(OUT, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="八首重训与咬字对照")
    parser.add_argument("--pack", action="store_true", help="核验八首试听并生成离线页")
    parser.add_argument("--serve", action="store_true", help="仅在本机提供试听服务")
    args = parser.parse_args(argv)
    if args.pack:
        pack()
    if args.serve:
        if not (SITE / "manifest.json").is_file():
            parser.error("请先用 --pack 生成试听清单")
        with ThreadingHTTPServer(("127.0.0.1", PORT), player().Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
