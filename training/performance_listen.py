"""Package and serve the frozen-D source/phrasing preview on loopback."""
import argparse
import base64
from http.server import ThreadingHTTPServer
import json

from training import silk_ab_listen, silk_listen


ROOT = silk_listen.ROOT
BASE = ROOT / "训练记录" / "架构05-声源与乐句" / "推理预览"
SITE = BASE / "site"
OUT = ROOT / "输出" / "声源与乐句预览.html"
PORT = 17873
LABELS = {
    "A": ("D＋3 基准", "使用原 D 版声源和 3 号谐波间降噪。先听低音延长时的厚度、换气与句尾。"),
    "B": ("仅新声源", "加入连续发声状态、独立气声声源和多音域适配。听气声转实声时是否连贯。"),
    "C": ("仅乐句表达", "调整整句力度、颤音与收尾，减少原唱响度对重音的影响。听轻重变化是否自然。"),
    "D": ("声源＋乐句", "同时开启两组改动。听长音能否保持饱满，弱字、换气与尾音是否清楚。"),
}


def player():
    # silk_listen returns a fresh isolated player. Keep prior servers and routes intact.
    app = silk_listen.player()
    app.BASE, app.SITE, app.LABELS, app.PORT = BASE, SITE, LABELS, PORT
    routes = app.routes()
    routes["/"] = ("text/html", SITE / "performance_compare.html")
    routes.pop("/body_compare.js")
    routes["/performance_compare.js"] = ("text/javascript", SITE / "performance_compare.js")
    app.Player.allowed = routes
    return app


def templates():
    # Reuse the fixed order, numbered shortcuts and reversible blind ballot.
    html, js = silk_ab_listen.templates()
    html = silk_listen._adapt(html, {
        "D版毛刺对照": "声源与乐句预览",
        "silk_compare.js": "performance_compare.js",
        '<main class="wrap">': '''<main class="wrap">
  <p style="margin:0 0 16px;color:var(--teal);font-size:14px;line-height:1.6">
    <strong>推理预览</strong>　四版均使用冻结的 D 版权重，尚未重训，均保留 3 号谐波间降噪。
  </p>''',
        "黄色标记对应D 原版疑似有毛刺的位置。": "黄色标记是建议复听的片段。",
        "循环试听毛刺可疑点": "循环试听乐句片段",
    })
    js = silk_listen._adapt(js, {
        "xiaodeng.silk-ab.v1.": "xiaodeng.performance.v1.",
        "先听长音里的细小沙响，再听字头和尾音。留意刺耳感是否减轻，辅音和气声是否也被削弱。":
            "先听低音的厚度，再听带气的轻起怎样转入实声。留意颤音是否顺滑、尾音是否收得自然。",
        "把同一处放回伴奏里听。比较高音有没有刺耳的嗡声，再听轻声和咬字是否清楚。":
            "把同一句放回伴奏，比较重音位置和整句力度。注意轻声会不会被盖住，长音有没有发硬。",
        "原曲保留原调。对照同一处的齿音和换气，按 R 切回翻唱，分辨毛刺是否也出现在原录音中。":
            "原曲保留原调。听原唱的轻重变化与收尾，按 R 切回翻唱的同一位置。",
        "在同一句里，选出听起来顺滑、咬字也清楚的一版。": "选出你更喜欢的演唱，也可以选择听不出差别。",
        "四版共用上轮 D 版模型和同一份去混响主唱，只改变推理时的降噪设置。":
            "四版共用同一份去混响主唱。切换方案时，播放进度与混响保持一致。",
    })
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in range(4)]
    manifest = json.dumps(dict(voice="小灯 · 推理预览", pitch=5, rate=52, room=app.ROOM,
                               preview=True, retrained=False, songs=songs),
                          ensure_ascii=False, allow_nan=False, indent=2)
    html, js = templates()
    for name, content in (("performance_compare.html", html), ("performance_compare.js", js),
                          ("manifest.json", manifest)):
        dest = SITE / name
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(dest)

    for name in app.STYLES:
        style = (app.UI / name).read_text("utf8")
        html = silk_listen._adapt(html, {f'<link rel="stylesheet" href="./{name}">':
                                         "<style>" + style + "</style>"})
    html = silk_listen._adapt(html, {'<script src="./performance_compare.js" defer></script>': ""})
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
    parser = argparse.ArgumentParser(description="声源与乐句预览")
    parser.add_argument("--pack", action="store_true", help="核验四首试听并生成离线页")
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
