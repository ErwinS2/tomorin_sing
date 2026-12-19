"""Four-way harmonic decoder listening trial, independent of the earlier body trial."""
import argparse
import base64
from http.server import ThreadingHTTPServer
import importlib.util
import json

from training import body_listen


BASE = body_listen.ROOT / "训练记录" / "架构03-多谐波与音区"
SITE = BASE / "site"
OUT = body_listen.ROOT / "输出" / "多谐波架构四版试听.html"
PORT = 17866
LABELS = {
    "A": ("原清浊", "使用原来的连续音高与清浊模型。先听主唱的咬字、气声和长音。"),
    "B": ("上轮组合", "在 A 上加入上一轮的自主力度与周期、噪声控制。对比同一句的轻重变化。"),
    "C": ("自然档", "多谐波声源与音区条件解码器，使用自然档。留意从低音转入高音时的音色。"),
    "D": ("饱满档", "与 C 共用新模型权重，提高控制强度。对比 C，听长音是否更厚，齿音和换气是否自然。"),
}


def player():
    # body_listen binds its folders and HTTP host check at module scope. A private
    # import keeps the two live players isolated, including when tests load both.
    spec = importlib.util.spec_from_file_location("training._harmonic_player", body_listen.__file__)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.BASE, app.SITE, app.LABELS, app.PORT = BASE, SITE, LABELS, PORT
    routes = app.routes()
    routes["/"] = ("text/html", SITE / "harmonic_compare.html")
    routes["/harmonic_compare.js"] = (routes.pop("/body_compare.js")[0], SITE / "harmonic_compare.js")
    app.Player.allowed = routes
    return app


def templates():
    html = (body_listen.UI / "body_compare.html").read_text("utf8")
    js = (body_listen.UI / "body_compare.js").read_text("utf8")
    if ("歌声饱满度对照" not in html or "body_compare.js" not in html
            or "xiaodeng.body.v1." not in js or 'id="room"' not in html):
        raise ValueError("原播放器模板变化，请检查标题、投票与混响控件")
    html = html.replace("歌声饱满度对照", "多谐波架构对照").replace("body_compare.js", "harmonic_compare.js")
    js = js.replace("xiaodeng.body.v1.", "xiaodeng.harmonic.v1.")
    js = js.replace("先听起音和换气，再听长音是否扎实。切换编号时，留意弱字会不会突然发虚，齿音有没有变硬。",
                    "先听低音的厚度，再听高音是否紧绷。切换版本时，留意过渡音有没有发虚、发硬或沙哑。")
    js = js.replace("四版使用同一份主唱，均经 Ugamii 七模型融合、提取主唱、去混响。",
                    "四版共用同一份去混响主唱。多谐波模型的自然档与饱满档共用权重，仅改变控制强度。")
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in range(4)]
    manifest = dict(voice="小灯 · 多谐波与音区", pitch=5, rate=52, room=app.ROOM, songs=songs)
    text = json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2)
    html, js = templates()
    for name, content in (("harmonic_compare.html", html), ("harmonic_compare.js", js),
                          ("manifest.json", text)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)

    # Stream the original PCM WAVs into a standalone page, one file at a time.
    for name in app.STYLES:
        css = (app.UI / name).read_text("utf8")
        html = html.replace(f'<link rel="stylesheet" href="./{name}">', "<style>" + css + "</style>")
    html = html.replace('<script src="./harmonic_compare.js" defer></script>', "")
    first, end = html.split("</body>")
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(first)
        f.write('<script type="application/json" id="manifest">' + text.replace("<", r"\u003c") + "</script>\n")
        for route, (mime, path) in app.Player.allowed.items():
            if mime == "audio/wav":
                f.write(f'<script type="application/octet-stream" id="{route[1:]}">')
                f.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                f.write("</script>\n")
        f.write("<script>" + js + "</script>\n</body>" + end)
    tmp.replace(OUT)
    print(OUT, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多谐波声源与音区条件解码器四版试听")
    parser.add_argument("--pack", action="store_true", help="校验四首歌的试听文件并生成离线页")
    parser.add_argument("--serve", action="store_true", help="仅在本机启动试听页")
    args = parser.parse_args()
    if args.pack:
        pack()
    if args.serve:
        if not (SITE / "manifest.json").is_file():
            parser.error("请先用 --pack 生成试听清单")
        with ThreadingHTTPServer(("127.0.0.1", PORT), player().Player) as server:
            print(f"http://127.0.0.1:{PORT}/", flush=True)
            server.serve_forever()
