"""Synchronized C / H full mixes and an unshifted original, online and offline."""
import argparse
import base64
import hashlib
from http.server import ThreadingHTTPServer
import json
import math

import soundfile as sf

from training import mix_listen as mix
from training.silk_listen import _adapt


ROOT = mix.ROOT
BASE = ROOT / "训练记录" / "制作02-人声融合"
SITE = BASE / "site"
OUT = ROOT / "输出" / "C与H人声融合等响对照.html"
PORT = 17878
SONGS = range(8)
FILES = ("orig", "C_mix", "H_mix")
LABELS = {
    "C": ("基准混音", "上轮保留的 C 版。先听主唱和乐器的距离，再按 X 对照同一乐句。"),
    "H": ("融合混音", "本轮 H 版。留意人声位置、强弱变化，以及句尾和乐器的衔接。"),
}


def player():
    # Each call has its own handler globals, including the Host check and allowlist.
    app = mix.stage.player()
    app.BASE, app.SITE, app.PORT, app.LABELS, app.FILES = BASE, SITE, PORT, LABELS, FILES
    routes = {
        "/": ("text/html", SITE / "fusion_compare.html"),
        "/fusion_compare.js": ("text/javascript", SITE / "fusion_compare.js"),
        "/manifest.json": ("application/json", SITE / "manifest.json"),
    }
    for style in app.STYLES:
        routes["/" + style] = ("text/css", app.UI / style)
    for i in SONGS:
        for name in FILES:
            ref = f"audio/{i}/{name}.wav"
            routes["/" + ref] = ("audio/wav", SITE / ref)
    app.Player.allowed = routes
    app.routes = routes.copy
    app.song = lambda i: _song(app, i)
    return app


def _song(app, i):
    row = app.read(BASE / "work" / str(i) / "metrics.json")
    info = {k: row[k] for k in ("title", "artist", "start", "pitch", "duration")}
    if (info["duration"] != 16 or not math.isfinite(info["start"]) or info["start"] < 0
            or type(info["pitch"]) not in (float, int) or not float(info["pitch"]).is_integer()):
        raise ValueError("选段时标或移调不符")
    checks = row["checks"]["files"]
    refs, hashes, levels = {}, [], []
    for name in FILES:
        ref = refs[name] = f"audio/{i}/{name}.wav"
        path = app.Player.allowed["/" + ref][1]
        props, check = sf.info(path), checks[name]
        if (props.samplerate != 44100 or props.frames != 16*44100 or props.channels != 2
                or props.subtype != "PCM_24" or app.digest(path) != check["sha256"]):
            raise ValueError(f"试听音轨与记录不一致 {path}")
        if (not math.isfinite(check["lufs"]) or not math.isfinite(check["dbtp"])
                or check["dbtp"] > 0):
            raise ValueError(f"试听电平异常 {path}")
        hashes.append(check["sha256"])
        levels.append(check["lufs"])
    if max(levels)-min(levels) >= .1-1.e-10:
        raise ValueError(f"{info['title']} 的两版混音与原曲参考响度差必须小于 0.1 LU")
    if len(set(hashes)) != len(FILES):
        raise ValueError(f"{info['title']} 的对照音轨出现重复")
    variants = [dict(id=k, name=name, description=detail, mix=refs[k+"_mix"])
                for k, (name, detail) in LABELS.items()]
    points = mix.stage.FOCUS.get(i, ((3., ""), (8., ""), (13., "")))
    review = [dict(at=t, offset_s=round(t-.075, 3), duration_s=.15, focus=focus)
              for t, focus in points]
    token = hashlib.sha256("".join(hashes).encode()).hexdigest()[:24]
    return dict(**info, token=token, original=refs["orig"], variants=variants, review=review)


CSS = """
<style>
.deck .tracks{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.tracks button{padding:8px 4px;margin:0}
.tracks button[aria-pressed=true]{outline:1px solid #8be8d170;outline-offset:-1px}
#versions:not([data-pair=true]){grid-template-columns:1fr 1fr}
#versions button,#versions:not([data-pair=true]) button:nth-child(-n+2){
  grid-column:auto;flex-direction:row;gap:10px;min-height:54px;font-size:15px
}
#versions strong{font-size:21px}
.compare{display:flex;align-items:center;gap:12px;min-height:60px;margin-top:4px}
#detail{flex:1;min-height:0;margin:0;line-height:1.65}
#swap{flex:none;padding:8px 12px;color:#b9f2e5;border-color:#86eed069;background:#86eed00d}
#swap:hover{background:#86eed02b}
#near{color:#ffdc99;border-color:#ffdc9960}
#title{overflow-wrap:anywhere}
.range{flex-wrap:wrap}
@media(max-width:620px){
  #swap{padding:7px 9px;font-size:12px}
  .range{gap:5px}.range button{padding:6px}
  .compare{min-height:66px}
  #now{font-size:11px;text-align:center}
}
</style>
"""


def templates():
    # Keep the tested shared audio clock, two-second fades, deep links and ballot.
    html, js = mix.templates()
    html = mix._section(html, '        <button data-track="band"', '        <button data-track="original"')
    html = _adapt(html, {
        mix.CSS: CSS,
        "伴奏升调与人声混音对照": "人声融合 · 八首等响对照",
        "mix_compare.js": "fusion_compare.js",
        "原流程 A　/　新流程 C": "C 基准混音　/　H 融合混音",
        "按 X 交替试听 A 和 C。B 只换伴奏，方便分别比较两项改动。":
            "同一版小灯、同一份升调伴奏。按 X 原位切换，或开启盲听。",
        "切换 A / C": "切换 C / H",
        "<kbd>1–3</kbd> 按顺序切换": "<kbd>1</kbd> <kbd>2</kbd> 按顺序切换",
        "<kbd>V</kbd> 人声　<kbd>I</kbd> 伴奏　<kbd>G</kbd> 原调伴奏": "<kbd>C</kbd> <kbd>H</kbd> 明听选版",
    })
    js = mix._section(js, "  const tracks =", "  function listenAt(", '''
  const tracks = ["mix"];
  const tips = {
    mix: "先听主唱和乐器的远近，再听强音有没有突然前冲，以及换气和尾音有没有被伴奏盖住。",
    original: "参考原曲中主唱与伴奏的相对位置。按 R 回到刚才的混音。"
  };
  const reference = t => t === "original";
''')
    js = mix._section(js, '    if (track === "band")', "    return variant(selected).description;")
    js = mix._section(js, '    else if (k === "v")', '    else if (k === "arrowleft"')
    js = _adapt(js, {
        "xiaodeng.mix.v1.": "xiaodeng.fusion.v1.",
        "切换 A / C": "切换 C / H",
        '["1", "2", "3"].includes(k)': '["1", "2"].includes(k)',
        "new Set([s.original, s.back,": "new Set([s.original,",
        '$("settings").textContent = manifest.voice + " · " + pitch + " · 分组等响";': "",
        '$("tip").textContent = tips[track];': '''$("tip").textContent = tips[track];
    $("settings").textContent = (ref ? "原曲参考 · 原调" : manifest.voice + " · " + pitch) + " · 等响";''',
        "人声来自小灯阶段版 E。混音、伴奏和独立人声分别等响，跨组比较时请以完整混音为准。":
            "C 和 H 均使用 E 版人声及同一份升调伴奏。原曲参考保持原调，同曲三条音轨已匹配响度。",
    })
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in SONGS]
    manifest = json.dumps(dict(voice="小灯 · E 版", songs=songs),
                          ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html, js = templates()
    SITE.mkdir(parents=True, exist_ok=True)
    for name, content in (("fusion_compare.html", html), ("fusion_compare.js", js),
                          ("manifest.json", manifest)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)
    for name in app.STYLES:
        css = (app.UI / name).read_text("utf8")
        html = _adapt(html, {f'<link rel="stylesheet" href="./{name}">': "<style>" + css + "</style>"})
    html = _adapt(html, {'<script src="./fusion_compare.js" defer></script>': ""})
    first, end = html.split("</body>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        f.write(first)
        f.write('<script type="application/json" id="manifest">' + manifest + "</script>\n")
        for route, (mime, path) in app.Player.allowed.items():
            if mime == "audio/wav":
                f.write(f'<script type="application/octet-stream" id="{route[1:]}">')
                f.write(base64.b64encode(path.read_bytes()).decode("ascii"))
                f.write("</script>\n")
        f.write("<script>" + js + "</script>\n</body>" + end)
    tmp.replace(OUT)
    print(OUT, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="人声融合 · C 与 H 八首等响对照")
    parser.add_argument("--pack", action="store_true", help="核验八首音轨并生成离线试听页")
    parser.add_argument("--serve", action="store_true", help="在本机提供试听")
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
