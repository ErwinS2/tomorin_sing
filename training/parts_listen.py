"""Eight H/J listening pairs on a shared Web Audio clock, served locally or offline."""
import argparse
import base64
import hashlib
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from training import fusion_listen as fusion, mix_listen as mix
from training.silk_listen import _adapt


ROOT = mix.ROOT
BASE = ROOT / "训练记录" / "制作03-伴奏升调"
SITE = BASE / "site"
OUT = ROOT / "输出" / "H与J伴奏升调等响对照.html"
PORT = 17879
SONGS = range(8)
FILES = ("orig", "back", "H_band", "J_band", "H_mix", "J_mix")
GROUPS = {
    "混音": ("orig", "H_mix", "J_mix"),
    "伴奏": ("back", "H_band", "J_band"),
}
LABELS = {
    "H": ("保留鼓点", "上轮基准。保留鼓点，其余伴奏一起升调。按 X 对照同一拍。"),
    "J": ("分声部升调", "本轮方案。一次分离同时估计多个声部，再分别处理。按 X 对照同一拍。"),
}
# Times are relative to the 16-second excerpt. Named spots also appear as quick links.
POINTS = (
    ((4.73, ""), (7.73, ""), (12.23, "")),
    ((2.90, ""), (8.02, ""), (12.10, "")),
    ((2.86, ""), (5.35, "安静"), (11.19, "")),
    ((4.69, ""), (8.78, ""), (15.11, "搁浅")),
    ((1.76, ""), (4.19, "晴天"), (12.92, "")),
    ((3.37, "十年"), (8.94, ""), (10.88, "")),
    ((2.91, "Carrot Flowers"), (4.34, ""), (12.0, "")),
    ((3.16, ""), (8.28, ""), (13.61, "")),
)


def player():
    # stage.player() creates per-server handler globals, including its Host check.
    app = mix.stage.player()
    app.BASE, app.SITE, app.PORT, app.LABELS, app.FILES = BASE, SITE, PORT, LABELS, FILES
    routes = {
        "/": ("text/html", SITE / "parts_compare.html"),
        "/parts_compare.js": ("text/javascript", SITE / "parts_compare.js"),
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
    refs, hashes = {}, {}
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
        hashes[name] = check["sha256"]
    for group, names in GROUPS.items():
        levels = [checks[k]["lufs"] for k in names]
        if max(levels)-min(levels) >= .1-1.e-10:
            raise ValueError(f"{info['title']} 的{group}组响度差必须小于 0.1 LU")
        if info["pitch"] and hashes[names[0]] in (hashes[names[1]], hashes[names[2]]):
            raise ValueError(f"{info['title']} 的{group}组与原调参考重复")
    same = [part for part in ("mix", "band") if hashes["H_"+part] == hashes["J_"+part]]
    variants = [dict(id=k, name=name, description=detail, mix=refs[k+"_mix"], band=refs[k+"_band"])
                for k, (name, detail) in LABELS.items()]
    review = [dict(at=t, offset_s=round(t-.075, 3), duration_s=.15, focus=focus)
              for t, focus in POINTS[i]]
    token = hashlib.sha256("".join(hashes.values()).encode()).hexdigest()[:24]
    return dict(**info, token=token, original=refs["orig"], back=refs["back"],
                variants=variants, review=review, identical=same)


CSS = _adapt(fusion.CSS, {
    ".deck .tracks{display:grid;grid-template-columns:1fr 1fr;gap:7px}":
        ".deck .tracks{display:grid;grid-template-columns:repeat(4,1fr);gap:7px}",
    "@media(max-width:620px){": """@media(max-width:620px){
  .deck .tracks{grid-template-columns:1fr 1fr}
  #versions:not([data-pair=true]) button:nth-child(-n+2){grid-column:auto}
  #versions:not([data-pair=true]) button{gap:4px}
  #settings{white-space:normal}""",
})


def templates():
    html, js = mix.templates()
    html = _adapt(html, {
        mix.CSS: CSS,
        "伴奏升调与人声混音对照": "伴奏升调 · 八首等响对照",
        "mix_compare.js": "parts_compare.js",
        "原流程 A　/　新流程 C": "H 保留鼓点　/　J 分声部升调",
        "按 X 交替试听 A 和 C。B 只换伴奏，方便分别比较两项改动。":
            "先按 X 原位对照伴奏，再按 M 听完整混音。两版都用 E 版小灯和 H 版混音。",
        "搁浅及英文重点复听": "伴奏重点复听",
        """        <button data-track="mix">完整混音</button>
        <button data-track="band">只听伴奏</button>
        <button data-track="vocal">只听人声</button>""":
            """        <button data-track="band">只听伴奏</button>
        <button data-track="mix">完整混音</button>""",
        "切换 A / C": "切换 H / J",
        "<kbd>1–3</kbd> 按顺序切换": "<kbd>1</kbd> <kbd>2</kbd> 按顺序切换",
        "<kbd>V</kbd> 人声　<kbd>I</kbd> 伴奏　<kbd>G</kbd> 原调伴奏":
            "<kbd>I</kbd> 伴奏　<kbd>M</kbd> 混音　<kbd>G</kbd> 原调伴奏",
        "<kbd>X</kbd> 交替试听": "<kbd>X</kbd> 交替试听</span><span><kbd>H</kbd> <kbd>J</kbd> 明听选版",
    })
    js = mix._section(js, "  const tracks =", "  const reference =", '''
  const tracks = ["band", "mix"];
  const tips = {
    band: "听鼓点和拨弦的起音，再听低音是否扎实、长音有没有晃动。按 G 核对原调伴奏。",
    mix: "听主唱进入后，低音、吉他与背景和声能否保持清晰。按 I 回到伴奏。",
    back: "原调伴奏。按 G 回到刚才的方案。先核对节奏、起音和声场，再比较音色。",
    original: "原曲保留原唱和原调。按 R 回到刚才的方案。"
  };
''')
    js = mix._section(js, '    if (track === "band")', "    return variant(selected).description;")
    js = mix._section(js, '    else if (k === "v")', '    else if (k === "m")',
                      '    else if (k === "i") chooseTrack("band");\n')
    js = _adapt(js, {
        "xiaodeng.mix.v1.": "xiaodeng.parts.v1.",
        "切换 A / C": "切换 H / J",
        'let track = "mix", lastTrack = "mix";': 'let track = "band", lastTrack = "band";',
        '["1", "2", "3"].includes(k)': '["1", "2"].includes(k)',
        '    if (entry.blind) return "主对照已随机排序。':
            '''    if (song.identical.includes(track)) return "这首歌的两版" + (track === "band" ? "伴奏" : "混音") + "完全相同。";
    if (entry.blind) return "主对照已随机排序。''',
        'button.textContent = spot.focus === "开" ? "搁浅 · 开" : spot.focus;':
            'button.textContent = spot.focus;',
        'entry.blind ? song.original : path()':
            'entry.blind && !reference(track) ? (track === "band" ? song.back : song.original) : path()',
        "盲听时统一显示原曲波形。": "盲听时统一显示对应的原调波形。",
        '(!ref ? " · " + pitch : " · 原调")': '(!ref ? " · " + pitch : track === "back" ? "" : " · 原调")',
        '$("settings").textContent = manifest.voice + " · " + pitch + " · 分组等响";': "",
        '$("tip").textContent = tips[track];': '''$("tip").textContent = tips[track];
    const info = track === "back" ? "原调伴奏" : label[track] + " · 原调";
    $("settings").textContent = (ref ? info : manifest.voice + " · " + pitch) + " · 分组等响";''',
        "人声来自小灯阶段版 E。混音、伴奏和独立人声分别等响，跨组比较时请以完整混音为准。":
            "伴奏和完整混音分别与各自的原调参考匹配响度。请在同一组内比较 H 和 J。",
        'const title = params.get("song");': '''const title = params.get("song");
    if (params.get("track") === "mix") lastTrack = "mix";''',
        'url.searchParams.set("at",at.toFixed(2));': '''url.searchParams.set("at",at.toFixed(2));
    if (lastTrack === "mix") url.searchParams.set("track","mix");
    else url.searchParams.delete("track");''',
    })
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in SONGS]
    manifest = json.dumps(dict(voice="小灯 · E 版", songs=songs),
                          ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html, js = templates()
    SITE.mkdir(parents=True, exist_ok=True)
    for name, content in (("parts_compare.html", html), ("parts_compare.js", js),
                          ("manifest.json", manifest)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)
    for name in app.STYLES:
        css = (app.UI / name).read_text("utf8")
        html = _adapt(html, {f'<link rel="stylesheet" href="./{name}">': "<style>" + css + "</style>"})
    html = _adapt(html, {'<script src="./parts_compare.js" defer></script>': ""})
    first, end = html.split("</body>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as staging:
        tmp = Path(staging) / OUT.name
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
    parser = argparse.ArgumentParser(description="H 与 J 伴奏升调八首等响对照")
    parser.add_argument("--pack", action="store_true", help="核验音轨并生成离线试听页")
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
