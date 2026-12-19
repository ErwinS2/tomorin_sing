"""Package the eight-song backing and vocal mix comparison. No rendering or training."""
import argparse
import base64
import hashlib
from http.server import ThreadingHTTPServer
import json
import math

import soundfile as sf

from training import stage06_listen as stage
from training.silk_listen import _adapt


ROOT = stage.ROOT
BASE = ROOT / "训练记录" / "制作01-伴奏与混音"
SITE = BASE / "site"
OUT = ROOT / "输出" / "伴奏升调与人声混音对照.html"
PORT = 17877
SONGS = range(8)
FILES = ("orig", "back", "A_band", "B_band", "A_mix", "B_mix", "C_mix", "A_vocal", "C_vocal")
GROUPS = {
    "混音": ("orig", "A_mix", "B_mix", "C_mix"),
    "伴奏": ("back", "A_band", "B_band"),
    "人声": ("A_vocal", "C_vocal"),
}
# A and C are the two blind choices. B holds A's vocal processing constant.
LABELS = {
    "A": ("原流程", "旧升调伴奏与原人声混音。切到 B，单独比较伴奏处理。"),
    "C": ("新流程", "新升调伴奏与新人声混音。切到 B，单独比较人声处理。"),
    "B": ("只换伴奏", "使用 C 的新升调伴奏，保留 A 的人声混音。"),
}


def player():
    # The inherited handler runs in its own module with an independent Host check.
    app = stage.player()
    app.BASE, app.SITE, app.PORT, app.LABELS, app.FILES = BASE, SITE, PORT, LABELS, FILES
    routes = {
        "/": ("text/html", SITE / "mix_compare.html"),
        "/mix_compare.js": ("text/javascript", SITE / "mix_compare.js"),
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
    refs, hashes = {}, []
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
    for label, names in GROUPS.items():
        levels = [checks[k]["lufs"] for k in names]
        if max(levels)-min(levels) >= .1-1.e-10:
            raise ValueError(f"{info['title']} 的{label}组响度差必须小于 0.1 LU")
    variants = [
        dict(id=k, name=name, description=detail, mix=refs[k+"_mix"],
             band=refs["A_band" if k == "A" else "B_band"],
             vocal=refs["C_vocal" if k == "C" else "A_vocal"])
        for k, (name, detail) in LABELS.items()
    ]
    points = stage.FOCUS.get(i, ((3., ""), (8., ""), (13., "")))
    review = [dict(at=t, offset_s=round(t-.075, 3), duration_s=.15, focus=focus)
              for t, focus in points]
    token = hashlib.sha256("".join(hashes).encode()).hexdigest()[:24]
    return dict(**info, token=token, original=refs["orig"], back=refs["back"],
                variants=variants, review=review)


CSS = """
<style>
.deck .tracks{display:grid;grid-template-columns:repeat(3,1fr) .2fr repeat(2,1fr);gap:5px}
.tracks button{padding:8px 4px;margin:0;white-space:nowrap}
.tracks [data-track=back]{grid-column:5;border:1px solid #d3e3e93b}
.tracks button[aria-pressed=true]{outline:1px solid #8be8d170;outline-offset:-1px}
#versions:not([data-pair=true]){grid-template-columns:1fr 1fr .96fr}
#versions button,#versions:not([data-pair=true]) button{grid-column:auto;flex-direction:row;gap:10px}
#versions strong{font-size:21px}
.compare{display:flex;align-items:center;gap:12px;min-height:60px;margin-top:4px}
#detail{flex:1;min-height:0;margin:0;line-height:1.65}
#swap{flex:none;padding:8px 12px;color:#b9f2e5;border-color:#86eed069;background:#86eed00d}
#swap:hover{background:#86eed02b}
#near{color:#ffdc99;border-color:#ffdc9960}
#title{overflow-wrap:anywhere}
.range{flex-wrap:wrap}
@media(max-width:620px){
  .deck .tracks{grid-template-columns:repeat(6,1fr)}
  .tracks button{grid-column:span 2}
  .tracks [data-track=back],.tracks [data-track=original]{grid-column:span 3}
  #versions:not([data-pair=true]) button:nth-child(-n+2){grid-column:auto}
  #versions:not([data-pair=true]) button{gap:4px}
  #swap{padding:7px 9px;font-size:12px}
  .range{gap:5px}.range button{padding:6px}
  .compare{min-height:66px}
}
</style>
"""


TRACK_BUTTONS = """      <div class="tracks" role="group" aria-label="选择音轨">
        <button data-track="mix">完整混音</button>
        <button data-track="band">只听伴奏</button>
        <button data-track="vocal">只听人声</button>
        <button data-track="back">原调伴奏</button>
        <button data-track="original">原曲参考</button>
      </div>
      <div id="versions" role="group" aria-label="切换制作方案"></div>
      <div class="compare">
        <p id="detail" aria-live="polite"></p>
        <button id="swap" title="交替试听主对照（X）">切换 A / C</button>
      </div>
"""


TRACK_STATE = """
  const tracks = ["mix", "band", "vocal"];
  const tips = {
    mix: "听主唱和乐器的距离。用 A 与 B 比较伴奏变化，再用 B 与 C 比较人声变化。",
    band: "听鼓点是否利落、低音是否扎实、长音有没有晃动。原调伴奏可用来核对细节。",
    vocal: "留意字头、尾音和混响的衔接，再回到完整混音里听人声的位置。",
    original: "原调原曲与翻唱的时标一致。按 R 回到之前的方案。",
    back: "原调伴奏保留原始音高。按 G 回到之前的方案，听升调后鼓、贝斯和和声的变化。"
  };
  const reference = t => t === "original" || t === "back";
  function listenAt(at) {
    const left = loopStart(song,at);
    move("review",left);
    const url = new URL(location.href);
    if (url.protocol === "file:") return;
    url.searchParams.set("song",song.title);
    url.searchParams.set("at",at.toFixed(2));
    history.replaceState(null,"",url);
  }
  function swap(){
    const index = entry.order.indexOf(selected);
    select(index===0 ? 1 : 0);
  }
  function describe(){
    if (reference(track)) return tips[track];
    if (entry.blind) return "主对照已随机排序。按 1 或 2 切换，切换音轨时保留盲听编号。";
    if (track === "band") return selected === "A" ? "A 使用旧升调伴奏。" : "B 与 C 共用新升调伴奏。";
    if (track === "vocal") return selected === "C" ? "C 使用新人声混音。" : "A 与 B 共用原人声混音。";
    return variant(selected).description;
  }
"""


def _section(text, start, end, replacement=""):
    left = text.index(start)
    right = text.index(end, left + len(start))
    return text[:left] + replacement + text[right:]


def templates():
    # Keep the shared audio clock, short-loop fades, seek, ballot and per-song loading.
    html, js = stage.templates()
    html = _section(html, '      <div class="tracks"', '      <div class="wavebox"', TRACK_BUTTONS)
    html = _section(html, '      <div class="room">', '    </section>')
    html = _adapt(html, {
        "架构 06 · 八首阶段对照": "伴奏升调与人声混音对照",
        "stage06_compare.js": "mix_compare.js",
        "</head>": CSS + "</head>",
        "上轮重训 D　/　阶段版 E": "原流程 A　/　新流程 C",
        "按 D、E 同步切换，或盲听这两版。A、B、C 供回顾。":
            "按 X 交替试听 A 和 C。B 只换伴奏，方便分别比较两项改动。",
        "<span>区间循环</span>": '<span>区间循环</span><button data-audio id="near">附近两秒</button>',
        "金色标记是建议复听的字头。": "金色标记是复听位置。",
        "循环试听字头和相邻元音": "循环试听附近两秒",
        "<kbd>D</kbd> <kbd>E</kbd> 主对照": "<kbd>X</kbd> 交替试听",
        "<kbd>1–5</kbd> 按顺序切换": "<kbd>1–3</kbd> 按顺序切换",
        "<kbd>V</kbd> 切换干声 / 混音": "<kbd>V</kbd> 人声　<kbd>I</kbd> 伴奏　<kbd>G</kbd> 原调伴奏",
    })
    js = _section(js, "  const tracks =", "  const label =", TRACK_STATE)
    js = _section(js, '    $("detail").textContent =', '    $("now").textContent =',
                  '''    $("detail").textContent = describe();
    $("swap").textContent = entry.blind ? "切换 1 / 2" : "切换 A / C";
''')
    js = _section(js, "  function roomLevel()", "  function switchGains()",
                  "  function amplitude(file) { return file === path() ? 1 : 0; }\n")
    js = _section(js, '    $("room").oninput', '    $("blind").onclick', '''    $("swap").onclick = swap;
    $("near").onclick = () => {
      if (!ready) return;
      listenAt(position());
      if (!group) play();
    };
''')
    js = _adapt(js, {
        "xiaodeng.stage06.v1.": "xiaodeng.mix.v1.",
        'let track = "dry", lastTrack = "dry", room = 8;': 'let track = "mix", lastTrack = "mix";',
        'track === "original" ? song[track]': 'reference(track) ? song[track]',
        'const ref = track === "original";': 'const ref = reference(track);',
        'if (t === "original") {': 'if (reference(t)) {',
        'track === "dry" || track === "mix"': '!ref',
        'const original = track === "original";': 'const original = reference(track) ? track : null;',
        'if (original && track !== "original") chooseTrack("original");':
            'if (original && track !== original) chooseTrack(original);',
        "选出你更喜欢的演唱": "选出你更喜欢的制作方案",
        "room = manifest.room;": "",
        "updateRoom();": "switchGains();",
        'manifest.voice + " · " + pitch + " · 检索 " + manifest.rate + "%"':
            'manifest.voice + " · " + pitch + " · 分组等响"',
        '循环试听这个字头附近两秒，数字键切换方案': '循环附近两秒，按 X 切换主对照',
        'move("review", button.loopStart);': 'listenAt(spot.at);',
        'move("review", b.loopStart);': 'listenAt(spot.at);',
        'move("review",loopStart(song,at));': 'listenAt(at);',
        'const files = new Set([s.original,': 'const files = new Set([s.original, s.back,',
        '["1", "2", "3", "4", "5"].includes(k)': '["1", "2", "3"].includes(k)',
        'else if (k === "v") chooseTrack(lastTrack === "mix" ? "dry" : "mix");':
            '''else if (k === "x") { if (!e.repeat) swap(); }
    else if (k === "v") chooseTrack(track === "vocal" ? "mix" : "vocal");
    else if (k === "i") chooseTrack(track === "band" ? "mix" : "band");
    else if (k === "m") chooseTrack("mix");
    else if (k === "g") chooseTrack("back");''',
        '五版共用同一份去混响主唱。切换方案时，播放进度与混响保持一致。混音保留原和声。':
            '人声来自小灯阶段版 E。混音、伴奏和独立人声分别等响，跨组比较时请以完整混音为准。',
        "const initial = manifest.songs.find(s => s.title === title) || manifest.songs[0];":
            "const initial = manifest.songs.find(s => s.title === title) || manifest.songs[Number(title)-1] || manifest.songs[0];",
    })
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in SONGS]
    manifest = json.dumps(dict(voice="小灯 · 阶段版 E", songs=songs),
                          ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html, js = templates()
    SITE.mkdir(parents=True, exist_ok=True)
    for name, content in (("mix_compare.html", html), ("mix_compare.js", js),
                          ("manifest.json", manifest)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)
    for name in app.STYLES:
        css = (app.UI / name).read_text("utf8")
        html = _adapt(html, {f'<link rel="stylesheet" href="./{name}">': "<style>" + css + "</style>"})
    html = _adapt(html, {'<script src="./mix_compare.js" defer></script>': ""})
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
    parser = argparse.ArgumentParser(description="伴奏升调与人声混音对照")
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
