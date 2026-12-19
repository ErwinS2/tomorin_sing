"""Eight synchronized songs, with phase 4 assets mounted read-only alongside E."""
import argparse
import base64
import hashlib
from http.server import ThreadingHTTPServer
import json
import math

import soundfile as sf

from training import phase4_listen as previous
from training.silk_listen import _adapt


ROOT = previous.ROOT
BASE = ROOT / "训练记录" / "架构06-咬字与声源" / "八首对照"
SITE = BASE / "site"
OUT = ROOT / "输出" / "架构06八首阶段对照.html"
PORT = 17876
SONGS = range(8)
LABELS = {
    "D": ("上轮重训", "上轮独立重训，开启字头保护。听清辅音的长短，再切到 E 比较。"),
    "E": ("阶段版", "架构 06 独立重训的阶段版。听字头接入元音是否自然，再听高音与长音的厚度。"),
    "A": previous.LABELS["A"],
    "B": previous.LABELS["B"],
    "C": ("重训原版", "与 D 使用相同的上轮重训权重，未启用推理时的字头保护。"),
}
TRACKS = ("dry", "mix", "room")
FILES = ["orig"] + [k + "_" + part for k in LABELS for part in TRACKS]
# These are observed D peaks in the 16 s excerpt, not the later vowel anchors.
FOCUS = {
    3: ((4.69, "开"), (8.78, "记"), (15.11, "很")),
    7: ((3.16, "英文起音"), (13.61, "英文转音")),
}


def player():
    # Each previous.player() owns its module globals, including the port and room table.
    app = previous.player()
    app.BASE, app.SITE, app.PORT, app.LABELS, app.FILES = BASE, SITE, PORT, LABELS, FILES
    routes = {
        "/": ("text/html", SITE / "stage06_compare.html"),
        "/stage06_compare.js": ("text/javascript", SITE / "stage06_compare.js"),
        "/manifest.json": ("application/json", SITE / "manifest.json"),
    }
    for style in app.STYLES:
        routes["/" + style] = ("text/css", app.UI / style)
    for i in SONGS:
        for name in FILES:
            ref = f"audio/{i}/{name}.wav"
            folder = SITE if name.startswith("E_") else previous.SITE
            routes["/" + ref] = ("audio/wav", folder / ref)
    app.Player.allowed = routes
    app.routes = routes.copy
    app.song = lambda i: _song(app, i)
    return app


def _review(app, i, old, new):
    marks = []

    def add(start, width, focus=""):
        if not (0 <= start < start + width <= 16.000001):
            raise ValueError("复听标记超出选段")
        t = round(start + width / 2, 4)
        if not any(abs(t - v["at"]) < .32 for v in marks):
            marks.append(dict(offset_s=round(start, 5), duration_s=width, at=t, focus=focus))

    for t, label in FOCUS.get(i, ()):
        add(t-.075, .15, label)
    for row in (old, new):
        for spot in row.get("review", []):
            add(spot["offset_s"], spot["duration_s"])
    report = previous.BASE / "字头复核.json"
    if report.is_file():
        row = app.read(report)["songs"][i]
        if row["title"] != old["title"] or row["review"] != old["review"]:
            raise ValueError("旧复核报告与选段不匹配")
        for t, c, d in zip(row["offsets"], row["results"]["C"]["excess_db"],
                           row["results"]["D"]["excess_db"], strict=True):
            if max(c, d) > 6 and .1 <= t <= 15.9:
                add(t-.075, .15)
    return sorted(marks, key=lambda v: v["at"])


def _song(app, i):
    old = app.read(previous.BASE / "work" / str(i) / "metrics.json")
    new = app.read(BASE / "work" / str(i) / "metrics.json")
    info = {key: old[key] for key in ("title", "artist", "duration", "start", "pitch")}
    if info["duration"] != 16 or type(info["pitch"]) is not int:
        raise ValueError("选段时长或移调设置异常")
    for key in ("title", "duration", "start", "pitch", "source", "stems"):
        if key not in new or old.get(key) != new[key]:
            raise ValueError(f"新旧选段不一致 {key}")
    paths, refs, hashes, levels = {}, {}, [], []
    for name in FILES:
        row = new if name.startswith("E_") else old
        check = row["checks"]["files"][name]
        ref = refs[name] = f"audio/{i}/{name}.wav"
        path = paths[name] = app.Player.allowed["/" + ref][1]
        props = sf.info(path)
        if (props.frames != 16 * 44100 or props.samplerate != 44100 or props.channels != 2
                or props.subtype != "PCM_24" or app.digest(path) != check["sha256"]):
            raise ValueError(f"音轨与记录不一致 {path}")
        hashes.append(check["sha256"])
        if not name.endswith("_room"):
            if not all(math.isfinite(check[k]) for k in ("lufs", "dbtp")) or check["dbtp"] > -1:
                raise ValueError(f"音轨电平异常 {path}")
            levels.append(check["lufs"])
    if max(levels) - min(levels) > .025:
        raise ValueError(f"{info['title']} 新旧音轨未等响")
    marks = _review(app, i, old, new)
    gains = app.room_table(paths)
    versions = [dict(id=k, name=name, description=detail, gains=gains[k],
                     **{t: refs[k + "_" + t] for t in TRACKS})
                for k, (name, detail) in LABELS.items()]
    token = hashlib.sha256("".join(hashes).encode()).hexdigest()[:24]
    print(info["title"], "已核验 16 条音轨并计算五版混响增益", flush=True)
    return dict(**info, original=refs["orig"], variants=versions, review=marks, token=token)


CSS = """
<style>
.trial{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:15px}
.trial p{font-size:13px;color:var(--sub)}
.trial strong{display:block;font-size:16px;color:var(--ink);margin-bottom:3px}
#quick{display:flex;gap:6px;flex-wrap:wrap}
#quick button{background:white;border-color:#d1dfde;color:#10655e;font-size:13px;padding:7px 10px;gap:7px}
#quick button:hover,#quick button[aria-pressed=true]{color:white;background:var(--teal)}
#quick small{font-size:12px;opacity:.86}
#versions{grid-template-columns:1.3fr 1.3fr repeat(3,1fr);gap:7px}
#versions button{flex-direction:column;font-size:13px;line-height:1.25;padding:10px 3px;gap:6px}
#versions button:nth-child(-n+2){border-color:#86eed08a}
#versions button:not([aria-pressed=true]):nth-child(-n+2){background:#86eed014;color:#b6f4e6}
#versions[data-pair=true]{grid-template-columns:1fr 1fr}
#versions[data-pair=true] button{flex-direction:row}
#detail{min-height:3em}
#spots button[data-focus=true]{box-shadow:inset 0 0 0 1px #3a9b94}
#settings{white-space:nowrap}
#songs button span,.title{overflow-wrap:anywhere}
@media(max-width:620px){
  .trial{gap:8px;margin-bottom:10px}
  #quick{gap:4px}
  #quick button{padding:5px 7px;gap:4px;font-size:12px}
  #versions:not([data-pair=true]){grid-template-columns:repeat(6,1fr)}
  #versions:not([data-pair=true]) button{grid-column:span 2;min-height:40px;flex-direction:row;font-size:12px}
  #versions:not([data-pair=true]) button:nth-child(-n+2){grid-column:span 3;min-height:50px}
  .heading{flex-wrap:wrap}
  .title{flex:1 1 150px}
  #detail{margin-top:8px}
}
</style>"""


QUICK = """
  function addQuickLinks() {
    for (const s of manifest.songs) {
      for (const spot of s.review.filter(p => p.focus)) {
        const button = document.createElement("button");
        button.textContent = spot.focus === "开" ? "搁浅 · 开" : spot.focus;
        const stamp = document.createElement("small");
        stamp.textContent = spot.at.toFixed(2) + " s";
        button.append(stamp);
        button.title = s.title + " · 循环附近两秒";
        button.song = s;
        button.loopStart = loopStart(s,spot.at);
        button.onclick = async () => {
          // Unlock Web Audio in the click gesture, before loading another song.
          unlock().catch(() => {});
          const keep = !entry?.blind && selected;
          const original = track === "original";
          if (song !== s || !ready) await openSong(s);
          if (!ready || song !== s) return;
          if (keep && !entry.blind) select(entry.order.indexOf(keep));
          if (original && track !== "original") chooseTrack("original");
          move("review", button.loopStart);
          if (!group) play();
        };
        $("quick").append(button);
      }
    }
  }
  function loopStart(s,t) {
    return Math.max(0, Math.min(s.duration-2, t-1));
  }
  function unlock() {
    if (!ctx) {
      ctx = new AudioContext();
      master = ctx.createGain();
      master.gain.value = volume;
      master.connect(ctx.destination);
    }
    return ctx.resume();
  }
  // Taper only the edges of the two-second playback copy. A hard wrap
  // can introduce a click that sounds like another consonant.
  function excerpt(buffer) {
    const rate = buffer.sampleRate, n = 2*rate;
    const begin = Math.round(lo*rate);
    const out = ctx.createBuffer(buffer.numberOfChannels, n, rate);
    const edge = Math.round(.008*rate);
    for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
      const y = out.getChannelData(ch);
      y.set(buffer.getChannelData(ch).subarray(begin,begin+n));
      for (let i = 0; i < edge; i++) {
        const gain = .5-.5*Math.cos(Math.PI*i/edge);
        y[i] *= gain;
        y[n-i-1] *= gain;
      }
    }
    return out;
  }
"""


def templates():
    html, js = previous.templates()
    html = _adapt(html, {
        "八首重训与咬字对照": "架构 06 · 八首阶段对照",
        "phase4_compare.js": "stage06_compare.js",
        "</head>": CSS + "</head>",
        """  <p style="margin:0 0 16px;color:var(--teal);font-size:14px;line-height:1.6">
    <strong>四版等响试听</strong>　按 1–4 从左到右切换版本。点「盲听本曲」可打乱顺序，隐藏版本名称。
  </p>""": """  <div class="trial">
    <p><strong>上轮重训 D　/　阶段版 E</strong>按 D、E 同步切换，或盲听这两版。A、B、C 供回顾。</p>
    <nav id="quick" aria-label="搁浅及英文重点复听"></nav>
  </div>""",
        "黄色标记是建议复听的字头，时间从选段起点算起。点击时间循环附近两秒，按 1–4 切换版本。":
            "金色标记是建议复听的字头。点击时间循环附近两秒，时间从选段开头算起。",
        "<kbd>1–4</kbd> 切换方案": "<kbd>D</kbd> <kbd>E</kbd> 主对照</span><span><kbd>1–5</kbd> 按顺序切换",
    })
    js = _adapt(js, {
        "xiaodeng.phase4.v1.": "xiaodeng.stage06.v1.",
        "四版": "五版",
        """const tenth = Math.floor(seconds * 10 + .00001);
    return pad(Math.floor(tenth / 600)) + ":" + pad(Math.floor(tenth / 10) % 60)
      + (precise ? "." + tenth % 10 : "");""":
            """const ticks = Math.round(seconds * 100);
    return pad(Math.floor(ticks / 6000)) + ":" + pad(Math.floor(ticks / 100) % 60)
      + (precise || ticks % 100 ? "." + pad(ticks % 100) : "");""",
        "entry.blindOrder = entry.order;": "entry.blindOrder = entry.order.slice(0,2);",
        "let i = entry.order.length - 1; i > 0; --i": "let i = 1; i > 0; --i",
        "本曲已随机排序，切换音轨时保持版本编号。": "两版已随机排序，按 1 或 2 切换，揭晓时保持当前声音。",
        'all("#versions button").forEach((b, i) => {': '''$("versions").dataset.pair = String(entry.blind);
    all("#versions button").forEach((b, i) => {
      b.hidden = entry.blind && i >= 2;''',
        "function select(i) {": """function select(i) {
    if (i < 0 || i >= entry.order.length || (entry.blind && i >= 2)) return;""",
        'else if (["1", "2", "3", "4"].includes(k)) select(Number(k) - 1);':
            '''else if (["1", "2", "3", "4", "5"].includes(k)) select(Number(k) - 1);
    else if (!entry.blind && ids().includes(k.toUpperCase())) select(entry.order.indexOf(k.toUpperCase()));''',
        "for (let i = 0; i < 4; i++) {": "for (let i = 0; i < manifest.songs[0].variants.length; i++) {",
        "async function play() {": QUICK + "\n  async function play() {",
        "const nodes = new Map();": """const nodes = new Map();
    const short = loop && Math.abs(hi-lo-2) < .00001;""",
        "source.buffer = buffer;": "source.buffer = short ? excerpt(buffer) : buffer;",
        "source.loopStart = lo;": "source.loopStart = short ? 0 : lo;",
        "source.loopEnd = hi;": "source.loopEnd = short ? 2 : hi;",
        "if (loop) source.start(startTime, offset);":
            "if (loop) source.start(startTime, short ? offset-lo : offset);",
        """      if (!ctx) {
        ctx = new AudioContext();
        master = ctx.createGain();
        master.gain.value = volume;
        master.connect(ctx.destination);
      }
      await ctx.resume();""": "      await unlock();",
        'for (const b of all("#spots button")) {': '''for (const b of all("#quick button")) {
      b.setAttribute("aria-pressed", b.song === song && loop && lo === b.loopStart && hi === lo + 2);
    }
    for (const b of all("#spots button")) {''',
        'b.textContent = spot.offset_s.toFixed(2) + " 秒";': '''b.dataset.focus = String(!!spot.focus);
      b.textContent = (spot.focus ? spot.focus + " · " : "") + spot.at.toFixed(2) + " 秒";''',
        "b.loopStart = Math.min(duration - 2, Math.max(0, spot.offset_s + spot.duration_s / 2 - 1));":
            "b.loopStart = loopStart(s,spot.at);",
        'if (track === "original") chooseTrack(lastTrack);': "",
        'url.searchParams.set("song", s.title);': '''url.searchParams.set("song", s.title);
    url.searchParams.delete("at");''',
        'const title = new URL(location.href).searchParams.get("song");': '''addQuickLinks();
    const params = new URL(location.href).searchParams;
    const title = params.get("song");''',
        'return openSong(manifest.songs.find(s => s.title === title) || manifest.songs[0]);':
            '''const initial = manifest.songs.find(s => s.title === title) || manifest.songs[0];
    return openSong(initial).then(() => {
      const at = Number(params.get("at"));
      if (ready && song === initial && params.has("at") && at >= 0 && at <= duration)
        move("review",loopStart(song,at));
    });''',
    })
    return html, js


def pack():
    app = player()
    songs = [app.song(i) for i in SONGS]
    manifest = json.dumps(dict(voice="小灯", rate=52, room=app.ROOM, songs=songs),
                          ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    html, js = templates()
    SITE.mkdir(parents=True, exist_ok=True)
    for name, content in (("stage06_compare.html", html), ("stage06_compare.js", js),
                          ("manifest.json", manifest)):
        path = SITE / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf8")
        tmp.replace(path)

    for name in app.STYLES:
        style = (app.UI / name).read_text("utf8")
        html = _adapt(html, {f'<link rel="stylesheet" href="./{name}">': "<style>" + style + "</style>"})
    html = _adapt(html, {'<script src="./stage06_compare.js" defer></script>': ""})
    first, end = html.split("</body>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    # Stream the full 128 tracks without making a duplicate WAV directory.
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
    parser = argparse.ArgumentParser(description="架构 06 八首阶段对照")
    parser.add_argument("--pack", action="store_true", help="核验新旧音轨并生成离线页")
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
