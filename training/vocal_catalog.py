"""Build a standalone local listening index alongside the vocal classification JSON."""
import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit

from assets import ROOT


GROUPS = {"train": "已入训", "selected": "已筛选", "pending": "待复筛", "web": "网络候选"}


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value if value >= 0 else None


def _audio(value, root, folder):
    # Keep the page movable together with the project. Quote literal #, % and ?
    # in filenames and never use an external URL as a media source.
    path = PurePosixPath(_text(value).replace("\\", "/"))
    if (path.is_absolute() or ".." in path.parts or ":" in str(path)
            or "\0" in str(path) or path.suffix.lower() != ".wav"):
        return ""
    return quote(Path(os.path.relpath(root / path, folder)).as_posix())


def _source(value):
    url = _text(value)
    try:
        parsed = urlsplit(url)
        if parsed.scheme in ("http", "https") and parsed.hostname and "\\" not in url:
            return url
    except ValueError:
        pass
    return ""


def _record(raw, index, root, folder):
    row = {k: _text(raw.get(k)) for k in
           ("id", "title", "group", "path", "note", "reason", "status", "duplicate_of")}
    row["id"] = row["id"] or f"#{index:03d}"
    row["title"] = row["title"] or row["id"]
    row["group"] = GROUPS.get(row["group"], row["group"] or "其他")
    row["status"] = row["status"] or "未标状态"
    row["listen"] = _audio(raw.get("listen"), root, folder)
    row["song_source"] = _source(raw.get("song_source"))
    tags = raw.get("tags") or []
    if not isinstance(tags, list):
        tags = [tags]
    row["tags"] = list(dict.fromkeys(t for t in map(_text, tags) if t)) or ["未标注"]
    row.update({k: _number(raw.get(k)) for k in ("start", "end", "duration", "hz")})
    if row["duration"] is None:
        a, b = row["start"], row["end"]
        row["duration"] = max(0, b - a) if a is not None and b is not None else 0
    row["spots"] = []
    for spot in raw.get("spots") or []:
        if not isinstance(spot, dict):
            continue
        a, b = _number(spot.get("start")), _number(spot.get("end"))
        if a is None or b is None:
            continue
        b = min(b, row["duration"]) if row["duration"] else b
        if a < b:
            row["spots"].append(dict(label=_text(spot.get("label")) or "标注", start=a, end=b))
    return row


def pack(root=None):
    root = Path(root or ROOT)
    folder = root / "训练素材" / "发声分类"
    rows = json.loads((folder / "分类结果.json").read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("分类结果应为片段记录数组")
    records = [_record(r, i, root, folder) for i, r in enumerate(rows, 1)]
    payload = json.dumps(records, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    out = folder / "逐段复听.html"
    tmp = out.with_suffix(".html.tmp")
    tmp.write_text(PAGE.replace("__RECORDS__", payload), encoding="utf8")
    tmp.replace(out)
    print(f"共 {len(records)} 条记录，已生成 {out}", flush=True)
    return out


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self' file:; img-src data:; base-uri 'none'">
<title>逐段复听 · tomorin_sing</title>
<link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}
:root{font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;color:#173338;background:#edf2f0;--line:#dce6e2;--teal:#09685e;--sub:#5e7476}
body{max-width:1450px;margin:auto;padding:22px 3vw 28px;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0}button,a,input,select{font:inherit;color:inherit}
button,a{cursor:pointer;touch-action:manipulation}
button,input,select{border:1px solid var(--line);background:white;border-radius:9px;padding:8px 13px;min-width:0}
button:hover:not(:disabled){background:#f0f7f4;border-color:#9ec0b6}
:focus-visible{outline:3px solid #e49743;outline-offset:2px}
button:disabled{opacity:.48;cursor:default}
[hidden]{display:none!important}
header,.line,.chips,.identity,.actions{display:flex;align-items:center;gap:10px}
header,.line{justify-content:space-between}
header{padding-bottom:17px}
.logo{background:#123e40;color:#98ecd1;padding:7px;border-radius:13px;width:44px;height:44px}
h1{font-size:24px;line-height:1.3;letter-spacing:.04em}
header small,#stat,.muted,.disclaimer{color:var(--sub);font-size:13px}
.box{background:white;border-radius:17px;border:1px solid var(--line);box-shadow:0 4px 18px #15363204}
.filters{padding:16px 18px}
.fields{display:grid;grid-template-columns:minmax(200px,1fr) minmax(130px,auto) minmax(148px,auto) auto;gap:10px}
select{max-width:242px}
#search{background:#f5f8f7}
.chips{flex-wrap:wrap;gap:7px;margin-top:13px}
.chips button{border-radius:99px;font-size:13px;padding:4px 11px}
.chips button[aria-pressed=true],.chips button[aria-pressed=true]:hover{color:white;background:var(--teal);border-color:var(--teal)}
.chips small{opacity:.8;margin-left:6px}
main{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(355px,1fr);gap:16px;align-items:start;margin-top:16px}
section,aside{min-width:0;overflow:hidden}
.line{padding:15px 18px;flex-wrap:wrap}
h2{font-size:16px}
.row{display:grid;width:100%;grid-template-columns:82px minmax(0,1fr) minmax(72px,auto) 68px;gap:9px;align-items:center;text-align:left;padding:12px 18px}
.row.head{background:#f6f8f7;padding-block:7px;font-size:12px;color:var(--sub)}
.row>span:last-child{text-align:right}
.row small{display:block;color:var(--sub);font-size:12px;margin-top:2px}
.clip{border:0;border-bottom:1px solid #ecf0ee;border-radius:0}
.clip[aria-current=true]{background:#e3f4ed;box-shadow:inset 4px 0 var(--teal);color:#00584e}
.clip:focus-visible{outline-offset:-3px}
.row span{min-width:0;overflow-wrap:anywhere}
.info b,.info small{display:block;text-overflow:ellipsis;white-space:nowrap;overflow:hidden}
.status{font-size:12px;max-width:125px}
#list{max-height:clamp(320px,calc(100vh - 360px),820px);overflow:auto;scrollbar-gutter:stable}
#empty,#idle{padding:38px 20px;text-align:center;color:var(--sub)}
.deck{background:#133b40;color:white;padding:20px}
.deck .line{padding:0;color:#b2d8d3;font-size:13px}
.deck h2{font-size:21px;line-height:1.4;margin:10px 0 4px;overflow-wrap:anywhere}
#summary{color:#c2deda;font-size:13px}
audio{display:block;width:100%;height:44px;margin:16px 0 12px;accent-color:#197262}
.actions button{flex:1;font-size:13px;color:#ecfaf6;background:#ffffff09;border-color:#ffffff40;padding:7px}
.actions button:hover:not(:disabled){background:#ffffff1c}
.actions button[aria-pressed=true]{background:#a0ead5;color:#16393a}
#error{color:#ffdfb8;margin-top:9px}
.detail{padding:17px 20px 20px;overflow-wrap:anywhere}
.detail .line{padding:0;gap:6px}
.detail p{margin-top:6px;white-space:pre-wrap}
#spots{display:grid;gap:7px;margin:9px 0 15px}
#spots button{display:flex;justify-content:space-between;align-items:center;gap:9px;text-align:left}
#spots button span{white-space:nowrap;font-size:12px;color:var(--sub)}
#spots button[aria-pressed=true]{border-color:#e3a453;background:#fff4df;color:#774500}
#spots button[aria-pressed=true] span{color:#775730}
.link,a{padding:0;background:none;border:0;color:var(--teal);font-weight:600;text-underline-offset:3px}
.detail article{margin-top:14px;border-top:1px solid var(--line);padding-top:13px}
.detail article b{font-size:13px;color:var(--sub)}
#tags{color:var(--teal);font-size:13px}
#duplicate{margin-top:8px}
details{margin-top:14px;color:var(--sub);font-size:12px}
summary{cursor:pointer}
footer{text-align:center;padding-top:15px;color:var(--sub);font-size:12px}
@media(max-width:920px){
 body{padding:14px}.row{grid-template-columns:65px minmax(0,1fr) 58px;padding:11px 12px}.status{display:none}
 main{grid-template-columns:minmax(0,1fr) 355px}.fields{grid-template-columns:minmax(150px,1fr) 120px 140px auto}
}
@media(max-width:740px){
 header{align-items:flex-start;flex-direction:column;gap:6px}.fields{grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto}
 #search{grid-column:1/-1}main{display:flex;flex-direction:column-reverse;gap:12px}
 section,aside{width:100%}.filters,.deck,.detail{padding:14px}.chips{gap:5px}
 .chips button{padding:4px 8px}#list{max-height:55vh}.disclaimer{font-size:12px}
}
</style>
</head>
<body>
<header>
  <div class="identity">
    <svg class="logo" viewBox="0 0 32 32" aria-hidden="true"><path d="M4 13v6m6-13v20m6-15v10m6-17v24m6-15v6" stroke="currentColor" stroke-width="3" stroke-linecap="round"/></svg>
    <div><small>tomorin_sing · 发声分类</small><h1>逐段复听</h1></div>
  </div>
  <p class="disclaimer">声学候选不等于确认的唱法，时长按片段去重。</p>
</header>
<div class="filters box">
  <div class="fields">
    <input type="search" id="search" placeholder="搜索编号、歌名、标签或听评" aria-label="搜索片段">
    <select id="group" aria-label="批次"><option value="">全部批次</option></select>
    <select id="status" aria-label="状态"><option value="">全部状态</option></select>
    <button id="clear">重置</button>
  </div>
  <div class="chips" id="filters" role="group" aria-label="分类标签，多选时匹配任一标签"></div>
</div>
<main>
  <section class="box">
    <div class="line"><h2>片段目录</h2><span id="stat" role="status"></span></div>
    <div class="row head"><span>编号 / 批次</span><span>曲目 / 发声标签</span><span class="status">状态</span><span>时长</span></div>
    <div id="list"></div>
    <p id="empty" hidden>没有匹配的片段。请换个关键词或重置筛选。</p>
  </section>
  <aside class="box">
    <p id="idle" hidden>选择一个片段开始复听</p>
    <div id="player" hidden>
      <div class="deck">
        <div class="line"><span id="batch"></span><span id="state"></span></div>
        <h2 id="title"></h2>
        <div id="summary"></div>
        <audio id="audio" controls preload="metadata" aria-label="当前片段"></audio>
        <div class="actions">
          <button id="prev">← 上一段</button>
          <button id="loop" aria-pressed="false">循环全段</button>
          <button id="next">下一段 →</button>
        </div>
        <p id="error" role="alert" hidden></p>
      </div>
      <div class="detail">
        <div class="line"><b>关键段复听</b><button class="link" id="cancel" hidden>取消循环</button></div>
        <div id="spots"></div>
        <div class="line"><span id="origin" class="muted"></span><a id="source" target="_blank" rel="noopener noreferrer" hidden>原音来源 ↗</a></div>
        <button class="link" id="duplicate" hidden></button>
        <article><b>发声标签</b><p id="tags"></p></article>
        <article id="reasonBox"><b>分类依据</b><p id="reason"></p></article>
        <article id="noteBox"><b>来源与听评</b><p id="note"></p></article>
        <details id="pathBox"><summary>素材路径</summary><p id="path"></p></details>
      </div>
    </div>
  </aside>
</main>
<footer>点击片段即可播放 · ← → 切换片段 · 空格播放或暂停 · 点击标注循环关键段</footer>
<script id="catalog" type="application/json">__RECORDS__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const audio = $("audio"), rows = JSON.parse($("catalog").textContent);
const byId = new Map(rows.map(r => [r.id, r]));
const tags = [...new Set(rows.flatMap(r => r.tags))];
const chosen = new Set();
const searchText = new Map(rows.map(r => [r, [r.id,r.title,r.group,r.status,r.reason,r.note,
  r.path,r.duplicate_of,...r.tags,...r.spots.map(s => s.label)].join(" ").toLowerCase()]));
let shown = [], current = null, spot = null, frame = 0, pending = null;
function node(name, text, cls = "") {
  const el = document.createElement(name);
  el.textContent = text;
  el.className = cls;
  return el;
}
function clock(seconds, decimals = 0) {
  const scale = 10 ** decimals, t = Math.round(seconds * scale);
  const pad = n => String(n).padStart(2,"0");
  return pad(Math.floor(t / scale / 60)) + ":" + pad(Math.floor(t / scale) % 60)
    + (decimals ? "." + String(t % scale).padStart(decimals,"0") : "");
}
function span(a, b) {
  return [a,b].filter(x => x != null).map(x => clock(x,2)).join(" – ");
}
function stats(list) {
  const unique = new Map();
  for (const r of list) {
    const id = r.duplicate_of || r.id;
    if (!unique.has(id)) unique.set(id, byId.get(id)?.duration || r.duration);
  }
  const seconds = [...unique.values()].reduce((sum,t) => sum + t, 0);
  return list.length + " 条记录 · 去重 " + unique.size + " 段 · " + clock(seconds,1);
}
function filter() {
  const words = $("search").value.trim().toLowerCase().split(/\s+/);
  const batch = $("group").value, state = $("status").value;
  const matches = rows.filter(r => (!batch || batch === r.group) && (!state || state === r.status)
    && words.every(w => searchText.get(r).includes(w)));
  shown = matches.filter(r => !chosen.size || r.tags.some(t => chosen.has(t)));
  $("stat").textContent = stats(shown);
  $("empty").hidden = !!shown.length;
  for (const [tag,b] of chips) {
    b.setAttribute("aria-pressed", tag ? chosen.has(tag) : !chosen.size);
    b.lastChild.textContent = tag ? matches.filter(r => r.tags.includes(tag)).length : matches.length;
  }
  $("list").replaceChildren(...shown.map(r => {
    const button = node("button", "", "row clip");
    const id = node("span", r.id), title = node("span","","info");
    id.append(node("small", r.group));
    title.append(node("b", r.title), node("small", (r.duplicate_of ? "同 " + r.duplicate_of + " · " : "") + r.tags.join(" · ")));
    button.append(id, title, node("span", r.status, "status"), node("span", r.duration ? r.duration.toFixed(2) + "s" : "—"));
    button.onclick = () => {
      if (current === r && !audio.paused) audio.pause();
      else select(r, true);
    };
    return button;
  }));
  select(shown.includes(current) ? current : shown[0] || null, false);
}
function reset() {
  $("search").value = $("group").value = $("status").value = "";
  chosen.clear();
  filter();
}
function message(text) {
  $("error").hidden = !text;
  $("error").textContent = text;
}
function play() {
  if (!current?.listen) return;
  const row = current;
  audio.play().catch(error => {
    if (current === row && error.name !== "AbortError") message("无法播放，请检查片段文件或点击播放键重试。");
  });
}
function setLoop(point = null, full = false) {
  cancelAnimationFrame(frame);
  spot = point;
  audio.loop = full;
  $("loop").setAttribute("aria-pressed", full);
  $("cancel").hidden = !point && !full;
  for (const b of $("spots").children) b.setAttribute("aria-pressed", !!spot && b.point === spot);
  if (spot && !audio.paused) watch();
}
function seek(time) {
  pending = audio.readyState ? null : time;
  if (pending === null) audio.currentTime = time;
}
function checkEnd() {
  if (spot && !audio.seeking && audio.currentTime >= spot.end) seek(spot.start);
}
function watch() {
  cancelAnimationFrame(frame);
  if (!spot || audio.paused) return;
  checkEnd();
  frame = requestAnimationFrame(watch);
}
audio.onloadedmetadata = () => {
  if (pending !== null) seek(pending);
};
audio.onplaying = () => { message(""); watch(); };
audio.ontimeupdate = checkEnd;
audio.onended = () => {
  if (spot && spot.start < audio.duration) { seek(spot.start); play(); }
};
audio.onerror = () => { if (current?.listen) message("找不到本地音频。请保留项目目录结构，并检查 WAV 文件。"); };
function details(r) {
  $("batch").textContent = r.id + " · " + r.group;
  $("state").textContent = r.status;
  $("title").textContent = r.title;
  $("summary").textContent = [r.duration ? r.duration.toFixed(2) + " 秒" : "",
    r.hz ? r.hz.toFixed(1) + " Hz" : ""].filter(Boolean).join(" · ");
  $("tags").textContent = r.tags.join(" · ");
  for (const k of ["note","path","reason"]) {
    $(k).textContent = r[k];
    $(k+"Box").hidden = !r[k];
  }
  $("source").hidden = !r.song_source;
  if (r.song_source) $("source").href = r.song_source;
  else $("source").removeAttribute("href");
  const range = span(r.start, r.end);
  $("origin").textContent = range ? "原曲 " + range : "原曲时间未标注";
  const original = byId.get(r.duplicate_of);
  $("duplicate").hidden = !original || original === r;
  $("duplicate").textContent = "同段已入训 · 复听 " + r.duplicate_of + " →";
  $("duplicate").onclick = () => { reset(); select(original, true); };
  $("spots").replaceChildren();
  if (!r.spots.length) $("spots").append(node("span","未标注关键段，可循环全段。","muted"));
  for (const s of r.spots) {
    const b = node("button","▶  " + s.label);
    b.point = s;
    b.disabled = !r.listen;
    b.setAttribute("aria-pressed", false);
    b.append(node("span", span(s.start,s.end)));
    b.onclick = () => {
      if (spot === s) { setLoop(); return; }
      setLoop(s);
      seek(s.start);
      play();
    };
    $("spots").append(b);
  }
}
function select(row, autoplay) {
  const index = shown.indexOf(row);
  $("idle").hidden = !!row;
  $("player").hidden = !row;
  $("prev").disabled = index <= 0;
  $("next").disabled = index < 0 || index === shown.length-1;
  Array.from($("list").children).forEach((b,i) => b.setAttribute("aria-current", i === index));
  const button = $("list").children[index];
  if (button) {
    const list = $("list"), box = list.getBoundingClientRect(), rect = button.getBoundingClientRect();
    if (rect.top < box.top) list.scrollTop += rect.top - box.top;
    if (rect.bottom > box.bottom) list.scrollTop += rect.bottom - box.bottom;
  }
  if (current !== row) {
    audio.pause();
    setLoop();
    pending = null;
    current = row;
    if (row?.listen) audio.src = row.listen;
    else audio.removeAttribute("src");
    audio.load();
    if (!row) return;
    details(row);
    $("loop").disabled = !row.listen;
    message(row.listen ? "" : "此记录暂无可播放的 WAV 片段。");
  }
  if (autoplay) play();
}
function step(delta) {
  const row = shown[shown.indexOf(current)+delta];
  if (row) select(row,true);
}
for (const key of ["group","status"]) {
  for (const text of new Set(rows.map(r => r[key]))) $(key).append(node("option",text));
  $(key).onchange = filter;
}
const chips = new Map();
for (const tag of ["",...tags]) {
  const b = node("button", tag || "全部标签");
  b.append(node("small",""));
  b.onclick = () => {
    if (!tag) chosen.clear();
    else if (chosen.has(tag)) chosen.delete(tag);
    else chosen.add(tag);
    filter();
  };
  chips.set(tag,b);
  $("filters").append(b);
}
$("filters").append(node("span","多选匹配任一标签","muted"));
$("search").oninput = filter;
$("clear").onclick = reset;
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("loop").onclick = () => { setLoop(null,!audio.loop); if (audio.loop) play(); };
$("cancel").onclick = () => setLoop();
document.addEventListener("keydown",e => {
  if (!current || e.ctrlKey || e.altKey || e.metaKey || e.isComposing
      || ["INPUT","SELECT","AUDIO"].includes(e.target.tagName)) return;
  if (e.key === "ArrowLeft") step(-1);
  else if (e.key === "ArrowRight") step(1);
  else if (e.key === " " && e.target.tagName !== "BUTTON") {
    if (!e.repeat) audio.paused ? play() : audio.pause();
  } else return;
  e.preventDefault();
});
if (typeof location !== "undefined" && typeof URLSearchParams !== "undefined") {
  const params = new URLSearchParams(location.search);
  for (const key of ["status","group"]) {
    const wanted = params.get(key);
    if (wanted && rows.some(r => r[key] === wanted)) $(key).value = wanted;
  }
  const query = params.get("q");
  if (query) $("search").value = query.slice(0, 80);
}
filter();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成发声分类的本地逐段复听页")
    parser.add_argument("--pack", action="store_true", help="生成逐段复听.html（默认操作）")
    parser.parse_args()
    pack()
