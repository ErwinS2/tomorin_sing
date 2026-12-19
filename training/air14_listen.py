"""Build or serve the G / independent airflow decoder listening test."""
import argparse
import hashlib
import json
from http.server import ThreadingHTTPServer

from training import voc13_listen as base
from training.guard11_listen import Player

HERE = base.ROOT / "训练记录" / "架构14" / "试听"
PORT = 17918
URL = f"http://127.0.0.1:{PORT}/"


def _tracks(root, record):
    keys = set(record["arms"])
    base._check(keys in ({"G", "W"}, {"G", "W", "B"}) and record["preferred"] == "W",
                "需要原版 G、双分支 W，可另加 B")
    # Reuse the same digest, path, sample format and alignment checks as G/V.
    files, playlist = base._tracks(root, record)
    playlist["arms"] = {k: record["arms"][k] for k in ("G", "W", "B") if k in keys}
    # Keep diagnostic values out of the HTML, including in the blind round.
    for song in playlist["songs"]:
        song["spots"] = [dict(at=p["at"], label=p["label"]) for p in song["spots"]]
    return files, playlist


def _page(playlist):
    page = base.TEMPLATE.read_text("utf8")
    replacements = {
        "字头试听": "气声盲听",
        "G · 干声等响": "G · 等响干声",
        "重点字头": "换气与起音",
        "对照方案": "气流解码对照",
        "<p>每次选一版，与原版 G 在同一位置切换。</p>": """
  <p id="help">选一版与原版 G 对听。打开盲听后，两边顺序随机。</p>""",
        "建议分两遍听": "先听气流，再听转音",
        "先听辅音刚接上元音时，有没有多出一声短促的“滋”或“噼啪”。":
            "吸气和轻声延长时，留意气流里有没有细细的电流声、哨音或断续感。",
        "再听这个字有没有变轻、变糊，特别留意弱字和气声。":
            "气声转成实声时，听衔接是否平滑，字头、气息和元音厚度是否保留。",
        '<div class="notes">': """
  <div id="again" hidden>
    <p>同一句，从相同位置听两遍。</p>
    <div class="row">
      <button id="repeat" title="重播片段 (R)" aria-keyshortcuts="R">重播片段</button>
      <button id="other" title="换边重播 (C)" aria-keyshortcuts="C">换边重播</button>
    </div>
  </div>
  <div class="notes">""",
        "</style>": """
  #help{margin-bottom:16px}
  #again{margin:0 0 18px}
  #again p{font-size:13px;color:var(--muted);margin-bottom:9px}
  #again button{flex:1;white-space:nowrap;padding-inline:6px}
  #again button:last-child{background:var(--accent);color:white}
  #again button:last-child:hover{background:#4537b7}
  #arms em{font-style:normal}
</style>""",
        "press($(\"blind\"),blind);": """
  press($("blind"),blind);
  $("downloads").hidden=blind;
  $("arms").hidden=blind;
  $("help").textContent=blind
    ?"A、B 顺序随机。按 X 原位切换，点击揭晓查看对应版本。"
    :"选一版与原版 G 对听。打开盲听后，两边顺序随机。";
  [...$("spots").children].forEach((btn,j)=>{
    btn.lastChild.textContent=blind?"片段 "+two(j+1):current().spots[j].label;
  });""",
        "btn.append(time,label);": """
    const description=document.createElement("span");
    description.textContent=label;
    btn.append(time,description);""",
        '$("window").hidden=!loop;': '$("window").hidden=!loop;$("again").hidden=!loop;',
        "if(blind)shuffle();": """
  if(blind){
    stop();shuffle();
    if(loop)setPosition(loop.start);
  }""",
        '$("retry").onclick=()=>load();': """
$("retry").onclick=()=>load();
function replay(swap){
  if(!ready||!loop)return;
  stop();
  if(swap)select(1-slot);
  setPosition(loop.start);play();
}
$("repeat").onclick=()=>replay(false);
$("other").onclick=()=>replay(true);""",
        'KeyX:"swap",': 'KeyX:"swap",KeyR:"repeat",KeyC:"other",',
        '<kbd>←</kbd> <kbd>→</kbd> 前后 5 秒':
            '<kbd>R</kbd> 重播片段　 <kbd>C</kbd> 换边重播',
        "updatePlay();adjust();load();tick();":
            'if(params.get("blind")==="1"){blind=true;shuffle()}\nupdatePlay();adjust();load();tick();',
    }
    for old, new in replacements.items():
        base._check(old in page, "试听模板发生改变，请核对 " + old)
        page = page.replace(old, new)
    payload = json.dumps(playlist, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    base._check(page.count("/*MANIFEST*/null") == 1, "试听模板缺少播放清单")
    return page.replace("/*MANIFEST*/null", payload).encode("utf8")


def build(root=HERE):
    record = json.loads((root / "音轨.json").read_text("utf8"))
    _, playlist = _tracks(root, record)
    page = _page(playlist)
    record.update(html=hashlib.sha256(page).hexdigest(), playlist=playlist)
    encoded = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False).encode("utf8")
    base._write(root / "index.html", page)
    base._write(root / "验收.json", encoded)
    return record


def catalog(root=HERE):
    record = json.loads((root / "验收.json").read_text("utf8"))
    files, playlist = _tracks(root, record)
    base._check(record["playlist"] == playlist, "试听清单已变化")
    files["/"] = base._verified(root, "index.html", record["html"])
    return files


def serve():
    files = catalog()
    with ThreadingHTTPServer(("127.0.0.1", PORT), Player) as server:
        server.authority = f"127.0.0.1:{PORT}"
        server.files = files
        print(URL, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="验收音频并生成离线试听页")
    if parser.parse_args().build:
        build()
        print(HERE / "index.html")
    else:
        serve()
