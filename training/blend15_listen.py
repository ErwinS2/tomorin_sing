"""Build or serve the matched W and X listening set without changing the W archive."""
import argparse
import hashlib
import json
import math
import wave
from http.server import ThreadingHTTPServer

from training import air14_listen as air, voc13_listen as base
from training.guard11_listen import Player

HERE = base.ROOT / "训练记录" / "架构15" / "试听"
PORT = 17919
URL = f"http://127.0.0.1:{PORT}/"
PAIR = ("W", "X")


def _tracks(root, record):
    # The older catalog requires a G file. Verify the actual W and X paths,
    # keeping the previous player's hash, timestamp and PCM checks.
    arms = record["arms"]
    base._check(set(arms) == set(PAIR) and record["preferred"] == "X"
                and all(isinstance(v, str) and v.strip() for v in arms.values())
                and len(record["songs"]) == 4, "需要四首 W 与 X 的整曲对照")
    verified, songs = {}, []
    for i, song in enumerate(record["songs"]):
        duration = song["seconds"]
        base._check(set(song["versions"]) == set(PAIR) and math.isfinite(duration)
                    and duration > 0, "试听版本或时长不符")
        names, lengths = {}, set()
        for k in PAIR:
            item = song["versions"][k]
            name = names[k] = item["file"]
            base._check(name == f"{i}/{k}.wav", "试听音轨与版本不符")
            verified["/" + name] = base._verified(root, name, item["sha256"])
            with wave.open(str(verified["/" + name][0]), "rb") as wav:
                frames = wav.getnframes()
                base._check(wav.getframerate() == 44100 and wav.getnchannels() == 2
                            and wav.getsampwidth() == 3 and abs(frames / 44100 - duration) < .01,
                            "整曲 WAV 格式或时长不符 " + name)
                lengths.add(frames)
        base._check(len(lengths) == 1, "同曲音轨未对齐")
        spots = [dict(at=p["at"], label=p["label"]) for p in song.get("spots", [])]
        base._check(all(0 <= p["at"] < duration and isinstance(p["label"], str)
                        for p in spots), "试听位置越界")
        songs.append(dict(title=song["title"], seconds=duration, spots=spots, files=names))
    return verified, dict(songs=songs, arms={k: arms[k] for k in PAIR}, preferred="X")


def _page(playlist):
    # Insert the custom data last so template edits never change a title or label.
    page = air._page(None).decode("utf8")
    edits = {
        "气声盲听": "气实融合盲听",
        "G · 等响干声": "W / X · 等响干声",
        "换气与起音": "重点乐句",
        "气流解码对照": "气声与实声",
        "选一版与原版 G 对听。打开盲听后，两边顺序随机。":
            "点击版本原位切换。开启盲听后，A、B 随机分配。",
        "按 X 原位切换": "按 X 键原位切换",
        "先听气流，再听转音": "先听气息，再听换声",
        "吸气和轻声延长时，留意气流里有没有细细的电流声、哨音或断续感。":
            "带音高的气声里，听旋律是否清楚，气息有没有细碎的电流声。",
        "气声转成实声时，听衔接是否平滑，字头、气息和元音厚度是否保留。":
            "轻高音和假声段，听气声转实声时是否连贯，音色有没有突然变薄或发紧。",
        'id="file0" download>G</a>': 'id="file0" download>W</a>',
        'const variants=Object.keys(arms).filter(k=>k!=="G");':
            'const variants=Object.keys(arms).filter(k=>k!=="W");',
        'keys=()=>["G",key]': 'keys=()=>["W",key]',
        # Both files are already loaded. These controls select the actual track
        # even after a blind round where the first button may refer to X.
        '[...$("arms").children].forEach((b,j)=>press(b,variants[j]===key));': '',
        'press($("blind"),blind);': '''
  [...$("arms").children].forEach((b,j)=>press(b,!blind&&selected()===j));
  press($("blind"),blind);''',
        '''variants.forEach(k=>{
  const b=button("arms",()=>{
    if(key===k)return;
    const resume=playing;stop();key=k;shuffle();load(resume);
  });''': '''keys().forEach((k,j)=>{
  const b=button("arms",()=>select(j^flip));''',
        'b.append(label,arms[k],check);':
            r'b.append(label,arms[k].replace(/^[WX]\s*[·-]\s*/,""),check);',
    }
    for old, new in edits.items():
        base._check(old in page, "试听模板已变化，请核对 " + old)
        page = page.replace(old, new)
    marker = "const manifest=null;"
    base._check(page.count(marker) == 1, "试听模板缺少播放清单")
    payload = json.dumps(playlist, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return page.replace(marker, "const manifest=" + payload + ";").encode("utf8")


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
    parser.add_argument("--build", action="store_true", help="验收 W / X 音轨并生成离线试听页")
    if parser.parse_args().build:
        build()
        print(HERE / "index.html")
    else:
        serve()
