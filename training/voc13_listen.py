"""Build the offline G/vocoder comparison, or serve its verified files on loopback."""
import argparse
import hashlib
import json
import math
import re
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.guard11_listen import Player

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "训练记录" / "架构13" / "试听"
TEMPLATE = ROOT / "studio" / "g_guard.html"
PORT = 17917
URL = f"http://127.0.0.1:{PORT}/"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _verified(root, name, checksum):
    path = (root / name).resolve(strict=True)
    _check(path.is_relative_to(root.resolve()) and path.is_file(), "试听目录外的文件")
    stamp = path.stat().st_mtime_ns
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    _check(actual == checksum and path.stat().st_mtime_ns == stamp, "试听文件发生改变 " + name)
    return path, stamp


def _tracks(root, data):
    """Use the published SHA, track order and exact PCM lengths for both playback paths."""
    arms, songs = data["arms"], data["songs"]
    _check(len(songs) == 4 and len(arms) in (2, 3) and "G" in arms
           and data["preferred"] in arms and data["preferred"] != "G", "试听方案不完整")
    _check(all(re.fullmatch("[A-Z]", k) and isinstance(v, str) and v for k,v in arms.items()),
           "无效版本名")
    verified, playlist = {}, []
    for i, song in enumerate(songs):
        duration = song["seconds"]
        _check(set(song["versions"]) == set(arms) and math.isfinite(duration) and duration > 0,
               "试听版本或时长不符")
        spots = song.get("spots", [])
        _check(all(0 <= s["at"] < duration and isinstance(s["label"], str) for s in spots),
               "试听位置越界")
        files, lengths = {}, set()
        for k, item in song["versions"].items():
            name = item["file"]
            _check(name == f"{i}/{k}.wav", "试听文件与版本不符")
            verified["/" + name] = _verified(root, name, item["sha256"])
            with wave.open(str(verified["/" + name][0]), "rb") as audio:
                frames = audio.getnframes()
                _check(audio.getframerate() == 44100 and audio.getnchannels() == 2
                       and audio.getsampwidth() == 3 and abs(frames / 44100 - duration) < .01,
                       "整曲 WAV 格式或时长不符 " + name)
                lengths.add(frames)
            files[k] = name
        _check(len(lengths) == 1, "同曲音轨未对齐")
        playlist.append(dict(title=song["title"], seconds=duration, spots=spots, files=files))
    return verified, dict(songs=playlist, arms=arms, preferred=data["preferred"])


def _page(playlist):
    page = TEMPLATE.read_text("utf8")
    # Only the playback data is embedded. Do not expose local paths or scores.
    payload = json.dumps(playlist, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    edits = {
        "字头试听": "声码器对照",
        "G · 干声等响": "G · 等响干声",
        "重点字头": "重点片段",
        "对照方案": "四级上采样检查",
        "每次选一版，与原版 G 在同一位置切换。": "同一份 G 权重。按 X 原位切换，盲听时 A、B 顺序随机。",
        "建议分两遍听": "先辨杂音，再听咬字",
        "先听辅音刚接上元音时，有没有多出一声短促的“滋”或“噼啪”。":
            "选中片段循环试听，留意起音和滑音里短促的电流声。",
        "再听这个字有没有变轻、变糊，特别留意弱字和气声。":
            "再听轻辅音有没有被吞掉，元音的厚度和气声是否保留。",
        # Start a blind round paused, so a mid-note gain change cannot reveal the order.
        "if(blind)shuffle();": "if(blind){stop();shuffle()}",
        'press($("blind"),blind);': 'press($("blind"),blind);$("downloads").hidden=blind;',
        'updatePlay();adjust();load();tick();':
            'if(params.get("blind")==="1"){blind=true;shuffle()}\nupdatePlay();adjust();load();tick();',
        "/*MANIFEST*/null": payload,
    }
    for old, new in edits.items():
        _check(old in page, "试听模板已变化，请核对 " + old)
        page = page.replace(old,new)
    return page.encode("utf8")


def _write(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build(root=HERE):
    record = json.loads((root / "音轨.json").read_text("utf8"))
    _, playlist = _tracks(root, record)
    page = _page(playlist)
    record.update(html=hashlib.sha256(page).hexdigest(), playlist=playlist)
    encoded = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False).encode("utf8")
    _write(root / "index.html", page)
    _write(root / "验收.json", encoded)
    return record


def catalog(root=HERE):
    record = json.loads((root / "验收.json").read_text("utf8"))
    files, playlist = _tracks(root, record)
    _check(record["playlist"] == playlist, "播放清单已变化")
    files["/"] = _verified(root, "index.html", record["html"])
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
    parser.add_argument("--build", action="store_true", help="校验音轨并生成可离线打开的试听页")
    if parser.parse_args().build:
        build()
        print(HERE / "index.html")
    else:
        serve()
