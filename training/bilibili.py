"""Import explicitly named, public Bilibili audio into the local candidate pool."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import urljoin, urlsplit

import requests


ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "训练素材" / "候选"
API = "https://api.bilibili.com/x/"
HEADERS = {
    "Referer": "https://www.bilibili.com/",
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
}
VIDEO = re.compile(r"(?:(?:https://)?www\.bilibili\.com/video/)?"
                   r"(BV[A-Za-z0-9]{10})/?(?:\?(?:p=([1-9][0-9]{0,5}))?)?")
CDN = re.compile(r"(?:[a-z0-9-]+\.)+bilivideo\.(?:com|cn)(?::443)?", re.ASCII)


class ImportFailure(Exception):
    """Safe to display. Never include signed URLs or raw exceptions here."""


def parse_video(value):
    found = VIDEO.fullmatch(value.strip())
    if not found:
        raise ImportFailure("仅支持 BV 号或 www.bilibili.com/video/BV…/ 链接，可附 ?p=分集号。")
    return found[1], int(found[2] or 1)


def _digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _existing(audio, sidecar, video):
    if not any(p.exists() or p.is_symlink() for p in (audio, sidecar)):
        return False
    if all(p.is_file() and not p.is_symlink() for p in (audio, sidecar)):
        try:
            info = json.loads(sidecar.read_text("utf8"))
            if parse_video(info["url"]) == video and info["sha256"] == _digest(audio):
                return True
        except (ImportFailure, ValueError, KeyError, TypeError, AttributeError):
            pass
    raise ImportFailure("已有文件不完整、来源不同或 SHA-256 不符，未覆盖。")


def _api(session, method, **params):
    with session.get(API + method, params=params, timeout=(10, 25),
                     allow_redirects=False) as response:
        if response.status_code != 200:
            raise ImportFailure("公开接口不可用，已停止该条导入。")
        result = response.json()
        if result.get("code") != 0 or not isinstance(result.get("data"), dict):
            raise ImportFailure("无法公开访问该视频或音轨。")
        return result["data"]


def _sources(data):
    streams = (data.get("dash") or {}).get("audio") or []
    aac = [s for s in streams if str(s.get("codecs", "")).lower().startswith(("mp4a.40", "aac"))]
    if not aac:
        raise ImportFailure("该分集没有公开可用的 AAC 音轨。")
    best = max(aac, key=lambda s: int(s.get("bandwidth", 0)))
    yield best.get("baseUrl") or best.get("base_url")
    yield from best.get("backupUrl") or best.get("backup_url") or []


def _download(session, url, path):
    # Check the next destination before every request, including each redirect.
    for _ in range(5):
        if not isinstance(url, str) or "\\" in url or any(c.isspace() for c in url):
            break
        target = urlsplit(url)
        if target.scheme != "https" or not CDN.fullmatch(target.netloc.lower()):
            break
        with session.get(url, stream=True, allow_redirects=False, timeout=(10, 45)) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status_code != 200:
                break
            with path.open("wb") as out:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    out.write(chunk)
            expected = response.headers.get("Content-Length")
            if expected and not response.headers.get("Content-Encoding"):
                if path.stat().st_size != int(expected):
                    break
            if path.stat().st_size:
                return
            break
    raise ImportFailure("音轨来源或响应无效。")


def _probe(path, duration):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
         "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels,duration,bit_rate",
         "-of", "json", str(path)], capture_output=True, timeout=30, check=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    length = float(stream["duration"])
    if (stream["codec_name"] != "aac" or not math.isfinite(length) or length <= 0
            or not math.isfinite(duration) or duration <= 0 or abs(length - duration) > 4):
        raise ImportFailure("音频编码或时长不符。")
    return stream


def _publish(source, dest):
    # Same filesystem. Neither operation overwrites an existing destination.
    if os.name == "nt":
        source.rename(dest)
    else:
        os.link(source, dest)


def import_video(value):
    bvid, number = parse_video(value)
    stem = bvid if number == 1 else f"{bvid}-P{number}"
    audio = CANDIDATES / (stem + ".m4a")
    sidecar = audio.with_suffix(".json")
    try:
        if _existing(audio, sidecar, (bvid, number)):
            return audio, False
        CANDIDATES.mkdir(exist_ok=True, parents=True)
        with requests.Session() as session, tempfile.TemporaryDirectory(dir=CANDIDATES) as tmp:
            session.trust_env = False  # No implicit .netrc credentials.
            session.headers.update(HEADERS)
            view = _api(session, "web-interface/view", bvid=bvid)
            page = next((x for x in view["pages"] if x["page"] == number), None)
            if not page or view.get("bvid") != bvid:
                raise ImportFailure("未找到指定视频或分集。")
            playback = _api(session, "player/playurl", bvid=bvid, cid=page["cid"], fnval=16)
            temp_audio, temp_json = Path(tmp) / audio.name, Path(tmp) / sidecar.name
            for url in _sources(playback):
                try:
                    _download(session, url, temp_audio)
                    stream = _probe(temp_audio, float(page["duration"]))
                    break
                except (requests.RequestException, ImportFailure, subprocess.SubprocessError,
                        KeyError, IndexError, ValueError, TypeError):
                    continue
            else:
                raise ImportFailure("主备音轨均不可用或未通过 AAC 和时长检查。")
            metadata = {
                "url": f"https://www.bilibili.com/video/{bvid}/?p={number}",
                "title": view["title"], "part": page["part"], "uploader": view["owner"]["name"],
                "stream": stream, "sha256": _digest(temp_audio),
                "usage": "本地候选音频，未核实再利用许可，勿分发。",
            }
            temp_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", "utf8")
            first = temp_audio.stat()
            _publish(temp_audio, audio)
            try:
                _publish(temp_json, sidecar)
            except OSError:
                if os.path.samestat(first, audio.stat()) and _digest(audio) == metadata["sha256"]:
                    audio.unlink()
                raise
        return audio, True
    except FileExistsError:
        raise ImportFailure("文件已存在，未覆盖。") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, subprocess.SubprocessError):
        raise ImportFailure("导入失败，请检查网络、可写目录、公开分集与 ffprobe 安装。") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description="仅导入指定 B 站视频的公开音轨，保存到训练素材/候选。")
    parser.add_argument("videos", nargs="*", metavar="BV或视频链接")
    videos = parser.parse_args(argv).videos
    if not videos:
        print("输入 B 站公开视频链接或 BV 号，多条可用空格分隔。多分集可加 ?p=4。")
        print("只保存公开音轨与来源信息，不会自动加入训练。")
        try:
            videos = input("粘贴后按回车 > ").split()
        except EOFError:
            return 1
    failures = 0
    for i, item in enumerate(videos, 1):
        try:
            audio, created = import_video(item)
            print("已导入" if created else "校验通过，跳过", audio.name)
        except ImportFailure as exc:
            failures += 1
            print(f"第 {i} 项失败  {exc}", file=sys.stderr)
    if videos:
        print("候选目录", CANDIDATES)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
