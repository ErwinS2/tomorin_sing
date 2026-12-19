"""Build an offline quartet player beside the original WAVs.

Only anonymous paths, vote keys and one shared waveform per song are needed
for playback. A classic inline script and HTMLAudioElement work under file://.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import tempfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf


STUDIO = Path(__file__).resolve().parents[1] / "studio"


def _key(values) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:32]


def _song(root: Path, row: dict) -> dict:
    versions = row["versions"]
    if len(versions) != 4 or len({v["name"].strip() for v in versions}) != 4:
        raise ValueError("每首歌需要四个不同的版本名")
    tracks = {}
    shape = None
    power = np.zeros(256, dtype=np.float64)
    for version in versions:
        name = version["name"].strip()
        path = (root / version["file"]).resolve()
        relative = path.relative_to(root)
        if path.suffix.lower() != ".wav" or not name:
            raise ValueError("请提供带名称的 WAV 版本")
        data = path.read_bytes()
        pcm, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        if not len(pcm) or not np.isfinite(pcm).all():
            raise ValueError(f"音频为空或含无效样本 {relative}")
        if shape is not None and shape != (pcm.shape, rate):
            raise ValueError(f"《{row['title']}》四个版本的时长、采样率或声道数不同")
        shape = pcm.shape, rate
        # All versions contribute to the same visual trace, even after switching.
        energy = np.square(pcm).mean(axis=1)
        edges = np.linspace(0, len(energy), len(power) + 1, dtype=int)
        cumulative = np.r_[0., np.cumsum(energy, dtype=np.float64)]
        power += np.diff(cumulative[edges]) / np.maximum(1, np.diff(edges))
        key = _key([name, hashlib.sha256(data).hexdigest()])
        tracks[key] = {"name": name, "src": quote(relative.as_posix())}
    peaks = np.sqrt(power)
    return {
        "title": row["title"], "artist": row.get("artist"), "start": row.get("start"),
        "focus": row.get("focus"), "id": _key([row["title"], sorted(tracks)]),
        "tracks": tracks, "seconds": shape[0][0] / shape[1],
        "peaks": np.rint(peaks * 100 / max(1e-8, peaks.max())).astype(int).tolist(),
    }


def write_page(root: Path, rows: list[dict], title: str = "tomorin_sing · 架构盲听") -> Path:
    """Write a single HTML file. Regeneration preserves votes on unchanged clips."""
    root = Path(root).resolve()
    songs = [_song(root, row) for row in rows]
    if not songs or len({s["id"] for s in songs}) != len(songs):
        raise ValueError("请提供至少一首曲目，且不要重复同一组音频")
    payload = json.dumps(songs, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")

    def read(name):
        return (STUDIO / name).read_text(encoding="utf-8")

    # Reuse the existing comparison UI, never the online API or its vote namespace.
    page = read("compare.html")
    cover = "data:image/svg+xml," + quote(read("cover.svg"))
    page = page.replace('"/cover.svg"', f'"{cover}"')
    for name in ("studio.css", "compare.css"):
        page = page.replace(f'<link rel="stylesheet" href="/{name}">', f'<style>{read(name)}</style>')
    page = page.replace('<script src="/compare.js" defer></script>', "")
    page = page.replace('href="/" class="brand"', 'href="#workspace" class="brand"')
    page = page.replace("url(/sunset.svg)", "none")  # No studio-only backdrop in offline files.
    page = page.replace('class="here">历史四模型盲听', 'class="here">架构盲听')
    page = page.replace('<a href="/#archive" class="return"><span data-icon="left"></span>返回音频归档</a>',
                        '<button class="return" id="export" title="导出包含版本名称的 JSON 投票记录">导出投票</button>')
    page = page.replace('<title>模型盲听 · tomorin_sing</title>', f'<title>{html.escape(title)}</title>')
    if 'id="export"' not in page or 'src="/' in page or 'href="/' in page:
        raise ValueError("工作室模板发生变化，无法生成独立盲听页面")
    page = page.replace("</body>", f'<script type="application/json" id="songs">{payload}</script>\n'
                         f'<script>{read("arch_listen.js")}</script>\n</body>')
    output = root / "盲听.html"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False) as f:
        temp = Path(f.name)
        f.write(page)
    try:
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output
