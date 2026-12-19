"""Generate a listening page for sustained low notes, or serve its listed clips locally."""
import argparse
import json
import re
from http.server import ThreadingHTTPServer

import numpy as np
import soundfile as sf

from assets import ROOT
from training import vocal_listen
from training.vocal_catalog import PAGE, _record

HOME = ROOT / "训练素材" / "低音寻声"
PORT = 17872
TITLE = "小灯 · 低音长元音复听"
WAVE_CSS = """
.wave-info{display:flex;flex-wrap:wrap;justify-content:space-between;gap:2px 8px;margin:13px 0 6px;font-size:12px}
#waveLabel{color:#ffd294}#waveTime{color:#d0efe6}
.wave{position:relative;height:66px;overflow:hidden;border-radius:8px;background:#0b292f}
.wave:focus-within{outline:2px solid #e49743;outline-offset:2px}
.wave svg,#waveSeek{position:absolute;inset:0;width:100%;height:100%}
#waveSeek{margin:0;padding:0;border:0;opacity:0;cursor:pointer}
#waveSeek::-webkit-slider-thumb{appearance:none;width:2px;height:48px}
#waveSeek::-moz-range-thumb{width:2px;border:0}
.wave+audio{margin-top:10px}
"""
WAVE_HTML = """
<div class="wave-info"><span id="waveLabel"></span><span id="waveTime"></span></div>
<div class="wave">
  <svg viewBox="0 0 320 66" preserveAspectRatio="none" aria-hidden="true">
    <rect id="waveBand" y="0" height="66" fill="#efa644" fill-opacity=".20" stroke="#ffd294"/>
    <path d="M0 33H320" stroke="#688c88"/>
    <path id="waveBody" stroke="#80d7c5" stroke-width=".82"/>
    <path id="waveLow" stroke="#ffd294" stroke-width=".92"/>
    <path id="waveHead" d="M0 0V66" stroke="white" stroke-width="2"/>
  </svg>
  <input id="waveSeek" type="range" min="0" step=".01" value="0"
    aria-label="波形播放位置（秒）" aria-describedby="waveLabel" title="点击波形定位播放">
</div>
"""
WAVE_JS = """
const slider = $("waveSeek");
function positionWave() {
  if (!current) return;
  const t = Math.max(0, Math.min(current.duration, pending ?? audio.currentTime));
  slider.value = t;
  $("waveTime").textContent = t.toFixed(2) + " / " + current.duration.toFixed(2) + " 秒";
  $("waveHead").setAttribute("transform", "translate(" + (320 * t / current.duration) + " 0)");
}
function drawWave(r) {
  const low = r.spots.find(s => s.label.startsWith("低音")) || r.spots[0];
  const left = low ? 320 * low.start / r.duration : 0;
  const right = low ? 320 * low.end / r.duration : 0;
  const lines = ["", ""];
  r.peaks.forEach((h,i) => {
    const x = i + .5;
    lines[Number(x >= left && x < right)] += "M" + x + " " + (33-h) + "v" + (2*h);
  });
  $("waveBody").setAttribute("d", lines[0]);
  $("waveLow").setAttribute("d", lines[1]);
  $("waveBand").setAttribute("x", left);
  $("waveBand").setAttribute("width", right - left);
  $("waveLabel").textContent = low ? "低音 " + low.start.toFixed(2) + "–" + low.end.toFixed(2)
    + " 秒 · 持续 " + (low.end - low.start).toFixed(2) + " 秒" : "未标注低音区间";
  slider.max = r.duration;
  positionWave();
}
slider.oninput = () => {
  const t = Number(slider.value);
  if (spot && (t < spot.start || t >= spot.end)) setLoop();
  seek(t);
  positionWave();
};
slider.onclick = play;
let waveFrame = 0;
function followWave() {
  cancelAnimationFrame(waveFrame);
  positionWave();
  if (!audio.paused && !audio.ended) waveFrame = requestAnimationFrame(followWave);
}
for (const name of ["playing", "pause", "seeked", "ended"]) audio.addEventListener(name, followWave);
"""

LOW_PAGE = (PAGE.replace("逐段复听 · tomorin_sing", TITLE)
            .replace("tomorin_sing · 发声分类", "tomorin_sing · 低音寻声")
            .replace("<h1>逐段复听</h1>", f"<h1>{TITLE}</h1>")
            .replace("声学候选不等于确认的唱法，时长按片段去重。",
                     "频率为目标低音区间的基频中位数。点击标注可循环聆听元音。")
            .replace('r.hz.toFixed(1) + " Hz"', '"低音中位数 " + r.hz.toFixed(1) + " Hz"')
            .replace("</style>", WAVE_CSS + "</style>")
            .replace('<audio id="audio"', WAVE_HTML + '<audio id="audio"')
            .replace("function details(r) {", WAVE_JS + "\nfunction details(r) {\n  drawWave(r);"))


def _waveform(path):
    """Embed per-bin peak amplitude so the offline page never needs to fetch a WAV."""
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"无有效波形 {path.name}")
    bins = np.arange(len(samples)) * 320 // len(samples)
    peaks = np.zeros(320, dtype="float32")
    np.maximum.at(peaks, bins, np.abs(samples).max(axis=1))
    heights = np.rint(30 * peaks / max(float(peaks.max()), 1e-9))
    return heights.astype(int).tolist(), len(samples) / rate


def bundle(*, offline=False):
    rows = json.loads((HOME / "低音清单.json").read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("低音清单应为片段记录数组")
    items, paths = [], {}
    for i, row in enumerate(rows, 1):
        item = _record(row, i, ROOT, HOME)
        if not re.fullmatch(r"[A-Z][0-9]{3}", item["id"]) or not item["listen"]:
            raise ValueError(f"编号或音频路径异常 {item['id']}")
        path = (ROOT / row["listen"].strip().replace("\\", "/")).resolve(strict=True)
        if not path.is_relative_to(ROOT / "训练素材") or path.suffix.lower() != ".wav" or not path.is_file():
            raise ValueError(f"无效的训练素材 {item['id']}")
        url = f"/audio/{item['id']}.wav"
        if url in paths:
            raise ValueError(f"重复编号 {item['id']}")
        paths[url] = path
        item["peaks"], item["duration"] = _waveform(path)
        if not offline:
            item["listen"] = url
        items.append(item)
    payload = json.dumps(items, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return LOW_PAGE.replace("__RECORDS__", payload).encode("utf8"), paths


def pack():
    html, paths = bundle(offline=True)
    target = HOME / "低音复听.html"
    tmp = target.with_suffix(".html.tmp")
    tmp.write_bytes(html)
    tmp.replace(target)
    print(f"共 {len(paths)} 条记录，已生成 {target}", flush=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("--pack", action="store_true", help="只生成离线复听页面")
    if parser.parse_args(argv).pack:
        return pack()

    html, audio = bundle()
    with ThreadingHTTPServer(("127.0.0.1", PORT), vocal_listen.Player) as server:
        server.html, server.audio = html, audio
        # Player checks Host against its module's port in this dedicated CLI process.
        original_port = vocal_listen.PORT
        try:
            vocal_listen.PORT = PORT
            print(f"http://127.0.0.1:{PORT}/  共 {len(audio)} 段", flush=True)
            server.serve_forever()
        finally:
            vocal_listen.PORT = original_port


if __name__ == "__main__":
    main()
