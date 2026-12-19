"""Pack the archived 16 s onset ablations into one offline, synchronized player."""
import base64
import io
import json

import numpy as np
import soundfile as sf

from assets import ROOT
from cover import audio


OUT = ROOT / "训练记录" / "架构06-咬字与声源" / "搁浅消融"
GUIDE = ROOT / "训练记录" / "饱满度实验" / "work" / "3" / "dry.wav"
PAGE = ROOT / "输出" / "搁浅字头消融.html"
SR = audio.SR
SECONDS = 16
SONG_START = 202
PEAKS = ((469, "开", "听送气的长短"), (878, "记", "听擦音接入元音"), (1511, "很", "听高频是否刺耳"))
TRACKS = {
    "D": ("D · 重训＋保护", "八首对照中的 D。独立重训，开启字头检索保护和局部高频保护。"),
    "next": ("架构 06 · 预览", "冻结八首对照的重训权重，验证新结构的推理效果。尚未独立重训。"),
    "C": ("C · 仅重训", "与 D 共用重训权重，关闭字头检索保护和局部高频保护。"),
    "guide": ("原导唱", "原曲分离、去混响后的主唱。保留原调，用于核对辅音和起声时间。"),
    "no_index": ("关闭检索", "不混入音色索引的近邻特征，字头检索保护也随之停用。"),
    "no_latent": ("关闭隐变量采样", "生成时只取编码器预测的均值，保留声源噪声。"),
    "no_exc_noise": ("关闭激励噪声", "移除声源中的噪声激励，保留隐变量采样。注意清辅音是否受损。"),
    "no_both_noise": ("关闭两路随机噪声", "同时关闭隐变量采样和激励噪声。"),
    "no_source": ("关闭新增声源", "关闭新增的气声激励和分音区谐波调整，保留原有声源。"),
    "no_phrase": ("关闭乐句表达", "关闭乐句力度和颤音调整，恢复原有的导唱响度跟随比例。"),
    "original_key": ("取消升调", "使用原始基频转换，其他推理设置与 D 一致。注意移调对音区的影响。"),
    "no_partials": ("旁路谐波增益", "跳过解码后对各次谐波和剩余频带的增益调整。"),
    "no_gaps": ("关闭谐波间降噪", "跳过 3 号谐波间降噪，保留谐波增益调整。"),
    "delay_period": ("推迟周期起声", "仅对第二、三处将基频置零 30 和 20 毫秒，观察擦音转入元音的变化。"),
}
OPTIONAL = {"next", "no_both_noise"}


def load(folder=OUT, guide=GUIDE):
    tracks = {}
    for key in TRACKS:
        path = guide if key == "guide" else folder / (key + ".wav")
        if key in OPTIONAL and not path.exists():
            continue
        x, sr = sf.read(path, dtype="float32")
        if key == "guide":
            if x.shape != (24 * SR, 2):
                raise ValueError("原导唱应为含前后各 4 秒余量的双声道音频")
            x = x[4*SR:20*SR].mean(1)
        if sr != SR or x.shape != (SECONDS * SR,) or not np.isfinite(x).all():
            raise ValueError(f"{key} 需要 16 秒、44.1 kHz、单声道有限音频")
        tracks[key] = x
    return tracks


def encode(tracks):
    """Use a single gain per take. Check the actual 24-bit data embedded in the page."""
    waves = {}
    fade = np.sin(np.linspace(0, np.pi / 2, round(.02 * SR))) ** 2
    for key, x in tracks.items():
        y = x.copy()
        y[:len(fade)] *= fade
        y[-len(fade):] *= fade[::-1]
        level = audio.loudness(y)
        if not np.isfinite(level):
            raise ValueError(f"{key} 无有效响度")
        waves[key] = y * np.float32(audio.gain(-16 - level))
    trim = min(0., -1.5 - max(float(audio.true_peak(x)) for x in waves.values()))
    meta, streams = [], {}
    for key, x in waves.items():
        stream = io.BytesIO()
        fmt = dict(format="RAW", subtype="PCM_24", endian="LITTLE")
        sf.write(stream, x * np.float32(audio.gain(trim)), SR, **fmt)
        stream.seek(0)
        pcm, _ = sf.read(stream, samplerate=SR, channels=1, dtype="float32", **fmt)
        level, peak = audio.loudness(pcm), float(audio.true_peak(pcm))
        if (pcm.shape != x.shape or not np.isfinite([level, peak]).all()
                or peak > -1.2 or abs(level - (-16 + trim)) > .025):
            raise ValueError(f"{key} 等响或真峰值校验失败")
        name, detail = TRACKS[key]
        meta.append(dict(key=key, name=name, detail=detail, lufs=level, dbtp=peak,
                         pitch=0 if key in ("guide", "original_key") else 5))
        streams[key] = base64.b64encode(stream.getvalue()).decode("ascii")
    if np.ptp([r["lufs"] for r in meta]) > .025:
        raise ValueError("整段响度极差超出 0.025 LU")
    return meta, streams


def document(meta, streams):
    points = [dict(at=j/100, start=min(j-100, 100*(SECONDS-2))/100, word=word, tip=tip)
              for j, word, tip in PEAKS]
    manifest = dict(sr=SR, seconds=SECONDS, origin=SONG_START, points=points, tracks=meta)
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    payload = "".join(f'<script type="application/octet-stream" id="pcm-{k}">{v}</script>\n'
                      for k, v in streams.items())
    return HTML + '<script type="application/json" id="manifest">' + data + "</script>\n" + payload + (
        "<script>" + PLAYER + "</script></body></html>\n")


def pack():
    meta, streams = encode(load())
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PAGE.with_suffix(".html.part")
    tmp.write_text(document(meta, streams), encoding="utf8")
    tmp.replace(PAGE)
    print(PAGE, len(meta), "tracks", round(meta[0]["lufs"], 3), "LUFS",
          round(max(row["dbtp"] for row in meta), 3), "dBTP")


HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>搁浅 · 小灯字头消融试听</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f3ef;color:#172f33;font:15px/1.55 "Microsoft YaHei",sans-serif}
main{width:min(960px,94%);margin:30px auto}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-weight:650;font-size:30px;letter-spacing:.02em}
h2{font-size:17px;margin:22px 0 9px}
small,.muted{color:#546d70;font-size:13px}
button,input{font:inherit;cursor:pointer;accent-color:#f0b96a}
button{border:1px solid #cdd9d7;background:#fff;color:inherit;padding:11px 14px;border-radius:11px}
button:hover{border-color:#0b8078}button:focus-visible,input:focus-visible{outline:3px solid #d48924}
button[aria-pressed=true]{background:#d5eee7;color:#064c48;border-color:#087e71}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:9px}
.grid button{text-align:left;font-weight:600;overflow-wrap:anywhere}
.grid small{display:block;font-weight:400}
#cues{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin:18px 0 10px}
#cues strong{font-size:23px;margin-right:9px}
article{background:#133b3e;color:#f9faf4;border-radius:16px;padding:20px}
article small,article p{color:#c2deda}article p{min-height:25px;font-size:14px}
article button{background:transparent;border-color:#79a5a3;padding:8px 15px}
#play{background:#ffcf86;border-color:#ffcf86;color:#172f33;font-weight:700;min-width:84px}
#title{font-size:19px}#timeline{position:relative;height:86px;margin:12px 0 4px;background:#0d3034;border-radius:8px;overflow:hidden}
#wave,#seek{position:absolute;inset:0;width:100%;height:100%;margin:0}
#seek{opacity:0}#timeline:focus-within{outline:2px solid #ffcf86}
#markers i,#head{position:absolute;width:2px;top:0;bottom:0;background:#ffc46e}
#head{background:white;box-shadow:0 0 7px #fff}
#clock,#timing,#stats{font-variant-numeric:tabular-nums}
#clock{color:#ffcf86}#controls{margin-top:15px}
#volume{width:100px;vertical-align:middle}
.help{margin-top:16px;padding-top:14px;border-top:1px solid #cedad8;font-size:13px}
#error{color:#ffd094}#error:empty{display:none}
@media(max-width:630px){
main{margin:15px auto}.grid{grid-template-columns:repeat(2,1fr)}
.grid button{font-size:14px;padding:10px}#cues button{padding:8px 6px;text-align:center}
#cues strong{display:block;margin:0}#cues small{font-size:11px}
h1{font-size:24px}article{padding:14px}.row{gap:8px}#title{font-size:17px}
#volume{width:82px}#controls button{padding:7px 11px}}
</style></head><body><main>
<header><div><small>tomorin_sing　/　干声对照</small><h1>搁浅 · 字头消融</h1></div>
<small id="stats"></small></header>
<nav id="cues" class="grid" aria-label="选择两秒循环"></nav>
<article>
<div class="row"><strong id="title" aria-live="polite"></strong><small id="timing"></small></div>
<p id="detail"></p>
<div id="timeline">
<svg id="wave" viewBox="0 0 600 100" preserveAspectRatio="none" aria-hidden="true">
<path id="shape" stroke="#87d7c7" stroke-width=".8" fill="none"/></svg>
<span id="markers"></span><span id="head"></span>
<input id="seek" type="range" min="0" max="2" step=".01" value="0" aria-label="试听位置">
</div>
<div class="row"><small id="clock"></small><small id="range"></small></div>
<div id="controls" class="row"><div>
<button id="play">播放</button> <button id="repeat" aria-pressed="true">两秒循环</button>
<button id="again">重听</button></div>
<label><small>音量</small> <input id="volume" type="range" min="0" max="1" step=".01" value=".8"></label>
</div><p role="alert" id="error"></p>
</article>
<h2>主要对照</h2>
<div class="grid" id="main"></div>
<h2>逐项消融 <small>　以 D 为参照，在同一进度切换</small></h2>
<div class="grid" id="options"></div>
<div class="help muted">
<p>金线标出 D 的高频峰，时间从 16 秒选段起算。三处原唱都有真实辅音，听字头是否清楚、元音是否接得自然。</p>
<p id="shortcuts"></p>
</div></main>
"""


PLAYER = r"""
const $ = id => document.getElementById(id);
const data = JSON.parse($("manifest").textContent);
const {sr, seconds, origin, points, tracks} = data;
const buttons = {}, cues = [], samples = {};
let audio, master, group, cue = 0, selected = "D", loop = true, position = 0, seeking = false;
const start = () => loop ? points[cue].start : 0;
const length = () => loop ? 2 : seconds;
const song = t => Math.floor((origin+t)/60) + ":" + ((origin+t)%60).toFixed(2).padStart(5,"0");

function unpack(key){
  if(samples[key]) return samples[key];
  // Raw signed little-endian 24-bit PCM. All tracks retain the same sample grid.
  const raw = atob($("pcm-"+key).textContent);
  if(raw.length !== sr*seconds*3) throw Error("内嵌音轨长度异常");
  const x = new Float32Array(sr*seconds);
  for(let i=0,j=0; i<x.length; i++,j+=3){
    x[i] = ((raw.charCodeAt(j)<<8)|(raw.charCodeAt(j+1)<<16)|(raw.charCodeAt(j+2)<<24))/2147483648;
  }
  samples[key] = x;
  return x;
}

function init(){
  if(audio) return;
  audio = new AudioContext();
  master = audio.createGain();
  master.gain.value = +$("volume").value;
  master.connect(audio.destination);
}

function elapsed(){
  if(!group) return position;
  const t = position + Math.max(0, audio.currentTime-group.at);
  return loop ? t%length() : Math.min(length(), t);
}

function fade(param, value, at){
  if(param.cancelAndHoldAtTime) param.cancelAndHoldAtTime(at);
  else {
    const current = param.value;
    param.cancelScheduledValues(at);
    param.setValueAtTime(current,at);
  }
  param.linearRampToValueAtTime(value,at+.008);
}

function pause(){
  if(!group) return;
  position = elapsed();
  const now = audio.currentTime;
  fade(group.bus.gain,0,now);
  for(const node of group.sources) node.stop(now+.009);
  group = null;
  $("play").textContent = "播放";
}

function startAudio(offset){
  pause();
  try {
    init();
    audio.resume().catch(() => {pause(); $("error").textContent="请允许此页面播放声音后再试。";});
    position = offset>=length() ? 0 : Math.max(0,offset);
    const bus = audio.createGain(), gains = {}, sources = [];
    bus.connect(master);
    const first = Math.round(start()*sr), count = length()*sr;
    for(const {key} of tracks){
      const source = audio.createBufferSource(), gain = audio.createGain();
      const buf = audio.createBuffer(1,count,sr), clip = buf.getChannelData(0);
      clip.set(unpack(key).subarray(first,first+count));
      // Tiny symmetric edge fades avoid a splice click on every two-second repeat.
      if(loop){
        const width = Math.round(.008*sr);
        for(let i=0;i<width;i++){
          const f = 0.5-0.5*Math.cos(Math.PI*i/width);
          clip[i] *= f;
          clip[count-i-1] *= f;
        }
      }
      source.buffer = buf;
      source.loop = loop;
      source.connect(gain);
      gain.gain.value = key === selected ? 1 : 0;
      gain.connect(bus);
      gains[key] = gain.gain;
      sources.push(source);
    }
    // Start every take on one audio-clock tick. Switching only adjusts gains.
    const at = audio.currentTime+.025;
    group = {at,bus,gains,sources};
    bus.gain.setValueAtTime(0,at);
    bus.gain.linearRampToValueAtTime(1,at+.008);
    sources[0].onended = () => {
      if(group?.sources === sources){
        group = null;
        position = 0;
        $("play").textContent = "播放";
        update();
      }
    };
    for(const source of sources) source.start(at,position);
    $("play").textContent = "暂停";
    $("error").textContent = "";
    show();
  } catch(err){
    $("error").textContent = "播放失败。请使用支持 Web Audio 的浏览器重新打开。";
    console.error(err);
  }
}

function select(key){
  if(!buttons[key] || key===selected) return;
  if(group){
    const now = audio.currentTime;
    fade(group.gains[selected],0,now);
    fade(group.gains[key],1,now);
  }
  selected = key;
  show();
}

function choose(i){
  pause();
  cue = i;
  loop = true;
  startAudio(0);
}

function update(){
  if(seeking) return;
  const t = elapsed();
  $("seek").value = t;
  paint(t);
}

function paint(t){
  const absolute = start()+t;
  $("head").style.left = (100*t/length())+"%";
  $("clock").textContent = absolute.toFixed(2)+" s　·　原曲 "+song(absolute);
}

function show(){
  const track = tracks.find(t => t.key === selected);
  $("title").textContent = track.name + (track.pitch ? "　+5 半音" : "　原调");
  $("detail").textContent = track.detail;
  $("range").textContent = start().toFixed(2)+" – "+(start()+length()).toFixed(2)+" s";
  $("timing").textContent = loop ? "循环听「"+points[cue].word+"」" : "完整选段";
  $("repeat").setAttribute("aria-pressed",String(loop));
  $("repeat").textContent = loop ? "切到整段" : "两秒循环";
  $("seek").max = length();
  cues.forEach((el,i)=>el.setAttribute("aria-pressed",String(loop && i===cue)));
  for(const {key} of tracks) buttons[key].setAttribute("aria-pressed",String(selected===key));
  const markers = $("markers");
  markers.replaceChildren();
  for(const point of points){
    const x = (point.at-start())/length();
    if(x<0 || x>1) continue;
    const line = document.createElement("i");
    line.style.left = (100*x)+"%";
    markers.append(line);
  }
  const wave = unpack(selected);
  const first = Math.round(start()*sr), step = sr*length()/600;
  let path = "";
  for(let i=0;i<600;i++){
    let peak = .01;
    const end = first+Math.round((i+1)*step);
    for(let j=first+Math.round(i*step);j<end;j++) peak = Math.max(peak,Math.abs(wave[j]));
    const h = Math.round(49*Math.sqrt(peak));
    path += "M"+i+" "+(50-h)+"v"+(2*h);
  }
  $("shape").setAttribute("d",path);
  update();
}

points.forEach(({at,word,tip},i)=>{
  const b = document.createElement("button");
  b.innerHTML = "<strong>"+word+"</strong>"+at.toFixed(2)+" s<small>原曲 "+song(at)+"</small><small>"+tip+"</small>";
  b.onclick = () => choose(i);
  $("cues").append(b);
  cues.push(b);
});
for(const {key,name,pitch,detail} of tracks){
  const b = document.createElement("button");
  b.textContent = name;
  b.title = detail;
  const label = document.createElement("small");
  label.textContent = (pitch ? "+5 半音" : "原调")+" · "+key;
  b.append(label);
  b.onclick = () => select(key);
  $(["D","C","guide","next"].includes(key) ? "main" : "options").append(b);
  buttons[key] = b;
}
$("stats").textContent = "整段等响 "+tracks[0].lufs.toFixed(1)+" LUFS　·　最高真峰值 "+
  Math.max(...tracks.map(t=>t.dbtp)).toFixed(1)+" dBTP";
$("shortcuts").textContent = "空格播放或暂停，1 / 2 / 3 选择字头，D 回到重训保护版，G 听原导唱"+
  (buttons.next ? "，N 听架构 06 预览。" : "。");
$("play").onclick = () => group ? pause() : startAudio(position);
$("again").onclick = () => startAudio(0);
$("repeat").onclick = () => {
  const wasPlaying = !!group, absolute = start()+elapsed();
  pause();
  loop = !loop;
  position = absolute-start();
  if(position<0 || position>=length()) position = 0;
  if(wasPlaying) startAudio(position);
  else show();
};
$("volume").oninput = () => {if(master) fade(master.gain,+$("volume").value,audio.currentTime);};
$("seek").oninput = () => {seeking=true; paint(+$("seek").value);};
$("seek").onchange = () => {
  const wasPlaying = !!group;
  pause();
  seeking = false;
  position = +$("seek").value;
  if(wasPlaying) startAudio(position);
  else update();
};
document.addEventListener("keydown",e=>{
  if(e.altKey || e.metaKey || e.ctrlKey || e.repeat) return;
  const key = e.key.toLowerCase();
  if(key===" ") {e.preventDefault(); $("play").click();}
  else if(["1","2","3"].includes(key)) choose(Number(key)-1);
  else if(key==="d") select("D");
  else if(key==="g") select("guide");
  else if(key==="n") select("next");
});
show();
function tick(){ if(group) update(); requestAnimationFrame(tick); }
tick();
"""


if __name__ == "__main__":
    pack()
