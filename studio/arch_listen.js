"use strict";
const $ = id => document.getElementById(id);
const letters = "ABCD";
const pad = n => String(n).padStart(2, "0");
const stamp = s => pad(Math.floor(s / 60)) + ":" + pad(Math.floor(s % 60));
const icons = {
  left: "m15 6-6 6 6 6", right: "m9 6 6 6-6 6",
  loop: "M4 11V7h16l-4-4m4 4-4 4M20 13v4H4l4 4m-4-4 4-4",
  restart: "M5 5v14M19 5 9 12l10 7z",
  back: "M9 3 5 7l4 4M5 7h9a7 7 0 1 1-7 10",
  forward: "M15 3l4 4-4 4m4-4h-9a7 7 0 1 0 7 10",
  play: "M6 4v16l14-8z", pause: "M6 4h4v16H6z M14 4h4v16h-4z",
  volume: "M4 9v6h4l5 4V5L8 9zM16 9q3 3 0 6m3-9q6 6 0 12",
  silent: "M4 9v6h4l5 4V5L8 9zM17 10l5 5m0-5-5 5",
  refresh: "M20 3v6h-6M4 21v-6h6M4 10a8 8 0 0 1 15-3M20 14a8 8 0 0 1-15 3",
  list: "M3 6h.1M3 12h.1M3 18h.1M8 6h13M8 12h13M8 18h13",
  heart: "M12 20 4.3 12.4C-2 6 6 0 12 6.7 18 0 26 6 19.7 12.4Z",
  phones: "M3 16v-4a9 9 0 0 1 18 0v4M3 14h4v7H5a2 2 0 0 1-2-2zM21 14h-4v7h2a2 2 0 0 0 2-2z",
  eye: "M2 12Q12-4 22 12 12 28 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  chart: "M5 20v-7m7 7V4m7 16V9", check: "m5 12 4 4 10-10",
  shuffle: "M3 6h3c5 0 7 12 12 12h3l-3-3m3 3-3 3M3 18h3q2 0 4-3M14 9q2-3 4-3h3l-3 3m3-3-3-3",
  close: "M5 5l14 14M19 5 5 19"
};
function icon(el, key) {
  const fill = key === "play" || key === "pause" ? "currentColor" : "none";
  el.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" fill="' + fill + '"><path d="' + icons[key] + '"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(el => icon(el, el.dataset.icon));
const songs = JSON.parse($("songs").textContent);
const prefix = "tomori.arch.v1.";
const ns = key => prefix + key;
function stored(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem(ns(key)));
    localStorage.setItem(ns(key), JSON.stringify(value));
  } catch {
    $("volatile").hidden = false;
  }
}
function shuffle(song) {
  const order = Object.keys(song.tracks);
  for (let i = 3; i > 0; i--) {
    const j = Math.floor(Math.random() * (i+1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  if (song.session?.order.join() === order.join()) order.push(order.shift());
  song.session = {order, vote:null, open:false};
  stored(song.id, song.session);
}
for (const s of songs) {
  const state = stored(s.id);
  if (Array.isArray(state?.order) && state.order.length === 4 && new Set(state.order).size === 4
      && state.order.every(id => typeof id === "string" && Object.hasOwn(s.tracks,id))
      && [null,"tie",0,1,2,3].includes(state.vote) && typeof state.open === "boolean"
      && (!state.open || state.vote !== null)) s.session = state;
  else shuffle(s);
}
const voted = s => s.session.vote !== null;
const nameOf = (s,i) => s.tracks[s.session.order[i]].name;
function el(tag, cls, text = "") {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
let song, selected, ready, playing, loop = true, tracks = [], run = 0, frame, fade, timer;
const tabs = Array.from(letters, (letter, i) => {
  const tab = el("button","take");
  const pin = el("span","pin");
  icon(pin, "heart");
  tab.append(el("strong","",letter), el("small",""), pin);
  tab.title = "试听 " + letter + " · " + (i+1);
  tab.onclick = () => switchTo(i);
  $("takes").append(tab);
  return tab;
});
function queue() {
  const filter = $("search").value.trim().toLowerCase();
  let count = 0;
  const choices = songs.map((s,i) => {
    const row = el("button","row");
    row.hidden = !(s.title + " " + (s.artist || "")).toLowerCase().includes(filter);
    if (!row.hidden) count++;
    row.setAttribute("aria-current", String(s === song));
    const status = el("span","flag");
    if (voted(s)) icon(status, s.session.open ? "eye" : "check");
    row.title = !voted(s) ? "未选择" : s.session.open ? "已揭晓" : "已选择";
    row.append(el("span","num",pad(i+1)), el("span","name",s.title), el("span","singer",s.artist || ""), status);
    row.onclick = () => { if (s !== song) load(s); };
    return row;
  });
  const done = songs.filter(voted).length;
  const top = $("queue").scrollTop;
  $("queue").replaceChildren(...choices);
  $("queue").scrollTop = top;
  $("progress").max = songs.length;
  $("progress").value = done;
  $("progressLabel").textContent = "已选 " + done + " / " + songs.length + " 首";
  $("count").textContent = count + " 首";
  $("pending").textContent = !count ? "没有匹配的歌曲" :
    $("volatile").hidden ? "投票保存在当前浏览器" : "离开前请先导出投票";
  $("export").disabled = !done;
  $("next").disabled = $("previous").disabled = songs.length < 2;
  $("skip").hidden = !songs.some(s => s !== song && !voted(s));
}
function step(dir, skip = false) {
  const i = songs.indexOf(song);
  for (let j = 1; j < songs.length; j++) {
    const next = songs[(i + dir*j + songs.length) % songs.length];
    if (!skip || !voted(next)) {
      $("search").value = "";
      load(next);
      break;
    }
  }
}
function ui() {
  const {vote, open} = song.session;
  $("load").hidden = ready;
  for (const id of ["play","position","back","forward","restart","prefer","tie"]) $(id).disabled = !ready;
  tabs.forEach((tab,i) => {
    tab.disabled = !ready;
    tab.setAttribute("aria-pressed", String(i === selected));
    tab.querySelector(".pin").hidden = vote !== i;
    const label = tab.querySelector("small");
    label.hidden = !open;
    label.textContent = open ? nameOf(song,i) : "";
  });
  const letter = letters[selected];
  $("now").textContent = "试听 " + letter + " · " + (open ? nameOf(song,selected) : "同步切换");
  $("choice").textContent = vote === null ? "哪一版听起来更自然？" : vote === "tie"
    ? "这首听不出差别" : "你选择了 " + letters[vote] + (open ? " · " + nameOf(song,vote) : "");
  $("guide").textContent = open ? "已揭晓。重新盲听会清除本曲的选择并打乱顺序。"
    : vote === null ? "每首歌的四个版本独立打乱。点 A–D 切换同一乐句。"
    : "揭晓前可改选，再点一次可撤销。也可以继续盲听下一首。";
  $("preferText").textContent = (vote === selected ? "已选 " : "更喜欢 ") + letter;
  $("prefer").setAttribute("aria-pressed", String(vote === selected));
  $("tie").setAttribute("aria-pressed", String(vote === "tie"));
  $("show").disabled = vote === null || !ready;
  $("prefer").hidden = $("tie").hidden = $("show").hidden = open;
  $("again").hidden = $("results").hidden = !open;
}
const wave = $("wave");
const position = () => tracks[selected]?.currentTime || 0;
function draw() {
  const t = position(), width = wave.clientWidth, height = wave.clientHeight;
  $("elapsed").textContent = stamp(t);
  $("position").value = t;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  if (wave.width !== Math.round(width*scale) || wave.height !== Math.round(height*scale)) {
    wave.width = Math.round(width*scale);
    wave.height = Math.round(height*scale);
  }
  const brush = wave.getContext("2d");
  brush.setTransform(scale,0,0,scale,0,0);
  brush.clearRect(0,0,width,height);
  const cursor = width*t/song.seconds, bars = Math.ceil(width/4);
  for (let i=0; i<bars; i++) {
    const h = Math.max(2, (height-4)*song.peaks[Math.floor(i*song.peaks.length/bars)]/100);
    brush.fillStyle = i*4 < cursor ? "#86eed0" : "#56828b";
    brush.fillRect(i*4,(height-h)/2,2.8,h);
  }
  brush.fillStyle = "#e7fffa";
  brush.fillRect(cursor,0,2,height);
}
// file:// has no fetchable audio origin. Keep four native players rolling and
// bring only muted followers back to the audible clock if their clocks diverge.
function tick() {
  if (!playing) return;
  const t = position();
  for (const a of tracks) {
    if (a !== tracks[selected] && a.volume === 0 && !a.seeking && !tracks[selected].seeking
        && Math.abs(a.currentTime - t) > .035) a.currentTime = t;
  }
  draw();
  frame = requestAnimationFrame(tick);
}
function levels(smooth = false) {
  cancelAnimationFrame(fade);
  const v = Number($("volume").value)/100;
  const old = tracks.map(a => a.volume);
  const start = performance.now();
  function move(now) {
    const x = smooth ? Math.min(1, Math.max(0, (now-start)/36)) : 1;
    tracks.forEach((a,i) => { a.volume = old[i]*(1-x) + (i === selected ? v*x : 0); });
    if (x < 1) fade = requestAnimationFrame(move);
  }
  move(start);
  icon($("mute"), v ? "volume" : "silent");
  $("mute").title = v ? "静音" : "取消静音";
  $("mute").setAttribute("aria-label",$("mute").title);
  $("volume").style.setProperty("--pct", v*100+"%");
}
function transport(on) {
  playing = on;
  icon($("play"), on ? "pause" : "play");
  $("play").title = on ? "暂停 空格" : "播放 空格";
  $("play").setAttribute("aria-label", on ? "暂停" : "播放");
}
function pause() {
  run++;
  cancelAnimationFrame(frame);
  cancelAnimationFrame(fade);
  tracks.forEach(a => a.pause());
  transport(false);
}
function seek(t) {
  if (!ready) return;
  for (const a of tracks) a.currentTime = Math.min(song.seconds, Math.max(0,t));
  draw();
}
function fail(message) {
  clearTimeout(timer);
  pause();
  ready = false;
  $("message").textContent = message;
  $("retry").hidden = false;
  ui();
}
async function play() {
  if (!ready || playing) return;
  const token = ++run;
  seek(position() >= song.seconds-.01 ? 0 : position());
  levels();
  transport(true);
  try {
    await Promise.all(tracks.map(a => a.play()));
    if (token === run) tick();
  } catch {
    if (token === run) fail("播放失败，请确认浏览器允许播放本地音频。");
  }
}
function switchTo(i) {
  if (!ready) return;
  const t = position();
  selected = i;
  if (Math.abs(position()-t) > .012 || !playing) tracks[i].currentTime = t;
  if (playing) levels(true);
  else play();
  ui();
}
function load(s) {
  clearTimeout(timer);
  pause();
  for (const a of tracks) {
    a.onended = a.oncanplay = a.onerror = null;
    a.removeAttribute("src");
    a.load();
  }
  song = s;
  stored("last",s.id);
  selected = Number.isInteger(s.session.vote) ? s.session.vote : 0;
  ready = false;
  $("song").textContent = s.title;
  $("meta").textContent = [s.artist, Number.isFinite(s.start) ? "原曲 " + stamp(s.start) + " 起" : "",
    "+5 半音", "离线盲听"].filter(Boolean).join(" · ");
  $("focus").textContent = s.focus || "留意字头和换气是否自然、长音是否连贯。";
  $("position").max = s.seconds;
  $("length").textContent = stamp(Math.round(s.seconds));
  $("message").textContent = "正在准备四个版本…";
  $("retry").hidden = true;
  tracks = s.session.order.map(() => new Audio());
  const current = tracks;
  timer = setTimeout(() => { if (current === tracks && !ready) fail("音频加载超时，请重试。"); }, 20000);
  tracks.forEach((a,i) => {
    a.preload = "auto";
    a.loop = loop;
    a.oncanplay = () => {
      if (current !== tracks || ready || !tracks.every(b => b.readyState >= 3)) return;
      clearTimeout(timer);
      if (tracks.some(b => !Number.isFinite(b.duration) || Math.abs(b.duration-s.seconds) > .02))
        return fail("音频长度与页面不符，请检查原文件。");
      ready = true;
      ui();
    };
    a.onerror = () => { if (current === tracks) fail("无法读取音频，请保留盲听页和配套 WAV 文件的相对位置。"); };
    a.onended = () => { if (current === tracks && !loop && i === selected) { pause(); seek(0); } };
    a.src = s.tracks[s.session.order[i]].src;
    a.load();
  });
  levels();
  queue();
  ui();
  draw();
  // Keep the active row visible without scrolling the whole page on narrow screens.
  const shelf = $("queue"), row = shelf.querySelector('[aria-current="true"]');
  if (row) {
    const item = row.getBoundingClientRect(), area = shelf.getBoundingClientRect();
    if (item.top < area.top) shelf.scrollTop += item.top - area.top;
    if (item.bottom > area.bottom) shelf.scrollTop += item.bottom - area.bottom;
  }
}
function choose(value) {
  if (!ready || song.session.open) return;
  song.session.vote = song.session.vote === value ? null : value;
  stored(song.id, song.session);
  ui();
  queue();
}
function reveal(s) {
  if (!voted(s)) return;
  s.session.open = true;
  stored(s.id, s.session);
}
function stats() {
  const open = songs.filter(s => s.session.open);
  const pending = songs.filter(s => voted(s) && !s.session.open).length;
  const scores = new Map();
  for (const s of open) {
    for (const {name} of Object.values(s.tracks)) if (!scores.has(name)) scores.set(name,0);
    const pick = s.session.vote === "tie" ? "听不出差别" : nameOf(s,s.session.vote);
    scores.set(pick, (scores.get(pick) || 0)+1);
  }
  $("dialogTitle").textContent = "架构盲听 · 偏好统计";
  $("description").textContent = "统计已揭晓的 " + open.length + " 首。还有 " + pending + " 首已选未揭晓。";
  $("bars").replaceChildren();
  for (const [label,count] of [...scores].sort((a,b) => b[1]-a[1])) {
    const bar = el("progress","");
    bar.max = open.length;
    bar.value = count;
    bar.setAttribute("aria-label",label);
    const row = el("div","");
    row.append(el("b","",label),el("span","",count+" 首"),bar);
    $("bars").append(row);
  }
  $("showAll").hidden = !pending;
  $("showAll").textContent = "揭晓其余已选的 " + pending + " 首";
  if (!$("dialog").open) $("dialog").showModal();
}
$("export").onclick = () => {
  const rows = songs.filter(voted).map(s => ({
    title:s.title, id:s.id, revealed:s.session.open,
    choice:s.session.vote === "tie" ? "tie" : letters[s.session.vote],
    version:s.session.vote === "tie" ? null : nameOf(s, s.session.vote),
    order:s.session.order.map((_,i) => nameOf(s,i))
  }));
  const link = el("a","");
  link.download = "架构盲听-投票.json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)], {type:"application/json"}));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
$("showAll").onclick = () => { songs.forEach(reveal); ui(); queue(); stats(); };
$("cancel").onclick = $("close").onclick = () => $("dialog").close();
$("results").onclick = $("stats").onclick = stats;
$("prefer").onclick = () => choose(selected);
$("tie").onclick = () => choose("tie");
$("show").onclick = () => { reveal(song); ui(); queue(); };
$("again").onclick = () => {
  if (confirm("清除本曲的选择并重新打乱版本？")) { shuffle(song); load(song); }
};
$("play").onclick = () => playing ? pause() : play();
$("retry").onclick = () => load(song);
$("previous").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("skip").onclick = () => step(1,true);
$("position").oninput = e => seek(Number(e.target.value));
$("back").onclick = () => seek(position()-3);
$("forward").onclick = () => seek(position()+3);
$("restart").onclick = () => seek(0);
$("loop").onclick = () => {
  loop = !loop;
  tracks.forEach(a => a.loop = loop);
  $("loop").setAttribute("aria-pressed",String(loop));
};
let lastVolume = 72;
$("volume").oninput = () => { lastVolume = Number($("volume").value) || lastVolume; levels(); };
$("mute").onclick = () => { $("volume").value = Number($("volume").value) ? 0 : lastVolume; levels(); };
$("refresh").onclick = () => location.reload();
$("search").oninput = queue;
$("search").onkeydown = e => {
  if (e.key === "Enter" && !e.isComposing) {
    $("search").blur();
    $("queue").querySelector("button:not([hidden])")?.click();
  }
};
document.addEventListener("keydown", e => {
  if ($("dialog").open || e.ctrlKey || e.altKey || e.metaKey || e.isComposing || e.target === $("search")) return;
  if (e.target instanceof HTMLInputElement && e.key.startsWith("Arrow")) return;
  const id = {" ":"play",ArrowLeft:"back",ArrowRight:"forward",ArrowUp:"previous",ArrowDown:"next",l:"loop"}[e.key];
  if (!id && !/^[1-4]$/.test(e.key)) return;
  e.preventDefault();
  if (!e.repeat) (id ? $(id) : tabs[Number(e.key)-1]).click();
});
window.addEventListener("pagehide",pause);
$("workspace").hidden = false;
$("waiting").hidden = true;
const last = stored("last");
load(songs.find(s => s.id === last) || songs.find(s => !voted(s)) || songs[0]);
new ResizeObserver(draw).observe(wave);

