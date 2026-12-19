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
function element(tag, cls, text) {
  const el = document.createElement(tag);
  el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}
let noticeTimer;
function notify(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 3600);
}

// Save the order along with each vote. A different clip or quartet needs a fresh comparison.
const planned = Number($("progress").max);
const rounds = {
  retrain5: {title:"本轮", namespace:"tomori.retrain5.v1.", reveal:"/api/reveal-retrain5"},
  models5: {title:"上轮", namespace:"tomori.models5.v1.", reveal:"/api/reveal-models5"},
  arch1: {title:"架构一", topic:"音高与能量", namespace:"tomori.arch1.v1.", reveal:"/api/reveal-arch1"},
  arch2: {title:"架构二", topic:"分层、检索与声源", namespace:"tomori.arch2.v1.", reveal:"/api/reveal-arch2"}
};
let round, initialSong = new URLSearchParams(location.search).get("song");
for (const [name, item] of Object.entries(rounds)) {
  item.sessions = new Map();
  item.button = $(name);
  item.button.onclick = () => {
    if (item === round || !item.available) return;
    display(item);
    const url = new URL(location.href);
    url.searchParams.set("set", name);
    url.searchParams.delete("song");
    history.replaceState(null, "", url);
  };
}
function saved(key, value) {
  try {
    if (value !== undefined) localStorage.setItem(round.namespace + key, JSON.stringify(value));
    else return JSON.parse(localStorage.getItem(round.namespace + key));
  } catch {
    $("volatile").hidden = false;
  }
}
function shuffle(ids) {
  const order = ids.slice();
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return {order, vote: null, open: false};
}
function quartet({tracks}) {
  return tracks.length === 4 && new Set(tracks.map(t => t.id)).size === 4;
}
function normalize(row, index) {
  const ids = row.tracks.map(t => t.id).sort();
  const key = JSON.stringify([row.artist, row.title, row.start, row.pitch, ids]);
  const song = {...row, index, key};
  if (!quartet(row)) return song;
  let session = round.sessions.get(key) || saved(key);
  if (!Array.isArray(session?.order) || JSON.stringify(session.order.slice().sort()) !== JSON.stringify(ids)
      || ![null, 0, 1, 2, 3, "tie"].includes(session.vote) || (session.open && session.vote === null)
      || (session.open && ids.some(id => !session.labels?.[id]))) {
    session = shuffle(ids);
    saved(key, session);
  }
  round.sessions.set(key, session);
  return {...song, session};
}
let songs = [], active = null, selected = 0;
const ready = () => songs.filter(d => d.session);
const voted = d => d.session && d.session.vote !== null;
const versions = (song = active) => song.session.order.map(id => ({id, label:song.session.labels?.[id]}));
function matchingSongs() {
  const query = $("search").value.toLowerCase().trim();
  if (!query) return songs;
  const terms = query.split(/\s+/);
  return songs.filter(d => {
    const text = (d.title + " " + d.artist).toLowerCase();
    return terms.every(term => text.includes(term));
  });
}

function list() {
  const available = ready().length, count = songs.filter(voted).length;
  const total = Math.max(planned, songs.length);
  const matches = matchingSongs(), pool = matches.filter(d => d.session && d !== active);
  $("count").textContent = matches === songs ? available + " 首可听" : "找到 " + matches.length + " 首";
  $("progressLabel").textContent = "已选 " + count + " / " + total + " 首";
  $("progress").max = total;
  $("progress").value = count;
  $("pending").textContent = available < planned || available < songs.length
    ? "新曲目就绪后会自动刷新" : "选择仅保存在当前浏览器";
  $("next").disabled = $("previous").disabled = !pool.length;
  $("skip").hidden = !pool.some(d => !voted(d));
  const queue = $("queue"), oldTop = queue.scrollTop;
  const focusedIndex = [...queue.children].indexOf(document.activeElement);
  const rows = matches.map(d => {
    const button = element("button", "row");
    button.disabled = !d.session;
    button.setAttribute("aria-current", String(d === active));
    const flag = element("span", "flag");
    let state = "未选择";
    if (!d.session) {
      state = "等待音频就绪";
      flag.textContent = d.tracks.length + "/4";
    } else if (voted(d)) {
      state = d.session.open ? "已揭晓" : "已选择";
      icon(flag, d.session.open ? "eye" : "check");
    }
    button.title = state;
    button.setAttribute("aria-label", d.title + "，" + d.artist + "，" + state);
    button.append(element("span", "num", pad(d.index + 1)), element("span", "name", d.title),
                  element("span", "singer", d.artist), flag);
    button.onclick = () => {
      if (active !== d) selectSong(d);
      if (matchMedia("(max-width:850px)").matches) $("workspace").scrollIntoView({block:"start"});
    };
    return button;
  });
  if (!rows.length) rows.push(element("p", "empty", songs.length ? "没有匹配的歌名或歌手" : "等待曲目就绪"));
  queue.replaceChildren(...rows);
  queue.scrollTop = oldTop;
  rows[focusedIndex]?.focus({preventScroll:true});
}
function keepInView() {
  const queue = $("queue");
  const row = queue.querySelector('[aria-current="true"]');
  if (!row) return;
  const b = row.getBoundingClientRect(), q = queue.getBoundingClientRect();
  if (b.top < q.top) queue.scrollTop += b.top - q.top;
  if (b.bottom > q.bottom) queue.scrollTop += b.bottom - q.bottom;
}
function step(delta, unvoted = false) {
  if (!active) return;
  const pool = matchingSongs().filter(d => d.session && d !== active && (!unvoted || !voted(d)));
  if (delta < 0) pool.reverse();
  const next = pool.find(d => (d.index - active.index) * delta > 0) || pool[0];
  if (next) selectSong(next);
}
let fetching = false, snapshot, revealing = null;
function display(item, manual = false) {
  const changed = item !== round;
  if (changed) {
    // Ignore late results, even after a quick switch away and back.
    revealing?.abort();
    revealing = null;
    $("showAll").disabled = false;
    round = item;
  }
  for (const r of Object.values(rounds)) {
    r.button.hidden = !r.listed && r !== round;
    r.button.classList.toggle("on", r === round);
    r.button.setAttribute("aria-pressed", String(r === round));
    r.button.disabled = !r.available;
    r.button.textContent = r.title + (r.available >= planned && !r.topic ? "盲听" :
      r.available ? " · " + r.available + " 首" : "准备中");
  }
  $("rounds").hidden = Object.values(rounds).filter(r => !r.button.hidden).length < 2;
  const fingerprint = JSON.stringify(round.rows);
  if (!changed && snapshot === fingerprint) {
    if (manual && active && !loading && !buffers.length) selectSong(active);
    return;
  }
  snapshot = fingerprint;
  songs = round.rows.map(normalize);
  const same = !changed && ready().find(d => d.key === active?.key);
  if (same) {
    active = same;
    list();
    showSong();
    return;
  }
  const matches = matchingSongs().filter(d => d.session);
  const pool = matches.length ? matches : ready();
  // Only resolve the link once, when the first playable queue arrives.
  const linked = initialSong && pool.find(d => d.title === initialSong);
  if (pool.length) initialSong = null;
  const lastKey = saved("last");
  selectSong(linked || pool.find(d => d.key === lastKey) || pool.find(d => !voted(d)) || pool[0] || null);
}

function playlists(data) {
  const {models5, retrain5, arch1, arch2} = rounds;
  const complete = retrain5.available >= planned;
  for (const [name, item] of Object.entries(rounds)) {
    item.listed = Object.hasOwn(data, name);
    const rows = data[name] ?? [];
    if (!Array.isArray(rows)) throw Error();
    item.rows = rows.filter(d => d?.title && d.artist && Number(d.pitch) === 5).map(d => ({
      ...d, tracks:Array.isArray(d.tracks) ? d.tracks.filter(t => typeof t?.id === "string" && t.id) : []
    }));
    item.available = item.rows.filter(quartet).length;
  }
  // Complete batches are preferred on arrival. Never interrupt an ongoing audition.
  if (active && round?.available) {
    if (!complete && retrain5.available >= planned && round === models5) notify("本轮 " + planned + " 首已就绪，可以切换试听。");
    return round;
  }
  const name = new URLSearchParams(location.search).get("set");
  // A direct architecture link should wait for its first validated quartet,
  // rather than silently serving audio from a different round.
  if (Object.hasOwn(rounds, name) && (rounds[name].available || rounds[name].topic)) return rounds[name];
  if (!models5.available && !retrain5.available) {
    if (arch1.available) return arch1;
    if (arch2.available) return arch2;
  }
  return retrain5.available >= planned || !models5.available ? retrain5 : models5;
}

async function refresh(manual = false) {
  if (fetching) return;
  fetching = $("refresh").disabled = true;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch("/api/duels", {signal: controller.signal, cache: "no-store"});
    if (!res.ok) throw Error();
    display(playlists(await res.json()), manual);
    $("offline").hidden = true;
    if (manual) notify("已有 " + ready().length + " 首可盲听");
  } catch {
    $("offline").hidden = false;
    if (!active) $("waitingTitle").textContent = "正在等待本地服务";
  } finally {
    clearTimeout(timeout);
    fetching = $("refresh").disabled = false;
  }
}

// Decode only the current quartet. A new song cancels both pending requests and late callbacks.
let context, master, request, loading = false;
let buffers = [], duration = 16, offset = 0, loop = true;
let group = null, run = 0, animation;
function ensureAudio() {
  if (!context) {
    context = new AudioContext();
    master = context.createGain();
    master.connect(context.destination);
    master.gain.value = Number($("volume").value) / 100;
  }
}
async function selectSong(song) {
  request?.abort();
  request = null;
  stopAudio();
  active = song;
  buffers = [];
  loading = false;
  duration = 16;
  offset = 0;
  tick();
  $("dialog").close();
  $("workspace").hidden = !song;
  $("waiting").hidden = !!song;
  list();
  if (!song) {
    $("waitingTitle").textContent = (round.topic ? round.title + " · " : "") + "等待四个版本就绪";
    $("waitingText").textContent = "对照生成后会自动出现在这里，可以先回工作室。";
    return;
  }
  saved("last", song.key);
  selected = Number.isInteger(song.session.vote) ? song.session.vote : 0;
  loading = true;
  const ctrl = request = new AbortController();
  $("retry").hidden = true;
  $("message").textContent = "正在准备四个版本…";
  showSong();
  keepInView();
  drawPeaks();
  const timeout = setTimeout(() => ctrl.abort(), 25000);
  try {
    ensureAudio();
    const decoded = await Promise.all(versions().map(async track => {
      const response = await fetch("/audio/" + encodeURIComponent(track.id), {signal:ctrl.signal});
      if (!response.ok) throw Error();
      return context.decodeAudioData(await response.arrayBuffer());
    }));
    if (request !== ctrl) return;
    if (ctrl.signal.aborted) throw Error();
    const lengths = decoded.map(b => b.duration);
    const shortest = Math.min(...lengths);
    if (!(shortest > 0) || Math.max(...lengths) - shortest > 0.06) throw Error();
    duration = shortest;
    buffers = decoded;
    drawPeaks();
  } catch {
    if (request !== ctrl) return;
    ctrl.abort();
    $("message").textContent = "音频未就绪或时长不一致，请重试。";
    $("retry").hidden = false;
  } finally {
    clearTimeout(timeout);
    if (request === ctrl) {
      loading = false;
      showSong();
    }
  }
}

function position() {
  if (!group) return offset;
  const t = Math.max(0, context.currentTime - group.start) + offset;
  return loop ? t % duration : Math.min(t, duration);
}
function stopAudio() {
  run++;
  cancelAnimationFrame(animation);
  if (group) {
    offset = position();
    for (const {source, gain} of group.nodes) {
      source.onended = null;
      source.stop();
      source.disconnect();
      gain.disconnect();
    }
    group = null;
  }
  icon($("play"), "play");
  $("play").title = "播放 空格";
  $("play").setAttribute("aria-label", "播放");
  tick();
}
async function play() {
  if (!buffers.length || group) return;
  const token = ++run;
  try {
    await context.resume();
    if (token !== run) return;
    if (offset >= duration - 0.005) offset = 0;
    const nodes = buffers.map((b, i) => {
      const source = context.createBufferSource(), gain = context.createGain();
      source.buffer = b;
      source.loop = loop;
      source.loopEnd = duration;
      gain.gain.value = Number(i === selected);
      source.connect(gain);
      gain.connect(master);
      return {source, gain};
    });
    // One audio clock and one sample-aligned start. Switching versions only moves the gains.
    const start = context.currentTime + 0.012;
    group = {start, nodes};
    nodes[0].source.onended = () => {
      if (token !== run) return;
      stopAudio();
      seek(0);
    };
    for (const {source} of nodes) {
      if (loop) source.start(start, offset);
      else source.start(start, offset, duration - offset);
    }
    icon($("play"), "pause");
    $("play").title = "暂停 空格";
    $("play").setAttribute("aria-label", "暂停");
    tick();
  } catch {
    if (token === run) {
      stopAudio();
      notify("播放失败，请确认浏览器允许本站播放声音。");
    }
  }
}
function seek(seconds) {
  if (!buffers.length) return;
  const playing = !!group;
  stopAudio();
  offset = Math.min(duration, Math.max(0, seconds));
  tick();
  if (playing) play();
}
function selectVersion(i) {
  if (!buffers.length) return;
  selected = i;
  if (!group) play();
  else {
    const t = context.currentTime;
    group.nodes.forEach(({gain}, k) => gain.gain.setTargetAtTime(Number(k === i), t, 0.004));
  }
  decision();
}
function toggleLoop() {
  loop = !loop;
  $("loop").setAttribute("aria-pressed", String(loop));
  if (group) seek(position());
}
let volumeBeforeMute = 72;
function volume() {
  const v = Number($("volume").value);
  if (v) volumeBeforeMute = v;
  if (master) master.gain.setTargetAtTime(v / 100, context.currentTime, 0.008);
  icon($("mute"), v ? "volume" : "silent");
  $("mute").title = v ? "静音" : "取消静音";
  $("mute").setAttribute("aria-label", $("mute").title);
  $("volume").style.setProperty("--pct", v + "%");
}

// A single, version-neutral waveform avoids visual clues when switching or voting.
const wave = $("wave"), brush = wave.getContext("2d");
let peaks = [];
function drawPeaks() {
  const width = wave.clientWidth, height = wave.clientHeight;
  const scale = Math.min(3, window.devicePixelRatio || 1);
  wave.width = Math.round(width * scale);
  wave.height = Math.round(height * scale);
  brush.setTransform(scale, 0, 0, scale, 0, 0);
  const count = Math.floor(width / 4);
  peaks = [];
  if (buffers.length && count) {
    const channels = buffers.map(b => b.getChannelData(0));
    const samples = Math.min(...channels.map(c => c.length));
    for (let i = 0; i < count; i++) {
      const end = Math.floor((i + 1) * samples / count);
      let energy = 0;
      for (const c of channels) {
        for (let j = Math.floor(i * samples / count); j < end; j += 8) energy += c[j] * c[j];
      }
      peaks.push(Math.sqrt(energy));
    }
    const peak = Math.max(1e-7, ...peaks);
    peaks = peaks.map(v => Math.max(2, (height - 6) * v / peak));
  }
  paint(position());
}
function paint(seconds) {
  if (!peaks.length) return;
  const w = wave.clientWidth, h = wave.clientHeight;
  const x = Math.max(1, Math.min(w - 1, w * seconds / duration));
  brush.clearRect(0, 0, w, h);
  const step = w / peaks.length;
  peaks.forEach((v, i) => {
    brush.fillStyle = i * step < x ? "#86eed0" : "#56828b";
    brush.fillRect(i * step + 0.6, (h - v) / 2, step - 1.2, v);
  });
  brush.fillStyle = "#e7fffa";
  brush.fillRect(x - 1, 0, 2, h);
}
function tick() {
  const t = position();
  $("elapsed").textContent = stamp(t);
  $("position").value = String(t);
  paint(t);
  if (group) animation = requestAnimationFrame(tick);
}
new ResizeObserver(drawPeaks).observe(wave);

const tabs = Array.from(letters, (letter, i) => {
  const tab = element("button", "take");
  const pin = element("span", "pin");
  icon(pin, "heart");
  tab.append(element("strong", "", letter), element("small", ""), pin);
  tab.title = "试听 " + letter + " · " + (i + 1);
  tab.onclick = () => selectVersion(i);
  $("takes").append(tab);
  return tab;
});
function showSong() {
  $("song").textContent = active.title;
  $("meta").textContent = [active.artist, "原曲 " + stamp(Number(active.start) || 0) + " 起",
    "+5 半音", round.topic].filter(Boolean).join(" · ");
  $("focus").textContent = active.focus || "留意音色、咬字和长音是否自然";
  $("load").hidden = !!buffers.length;
  $("position").max = String(duration);
  $("length").textContent = stamp(Math.round(duration));
  for (const id of ["position", "back", "forward", "restart", "play"]) $(id).disabled = !buffers.length;
  decision();
}
function decision() {
  const {vote, open} = active.session;
  const tracks = versions();
  tabs.forEach((tab, i) => {
    tab.disabled = !buffers.length;
    tab.setAttribute("aria-pressed", String(i === selected));
    const label = tab.querySelector("small");
    label.hidden = !open;
    label.textContent = open ? tracks[i].label : "";
    tab.querySelector(".pin").hidden = vote !== i;
  });
  const current = letters[selected];
  $("now").textContent = "试听 " + current + (open ? " · " + tracks[selected].label : " · 同步切换");
  $("choice").textContent = vote === null ? "哪一版听起来更自然？"
    : vote === "tie" ? "这首听不出差别"
    : "你选择了 " + letters[vote] + (open ? " · " + tracks[vote].label : "");
  $("guide").textContent = open ? "已揭晓，可切换版本或重新盲听。"
    : vote === null ? "各曲独立打乱。点击 A–D 在同一位置切换。"
    : "揭晓前可改选或再点一次撤销。也可在偏好统计中一起揭晓。";
  $("preferText").textContent = (vote === selected ? "已选 " : "更喜欢 ") + current;
  $("prefer").setAttribute("aria-pressed", String(vote === selected));
  $("tie").setAttribute("aria-pressed", String(vote === "tie"));
  $("prefer").disabled = $("tie").disabled = !!revealing || !buffers.length;
  $("show").disabled = !!revealing || vote === null || !buffers.length;
  $("prefer").hidden = $("tie").hidden = $("show").hidden = open;
  $("again").hidden = $("results").hidden = !open;
}
function choose(vote) {
  if (!active || !buffers.length || active.session.open || revealing) return;
  active.session.vote = active.session.vote === vote ? null : vote;
  commit();
}
function commit() {
  saved(active.key, active.session);
  decision();
  list();
}
function statistics() {
  const revealed = songs.filter(d => d.session?.open);
  const hidden = songs.filter(voted).length - revealed.length;
  const totals = new Map();
  let ties = 0;
  for (const song of revealed) {
    const {session} = song, tracks = versions(song);
    for (const {label} of tracks) if (!totals.has(label)) totals.set(label, 0);
    if (session.vote === "tie") ties++;
    else {
      const label = tracks[session.vote].label;
      totals.set(label, totals.get(label) + 1);
    }
  }
  $("dialogTitle").textContent = (round?.title || "") + "偏好统计";
  $("description").textContent = revealed.length || hidden
    ? "统计包含已揭晓的 " + revealed.length + " 首。"
      + (hidden ? "另有 " + hidden + " 首已选未揭晓。揭晓后选择将锁定，重新盲听可以重选。" : "")
    : "还没有已揭晓的曲目。可以逐首揭晓，也可以连续盲听多首，再来这里一起揭晓。";
  $("bars").replaceChildren();
  if (revealed.length) {
    const rows = [...totals].sort((a, b) => b[1] - a[1]);
    rows.push(["听不出差别", ties]);
    for (const [label, count] of rows) {
      const row = element("div", "");
      const bar = element("progress", "");
      bar.max = revealed.length;
      bar.value = count;
      bar.setAttribute("aria-label", label);
      row.append(element("b", "", label), element("span", "", count + " 首"), bar);
      $("bars").append(row);
    }
  }
  $("reset").hidden = true;
  $("showAll").hidden = !hidden;
  $("showAll").textContent = "揭晓其余已选的 " + hidden + " 首";
  if (!$("dialog").open) $("dialog").showModal();
}
async function reveal(rows, showStats) {
  if (revealing || !rows.length) return;
  const controller = revealing = new AbortController();
  $("showAll").disabled = true;
  if (active) decision();
  const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const ids = rows.flatMap(d => d.session.order);
    const response = await fetch(round.reveal, {
      method:"POST", headers:{"Content-Type":"application/json","X-Studio":"1"},
      body: JSON.stringify({ids}), signal:controller.signal
    });
    if (!response.ok) throw Error();
    const labels = await response.json();
    if (controller !== revealing) return;
    if (ids.some(id => typeof labels[id] !== "string" || !labels[id])) throw Error();
    for (const d of rows) {
      if (!voted(d) || d.session.open) continue;
      d.session.labels = Object.fromEntries(d.session.order.map(id => [id, labels[id]]));
      d.session.open = true;
      saved(d.key, d.session);
    }
    list();
    if (showStats && $("dialog").open) statistics();
  } catch {
    if (controller !== revealing) return;
    const explanation = "未能揭晓，请检查本地服务或刷新曲目后重试。";
    if (showStats) $("description").textContent = explanation;
    else notify(explanation);
  } finally {
    clearTimeout(timer);
    if (controller === revealing) {
      revealing = null;
      $("showAll").disabled = false;
      if (active) decision();
    }
  }
}
$("showAll").onclick = () => {
  reveal(songs.filter(d => voted(d) && !d.session.open), true);
};
$("reset").onclick = () => {
  const old = active.session.order;
  const fresh = shuffle(old);
  if (fresh.order.every((id, i) => id === old[i])) fresh.order.push(fresh.order.shift());
  round.sessions.set(active.key, fresh);
  saved(active.key, fresh);
  active.session = fresh;
  selectSong(active);
};
$("again").onclick = () => {
  $("dialogTitle").textContent = "重新盲听这首歌？";
  $("description").textContent = "将清除《" + active.title + "》的选择并重新打乱四个版本。其他曲目的记录会保留。";
  $("bars").replaceChildren();
  $("reset").hidden = false;
  $("showAll").hidden = true;
  $("dialog").showModal();
};
$("cancel").onclick = $("close").onclick = () => $("dialog").close();
$("results").onclick = $("stats").onclick = statistics;
$("prefer").onclick = () => choose(selected);
$("tie").onclick = () => choose("tie");
$("show").onclick = () => {
  if (!voted(active)) return;
  reveal([active], false);
};
$("play").onclick = () => group ? stopAudio() : play();
$("retry").onclick = () => selectSong(active);
$("previous").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("skip").onclick = () => step(1, true);
$("position").oninput = e => seek(Number(e.target.value));
$("back").onclick = () => seek(position() - 3);
$("forward").onclick = () => seek(position() + 3);
$("restart").onclick = () => seek(0);
$("loop").onclick = toggleLoop;
$("volume").oninput = volume;
$("mute").onclick = () => {
  $("volume").value = Number($("volume").value) ? 0 : volumeBeforeMute;
  volume();
};
$("refresh").onclick = () => refresh(true);
$("search").oninput = () => {
  list();
  $("queue").scrollTop = 0;
  if (!$("search").value.trim()) keepInView();
};
$("search").onkeydown = e => {
  if (e.key === "Enter" && !e.isComposing) {
    $("search").blur();
    $("queue").querySelector("button:enabled")?.click();
  }
};
document.addEventListener("keydown", e => {
  if (!active || $("dialog").open || e.ctrlKey || e.altKey || e.metaKey || e.isComposing) return;
  if (e.target === $("search") || (e.target instanceof HTMLInputElement && e.key.startsWith("Arrow"))) return;
  const key = e.key.toLowerCase();
  const slot = letters.indexOf(key.toUpperCase());
  const actions = {
    " ": $("play").onclick, arrowleft: $("back").onclick, arrowright: $("forward").onclick,
    arrowup: $("previous").onclick, arrowdown: $("next").onclick, l: toggleLoop
  };
  let action = Object.hasOwn(actions, key) ? actions[key] : null;
  if (slot >= 0) action = () => selectVersion(slot);
  if (/^[1-4]$/.test(key)) action = () => selectVersion(Number(key) - 1);
  if (!action) return;
  e.preventDefault();
  if (!e.repeat || key === "arrowleft" || key === "arrowright") action();
});
window.addEventListener("pagehide", stopAudio);
setInterval(() => {
  if (!document.hidden && (!$("offline").hidden || Object.values(rounds).some(r => r.listed && r.available < planned) ||
                            ready().length < planned || ready().length < songs.length)) refresh();
}, 12000);
refresh();
