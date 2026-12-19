(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const pad = n => String(n).padStart(2, "0");
  function clock(seconds, precise = false) {
    const tenth = Math.floor(seconds * 10 + .00001);
    return pad(Math.floor(tenth / 600)) + ":" + pad(Math.floor(tenth / 10) % 60)
      + (precise ? "." + tenth % 10 : "");
  }
  function icon(id, shape, label) {
    $(id).querySelector("use").setAttribute("href", "#" + shape);
    $(id).title = label;
    $(id).setAttribute("aria-label", label);
  }
  const tracks = ["vocals", "dry", "mix"];
  const references = ["original", "harmony", "reverb"];
  const tips = {
    vocals: "圈出一句带气声的唱词，切换三种方案。留意起音、齿音和尾音是否完整，再听有没有乐器漏进来。",
    dry: "听同一处轻声、换气和长音。留意转音是否自然，字尾有没有断开、发颤或跳调。",
    mix: "跟着伴奏听一遍副歌。留意主唱是否清晰，和声是否自然，有没有残留的原唱或重影。",
    original: "听原曲时找到咬字和换气的位置，再切回分离人声。变声干声和混音采用翻唱曲调。",
    harmony: "和声里有唱词很正常。留意主唱独唱时的辅音、换气或独特的转音是否也被分到了这里。",
    reverb: "先听句末的空间尾音，再听句首。如果差值里能听到清晰的起音或咬字，可切回完整流程的人声核对。"
  };
  const details = {
    original: "原调原曲，与各版选段对齐。点任一方案返回试听。",
    harmony: "七模型人声减去主唱提取结果。点任一方案返回试听。",
    reverb: "主唱去混响前后的差值。点任一方案返回试听。"
  };
  const label = Object.fromEntries(all("[data-track]").map(b => [b.dataset.track, b.textContent]));
  let manifest, song, entry, selected, pitch;
  let track = "vocals", lastTrack = "vocals";
  const decisions = new Map();
  const ids = () => song.variants.map(v => v.id);
  const variant = id => song.variants.find(v => v.id === id);
  const path = () => references.includes(track) ? song[track] : variant(selected)[track];
  const number = id => entry.order.indexOf(id) + 1;
  function name(id) {
    if (entry.blind) return "版本 " + number(id);
    return (entry.revealed ? number(id) + " · " : "") + variant(id).name;
  }
  function save() {
    try { localStorage.setItem(entry.key, JSON.stringify(entry)); }
    catch { $("storage").hidden = false; }
  }
  function historyFor(s) {
    const key = "xiaodeng.stems.v1." + JSON.stringify([manifest.voice, manifest.pitch,
      s.artist, s.title, s.start, s.duration, s.variants.map(v => [v.id, v.mix])]);
    const order = s.variants.map(v => v.id);
    try {
      const saved = JSON.parse(localStorage.getItem(key));
      if (saved && saved.key === key && Array.isArray(saved.order)
        && saved.order.length === order.length && order.every(id => saved.order.includes(id))
        && [null, "tie", ...order].includes(saved.vote)) return saved;
    } catch { $("storage").hidden = false; }
    return { key, order, blind: false, revealed: false, vote: null, hideVote: false };
  }
  function vote(value) {
    entry.vote = value;
    entry.hideVote = false;
    save();
    renderVote();
  }
  function renderVote() {
    const choice = entry.hideVote ? null : entry.vote;
    $("choice").textContent = choice === "tie" ? "已选 · 听不出差别"
      : choice ? "已选 · " + name(choice)
      : entry.blind ? "选择后可揭晓方案。盲听时统一显示原曲波形。" : "对照同一句，选出你更喜欢的方案。";
    const ref = references.includes(track);
    $("prefer").textContent = ref ? "切回方案后选择"
      : choice === selected ? "已选当前方案" : "更喜欢" + (entry.blind ? "版本 " + number(selected) : "当前方案");
    $("prefer").disabled = !ready || ref;
    $("prefer").setAttribute("aria-pressed", choice === selected);
    $("tie").setAttribute("aria-pressed", choice === "tie");
    $("undo").disabled = !choice;
    const saved = Array.from(decisions.values()).filter(row => row.vote && !row.hideVote);
    $("count").textContent = "已选 " + saved.length + " / " + manifest.songs.length;
    all("#songs button").forEach((b, i) => {
      b.querySelector("svg").toggleAttribute("hidden", !saved.includes(decisions.get(manifest.songs[i])));
    });
  }
  function toggleBlind() {
    if (entry.blind) {
      entry.blind = false;
      entry.revealed = true;
      entry.hideVote = false;
    } else {
      // Hide any earlier choice. Keeping the same active identity would reveal the shuffle.
      entry.blind = true;
      entry.hideVote = true;
      entry.order = ids();
      for (let i = entry.order.length - 1; i > 0; --i) {
        const j = Math.floor(Math.random() * (i + 1));
        [entry.order[i], entry.order[j]] = [entry.order[j], entry.order[i]];
      }
      selected = entry.order[0];
      track = lastTrack;
    }
    save();
    render();
  }
  function render() {
    icon("blind", entry.blind ? "eye" : "shuffle", entry.blind ? "揭晓方案" : "盲听本曲");
    $("blind").querySelector("span").textContent = entry.blind ? "揭晓方案" : entry.revealed ? "重新盲听" : "盲听本曲";
    $("residuals").hidden = entry.blind || !(song.harmony || song.reverb);
    $("review").hidden = entry.blind || !$("spots").childElementCount;
    for (const b of all("[data-track]")) {
      b.hidden = references.includes(b.dataset.track) && !song[b.dataset.track];
      b.setAttribute("aria-pressed", b.dataset.track === track);
    }
    const ref = references.includes(track);
    all("#versions button").forEach((b, i) => {
      const id = entry.order[i];
      b.firstChild.textContent = entry.blind ? i + 1 : entry.revealed ? (i + 1) + " · " + id : id;
      b.lastChild.textContent = entry.blind ? "盲听版" : variant(id).name;
      b.setAttribute("aria-pressed", !ref && selected === id);
    });
    $("detail").textContent = details[track] || (entry.blind
      ? "本曲已随机排序，切换音轨时保持版本编号。"
      : variant(selected).description || variant(selected).name);
    $("now").textContent = (ref ? "" : name(selected) + " · ") + label[track]
      + (track === "dry" || track === "mix" ? " · " + pitch : " · 原调");
    $("tip").textContent = tips[track];
    renderVote();
    if (ready) {
      switchGains();
      waveform();
    }
  }
  function select(i) {
    selected = entry.order[i];
    track = lastTrack;
    render();
  }
  function chooseTrack(t) {
    if (references.includes(t)) {
      if (!song[t]) return;
      track = t === track ? lastTrack : t;
    } else lastTrack = track = t;
    render();
  }

  // Start all stems on a shared audio clock. Switching only changes their gains.
  let ctx, master, group, animation, request, decoder;
  let ready = false, buffers = new Map(), offset = 0, duration = 0;
  let lo = 0, hi = 0, loop = true, volume = .72, lastVolume = .72;
  function position() {
    if (!group) return offset;
    const t = offset + Math.max(0, ctx.currentTime - group.start);
    return loop && t >= hi ? lo + (t - hi) % (hi - lo) : Math.min(t, duration);
  }
  function switchGains() {
    if (!group) return;
    const t = ctx.currentTime;
    for (const [file, {gain}] of group.nodes) {
      gain.gain.setTargetAtTime(file === path() ? 1 : 0, t, .003);
    }
  }
  function stop() {
    if (!group) return;
    offset = position();
    cancelAnimationFrame(animation);
    for (const {source, gain} of group.nodes.values()) {
      source.onended = null;
      source.stop();
      source.disconnect();
      gain.disconnect();
    }
    group = null;
    icon("play", "start", "播放（空格）");
    paint();
  }
  function start() {
    if (offset >= duration || (loop && (offset < lo || offset >= hi))) offset = loop ? lo : 0;
    const nodes = new Map();
    for (const [file, buffer] of buffers) {
      const source = ctx.createBufferSource();
      const gain = ctx.createGain();
      source.buffer = buffer;
      source.loop = loop;
      source.loopStart = lo;
      source.loopEnd = hi;
      gain.gain.value = file === path() ? 1 : 0;
      source.connect(gain).connect(master);
      nodes.set(file, {source, gain});
    }
    const startTime = ctx.currentTime + .012;
    group = {start: startTime, nodes};
    nodes.values().next().value.source.onended = () => {
      if (group?.nodes !== nodes) return;
      stop();
      offset = 0;
      paint();
    };
    for (const {source} of nodes.values()) {
      if (loop) source.start(startTime, offset);
      else source.start(startTime, offset, duration - offset);
    }
    icon("play", "pause", "暂停（空格）");
    tick();
  }
  async function play() {
    if (!ready) return;
    if (group) return stop();
    const current = request;
    try {
      if (!ctx) {
        ctx = new AudioContext();
        master = ctx.createGain();
        master.gain.value = volume;
        master.connect(ctx.destination);
      }
      await ctx.resume();
      if (current === request && ready && !group) start();
    } catch {
      stop();
      loadState("播放失败，请重新加载本曲。", true);
    }
  }
  function setVolume(value) {
    volume = value;
    if (value) lastVolume = value;
    $("volume").value = Math.round(value * 100);
    if (master) master.gain.setTargetAtTime(volume, ctx.currentTime, .005);
    icon("mute", value ? "speaker" : "silent", value ? "静音" : "取消静音");
  }
  function updateRange() {
    $("loop").setAttribute("aria-pressed", loop);
    $("reset").disabled = !ready || (lo === 0 && hi === duration);
    $("from").textContent = lo ? "起点 " + clock(lo, true) : "设起点";
    $("to").textContent = hi < duration ? "终点 " + clock(hi, true) : "设终点";
  }
  function move(action, value = 0) {
    if (!ready) return;
    const playing = !!group;
    stop();
    if (action === "seek") {
      offset = Math.max(0, Math.min(duration, value));
      if (offset < lo || (offset >= hi && hi < duration)) loop = false;
    } else if (action === "from") {
      lo = Math.min(duration - .25, offset);
      if (lo + .25 > hi) hi = duration;
      loop = true;
    } else if (action === "to") {
      hi = Math.max(.25, offset);
      if (hi < lo + .25) lo = 0;
      loop = true;
    } else if (action === "reset") {
      lo = 0;
      hi = duration;
    } else if (action === "review") {
      lo = offset = Math.min(duration - 2, Math.max(0, value - 1));
      hi = lo + 2;
      loop = true;
    } else if (action === "loop") loop = !loop;
    if (loop && (offset < lo || offset >= hi)) offset = lo;
    updateRange();
    if (playing) start();
    else paint();
  }

  // Build one envelope per selection, then only move the playhead and loop markers.
  let bars = [];
  const canvas = $("wave"), pen = canvas.getContext("2d");
  function waveform() {
    if (!ready) return;
    const buffer = buffers.get(entry.blind ? song.original : path());
    const samples = buffer.getChannelData(0);
    const width = canvas.clientWidth;
    const count = Math.max(1, Math.floor(width / 4));
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.ceil(width * scale);
    canvas.height = Math.ceil(canvas.clientHeight * scale);
    pen.setTransform(scale, 0, 0, scale, 0, 0);
    bars = Array.from({length: count}, (_, i) => {
      const end = Math.floor((i + 1) * samples.length / count);
      let peak = 0;
      for (let j = Math.floor(i * samples.length / count); j < end; j++) {
        peak = Math.max(peak, Math.abs(samples[j]));
      }
      return Math.max(2, Math.sqrt(Math.min(1, peak)) * canvas.clientHeight);
    });
    paint();
  }
  function paint() {
    const t = position();
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const x = t / duration * w;
    $("seek").value = t;
    $("elapsed").textContent = clock(t, true);
    pen.clearRect(0, 0, w, h);
    if (!ready) return;
    bars.forEach((height, i) => {
      const left = w * i / bars.length;
      pen.fillStyle = left < x ? "#86eed0" : "#54858e";
      pen.fillRect(left, (h - height) / 2, 2.6, height);
    });
    if (lo || hi < duration) {
      const a = w * lo / duration, b = w * hi / duration;
      pen.fillStyle = loop ? "#081b278c" : "#081b2733";
      pen.fillRect(0, 0, a, h);
      pen.fillRect(b, 0, w - b, h);
      pen.fillStyle = loop ? "#ffd38b" : "#aeafb3";
      pen.fillRect(a, 0, 2, h);
      pen.fillRect(b - 2, 0, 2, h);
    }
    pen.fillStyle = "#fff";
    pen.fillRect(Math.min(w - 2, x), 0, 2, h);
  }
  function tick() {
    paint();
    animation = requestAnimationFrame(tick);
  }
  function loadState(message, failed = false) {
    ready = !message;
    $("notice").hidden = ready;
    $("message").textContent = message;
    $("retry").hidden = !failed;
    $("seek").disabled = !ready;
    for (const b of all("[data-audio]")) b.disabled = !ready;
    updateRange();
    renderVote();
  }
  async function fetchOK(url, signal) {
    // A self-contained listening copy can be opened from disk without a server.
    const embedded = document.getElementById("asset-" + url);
    if (embedded) {
      if (url === "./manifest.json") return new Response(embedded.textContent);
      const binary = atob(embedded.textContent);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
      return new Response(bytes);
    }
    const response = await fetch(url, {signal, cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response;
  }
  async function openSong(s) {
    stop();
    request?.abort();
    const controller = request = new AbortController();
    const {signal} = controller;
    song = s;
    entry = decisions.get(s);
    selected = entry.order[0];
    track = lastTrack;
    duration = hi = s.duration;
    offset = lo = 0;
    buffers.clear();
    $("title").textContent = s.title;
    $("meta").textContent = s.artist + " · " + clock(s.start) + " – " + clock(s.start + s.duration);
    $("length").textContent = clock(duration, true);
    $("seek").max = duration;
    $("spots").replaceChildren();
    $("review").querySelector("p").textContent = (s.reviewNote || "") + "点时间循环附近两秒。";
    for (const spot of s.review || []) {
      const b = document.createElement("button");
      b.textContent = spot.offset_s.toFixed(2) + " 秒";
      b.title = "对比分离人声，切换完整流程和七模型";
      b.dataset.audio = "";
      b.onclick = () => {
        if (!["B", "C"].includes(selected)) selected = "B";
        chooseTrack("vocals");
        move("review", spot.offset_s + spot.duration_s / 2);
        if (!group) play();
      };
      $("spots").append(b);
    }
    all("#songs button").forEach((b, i) => b.setAttribute("aria-pressed", manifest.songs[i] === s));
    const url = new URL(location.href);
    url.searchParams.set("song", s.title);
    if (url.protocol !== "file:") history.replaceState(null, "", url);
    loadState("正在载入音轨…");
    render();
    paint();
    const files = new Set([...references.map(t => s[t]).filter(Boolean),
      ...s.variants.flatMap(v => tracks.map(t => v[t]))]);
    try {
      decoder ??= new OfflineAudioContext(2, 1, 44100);
      const decoded = new Map();
      await Promise.all(Array.from(files, async file => {
        const response = await fetchOK(file, signal);
        const data = await response.arrayBuffer();
        if (signal.aborted) return;
        const buffer = await decoder.decodeAudioData(data);
        if (signal.aborted) return;
        if (Math.abs(buffer.duration - s.duration) > .02) throw new Error("音轨长度不一致");
        decoded.set(file, buffer);
        $("message").textContent = "正在载入音轨 " + decoded.size + " / " + files.size;
      }));
      if (signal.aborted) return;
      buffers = decoded;
      duration = hi = Math.min(duration, ...Array.from(buffers.values(), b => b.duration));
      $("seek").max = duration;
      $("length").textContent = clock(duration, true);
      loadState("");
      waveform();
    } catch (error) {
      if (signal.aborted) return;
      controller.abort();
      loadState("音轨载入失败，请确认本地服务运行正常。", true);
      console.error(error);
    }
  }
  function keys(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing || !ready) return;
    const k = e.key.toLowerCase();
    if (e.target.tagName === "INPUT" && k.startsWith("arrow")) return;
    if (k === " ") { if (!e.repeat) play(); }
    else if (["1", "2", "3"].includes(k)) select(Number(k) - 1);
    else if (k === "arrowleft" || k === "arrowright") move("seek", position() + (k === "arrowleft" ? -2 : 2));
    else if (k === "l") move("loop");
    else if (k === "[") move("from");
    else if (k === "]") move("to");
    else if (k === "r") chooseTrack("original");
    else return;
    e.preventDefault();
  }
  function setup() {
    pitch = manifest.pitch ? (manifest.pitch > 0 ? "+" : "") + manifest.pitch + " 半音" : "原调";
    $("settings").textContent = manifest.voice + " · " + pitch;
    for (const s of manifest.songs) {
      decisions.set(s, historyFor(s));
      const b = document.createElement("button");
      b.innerHTML = '<b></b><span></span><svg aria-hidden="true"><use href="#heart"/></svg>';
      b.firstChild.textContent = pad(decisions.size);
      b.children[1].textContent = s.title;
      const artist = document.createElement("small");
      artist.textContent = s.artist;
      b.children[1].append(artist);
      b.onclick = () => { if (song !== s) openSong(s); };
      $("songs").append(b);
    }
    for (let i = 0; i < 3; i++) {
      const b = document.createElement("button");
      b.innerHTML = "<strong></strong><span></span>";
      b.onclick = () => select(i);
      $("versions").append(b);
    }
    for (const b of all("[data-track]")) b.onclick = () => chooseTrack(b.dataset.track);
    for (const id of ["loop", "from", "to", "reset"]) $(id).onclick = () => move(id);
    $("play").onclick = play;
    $("restart").onclick = () => move("seek", loop ? lo : 0);
    $("back").onclick = () => move("seek", position() - 2);
    $("forward").onclick = () => move("seek", position() + 2);
    $("seek").oninput = e => move("seek", e.target.valueAsNumber);
    $("volume").oninput = e => setVolume(e.target.valueAsNumber / 100);
    $("mute").onclick = () => setVolume(volume ? 0 : lastVolume);
    $("retry").onclick = () => openSong(song);
    $("blind").onclick = toggleBlind;
    $("prefer").onclick = () => vote(selected);
    $("tie").onclick = () => vote("tie");
    $("undo").onclick = () => vote(null);
    document.addEventListener("keydown", keys);
    window.addEventListener("pagehide", stop);
    new ResizeObserver(waveform).observe(canvas);
    const title = new URL(location.href).searchParams.get("song");
    $("workspace").hidden = $("keys").hidden = false;
    $("loading").hidden = true;
    return openSong(manifest.songs.find(s => s.title === title) || manifest.songs[0]);
  }
  fetchOK("./manifest.json").then(r => r.json()).then(data => {
    manifest = data;
    return setup();
  }).catch(error => {
    $("workspace").hidden = $("keys").hidden = true;
    $("loading").hidden = false;
    $("loading").textContent = "无法读取试听清单，请确认本地服务已启动后刷新页面。";
    console.error(error);
  });
})();
