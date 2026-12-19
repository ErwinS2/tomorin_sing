(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const buttons = [...$("versions").querySelectorAll("button")];
  // The current studio and its archive use separate server-side trials.
  // The standalone player at / keeps the original E/F files and local shuffle.
  const current = location.pathname === "/listen/";
  const archive = location.pathname === "/listen07/";
  const latest = location.pathname === "/listen11/";
  const studio = current || archive || latest;
  const modes = [...document.querySelectorAll("[data-mode]")];
  const pairs = {final:["E","G2"], model:["E","G"], compression:["G","G2"]};
  let mode = "final";
  let versions = latest ? pairs.final : current ? ["E", "C"] : ["E", "F"];
  // Keep archive IDs in requests and stored votes, never in the visible labels.
  const titles = {E:"咬字与共鸣", C:"TogetsuDo", F:"发声细节", G:"咬字与声区", G2:"咬字与声区"};
  function versionName(id) {
    if (mode === "compression") return id === "G2" ? "双级压缩" : "单级压缩";
    return titles[id];
  }
  const namespace = latest ? "xiaodeng.g.v1" : current ? "xiaodeng.classic.v1" : "xiaodeng.seven.v1";
  let checkedServer = false;
  const songs = [...document.querySelectorAll("[data-song]")];
  const tracks = [...document.querySelectorAll("[data-track]")];
  const rate = 44100;
  let audio, request, song, track, ready = false, restart = false, dragging = false;
  const params = new URL(location.href).searchParams;
  if (studio) {
    document.documentElement.dataset.studio = "";
    $("studioHome").hidden = false;
    const heading = latest ? "整曲盲听 · 模型与压缩" : current ? "模型盲听 · 网络原版对照" : "历史盲听 · 模型对照";
    document.title = heading + " · tomorin_sing";
    document.querySelector(".here").textContent = heading;
    if (latest) {
      document.documentElement.dataset.g = "";
      $("modes").hidden = false;
      // Keep the first two song IDs stable for saved links and preferences.
      // The two studio standards have their own independently verified masters.
      for (const original of songs.slice()) {
        const b = original.cloneNode(true);
        b.dataset.song = String(songs.length);
        b.querySelector("b").textContent = "0" + (songs.length + 1);
        b.hidden = true;
        songs.push(b);
        $("songs").append(b);
      }
      for (const [i,[title,artist]] of [["搁浅","周杰伦"],["普通朋友","陶喆"]].entries()) {
        songs[i].querySelector("span").firstChild.data = title;
        songs[i].querySelector("small").textContent = artist;
      }
    }
    if (archive) {
      $("studioHome").href = "/#archive";
      $("studioHome").textContent = "返回音频归档";
    }
  }
  const blindEntry = latest || (studio && params.get("blind") !== "0");
  const trials = new Map(), revealed = new Set();
  const trialKey = () => latest ? song + "." + mode : song;
  let storageAvailable = true;
  const initial = songs.findIndex(b => [b.dataset.song,b.querySelector("span").firstChild.data].includes(params.get("song")));
  if (latest) {
    const showExtra = () => {
      for (const b of songs.slice(2)) b.hidden = false;
      $("count").textContent = "共 4 首";
    };
    // A direct link gets its own server validation in start(). Never substitute
    // another song on failure. Discovery must also work on older studio servers.
    if (initial >= 2) showExtra();
    else (async () => {
      try {
        const info = await fetch("/api/about",{cache:"no-store"});
        if (!info.ok || !(await info.json()).studio11extra) return;
        const extra = await fetch("/api/listen11/extra",{cache:"no-store"});
        if (extra.ok && (await extra.json()).ready) showExtra();
      } catch { /* The original pair remains available. */ }
    })();
  }
  let deepLink = true;
  const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
  const round = t => Math.round(rate * t) / rate;
  const pad = n => String(n).padStart(2, "0");
  function time(t) {
    const tenths = Math.round(t * 10);
    return pad(Math.floor(tenths / 600)) + ":" + pad(Math.floor(tenths / 10) % 60) + "." + tenths % 10;
  }
  let selected = "E", order = versions, blind = blindEntry, lastOrder = null;
  let preference = null, voteKey, hideVote = false;
  let ctx, master, group, frame, offset = 0, length = 1, previousVolume = .72;
  let looping = false, lo = 0, hi = 1;

  function label(id) {
    if (blind) return "版本 " + (order.indexOf(id) + 1);
    const slot = lastOrder ? "（盲听 " + (lastOrder.indexOf(id) + 1) + "）" : "";
    const compression = latest && mode === "final" && track === "mix"
      ? (id === "G2" ? " · 双级压缩" : " · 单级压缩") : "";
    return versionName(id) + compression + slot;
  }
  function render() {
    buttons.forEach((button, i) => {
      button.firstElementChild.hidden = !blind;
      button.firstElementChild.textContent = blind ? i + 1 : "";
      button.lastElementChild.textContent = blind ? "盲听版" : versionName(order[i]);
      button.setAttribute("aria-pressed", order[i] === selected);
    });
    $("now").textContent = ready ? label(selected) : "";
    $("blind").textContent = blind ? "揭晓版本" : lastOrder ? "重新盲听" : "随机盲听";
    $("blind").setAttribute("aria-pressed", blind);
    $("swap").textContent = blind ? "切换 1 / 2" : "切换版本";
    const choice = hideVote ? null : preference;
    $("choice").textContent = choice === "tie" ? "已选 · 听不出差别"
      : choice ? "已选 · " + label(choice)
      : blind ? "两个编号已随机分配。选择喜欢的一版，再揭晓版本。"
      : "可以先听完整首，再循环比较同一句。";
    $("prefer").textContent = choice === selected ? "已选当前版本" : "更喜欢" + (blind ? label(selected) : "当前版本");
    $("prefer").setAttribute("aria-pressed", choice === selected);
    $("tie").setAttribute("aria-pressed", choice === "tie");
    $("undo").disabled = !choice || !ready;
    $("voteStorage").textContent = !storageAvailable ? "偏好仅在当前页面有效。"
      : latest ? (blind ? "揭晓后保存在本机。每种对照和音轨分开记录。" : "每种对照和音轨分开记录，仅保存在本机。")
      : blind && studio ? "揭晓后保存到本机浏览器。干声和混音分开记录。"
      : "每首歌的干声、混音分开记录，仅保存在本机浏览器。";
  }
  function choose(id) {
    selected = id;
    if (group) {
      // Complementary gain ramps, one clock. Neither source is restarted.
      const t = ctx.currentTime;
      for (const node of group.nodes) node.gain.gain.setTargetAtTime(+(node.id === id), t, .003);
    }
    render();
  }
  async function trialRequest(operation, body, signal) {
    const result = await fetch("/api" + location.pathname + operation, {
      method:"POST", headers:{"Content-Type":"application/json", "X-Studio":"1"},
      body:JSON.stringify(body), signal, cache:"no-store"
    });
    const data = await result.json();
    if (!result.ok) throw Error(data.error || "盲听服务暂不可用，请刷新后重试。");
    return data;
  }
  function save(key, value) {
    try {
      if (value) localStorage.setItem(key, value);
      else localStorage.removeItem(key);
    } catch { storageAvailable = false; }
  }
  function recall(key) {
    try {
      const value = localStorage.getItem(key);
      if ([...versions, "tie"].includes(value)) return value;
    } catch { storageAvailable = false; }
    return null;
  }
  async function toggleBlind() {
    if (studio && !blind) {
      if (latest) trials.delete(trialKey());
      blind = true;
      selected = versions[0];
      order = versions;
      lastOrder = null;
      revealed.delete(song);
      return loadPair(song, track, true);
    }
    if (studio) {
      const {signal} = request, trial = trials.get(trialKey());
      $("blind").disabled = true;
      try {
        const result = await trialRequest("reveal", {token:trial.token}, signal);
        if (signal.aborted) return;
        // Relabel both live sources and decoded buffers without restarting audio.
        if (!Array.isArray(result.order) || result.order.length !== versions.length ||
            !versions.every(id => result.order.includes(id))) {
          throw Error("对照组已变更，请重新打开工作室。");
        }
        const id = slot => result.order[versions.indexOf(slot)] || slot;
        order = result.order;
        audio = Object.fromEntries(versions.map(slot => [id(slot), audio[slot]]));
        for (const node of group?.nodes || []) node.id = id(node.id);
        selected = id(selected);
        for (const [key,value] of trial.votes) save(key, id(value));
        preference = trial.votes.has(voteKey) ? id(preference) : recall(voteKey);
        if (latest) trial.order = result.order;
        else {
          trials.delete(song);
          revealed.add(song);
        }
      } catch (error) {
        if (!signal.aborted) $("feedback").textContent = error.message || "请重试揭晓。";
        return;
      } finally {
        if (!signal.aborted) $("blind").disabled = false;
      }
    }
    blind = !blind;
    hideVote = blind;
    if (blind) {
      order = Math.random() < .5 ? [...versions].reverse() : versions;
      choose(order[0]);
    } else {
      lastOrder = order;
      order = versions;
      render(); // Revealing the shuffle never changes the sound.
    }
  }
  function vote(value) {
    preference = value;
    hideVote = false;
    if (studio && blind) trials.get(trialKey()).votes.set(voteKey, value);
    else save(voteKey, value);
    render();
  }

  // Use both versions to draw one neutral waveform for all listening modes.
  const peaks = new Float32Array(1600);
  function measure(buffer) {
    for (let c = 0; c < 2; c++) {
      const data = buffer.getChannelData(c);
      let n = 0;
      for (let i = 0; i < peaks.length; i++) {
        const end = Math.round((i + 1) * data.length / peaks.length);
        let energy = 0;
        for (; n < end; n++) energy += data[n] * data[n];
        peaks[i] += energy;
      }
    }
  }
  const wave = $("wave"), draw = wave.getContext("2d");
  function paint() {
    const t = position(), w = wave.clientWidth, h = wave.clientHeight;
    $("seek").value = t;
    $("elapsed").textContent = time(t);
    $("seek").setAttribute("aria-valuetext", time(t));
    draw.clearRect(0, 0, w, h);
    if (looping) {
      draw.fillStyle = "#ffdc991c";
      draw.fillRect(w * lo / length, 0, w * (hi - lo) / length, h);
      draw.fillStyle = "#ffdc99";
      for (const x of [lo, hi]) draw.fillRect(Math.min(w - 1, w * x / length), 0, 1, h);
    }
    const cursor = w * t / length;
    for (let x = 0; x < w; x += 3) {
      const v = Math.max(2, h * peaks[Math.floor(x * peaks.length / w)]);
      draw.fillStyle = x < cursor ? "#ffbf94" : "#9fa3d1";
      draw.fillRect(x, (h - v) / 2, 2, v);
    }
    draw.fillStyle = "#fff";
    draw.fillRect(Math.min(w - 1, cursor), 0, 1.5, h);
  }
  function resize() {
    const scale = window.devicePixelRatio || 1;
    wave.width = wave.clientWidth * scale;
    wave.height = wave.clientHeight * scale;
    draw.setTransform(scale, 0, 0, scale, 0, 0);
    paint();
  }
  function tick() {
    paint();
    if (group) frame = requestAnimationFrame(tick);
  }
  function position() {
    if (!group) return offset;
    const t = offset + Math.max(0, ctx.currentTime - group.start);
    return looping && t >= hi ? lo + (t - hi) % (hi - lo) : Math.min(length, t);
  }
  function transport() {
    $("play").querySelector("path").setAttribute("d", group ? "M6 4h3v16H6zm9 0h3v16h-3z" : "M6 4v16l14-8Z");
    $("play").setAttribute("aria-label", group ? "暂停" : "播放");
    $("play").title = group ? "暂停（空格）" : "播放（空格）";
    $("loop").setAttribute("aria-pressed", looping);
    const custom = lo > 0 || hi < length;
    $("rangeStatus").textContent = looping ? (custom ? "循环 " + time(lo) + " – " + time(hi) : "整曲循环") : "顺序播放";
    $("reset").disabled = !looping && !custom;
    paint();
  }
  function stop() {
    if (!group) return;
    offset = position();
    cancelAnimationFrame(frame);
    for (const {source, gain} of group.nodes) {
      source.onended = null;
      source.stop();
      source.disconnect();
      gain.disconnect();
    }
    group = null;
    transport();
  }
  function clip(buffer) {
    // Only copy a short loop. Taper its edges to avoid a click when it wraps.
    const first = Math.round(lo * rate), n = Math.round(hi * rate) - first;
    const out = ctx.createBuffer(2, n, rate);
    const edge = Math.round(.006 * rate);
    for (let ch = 0; ch < 2; ch++) {
      const pcm = out.getChannelData(ch);
      buffer.copyFromChannel(pcm, ch, first);
      for (let i = 0; i < edge; i++) {
        const fade = .5 - .5 * Math.cos(Math.PI * i / edge);
        pcm[i] *= fade;
        pcm[n - 1 - i] *= fade;
      }
    }
    return out;
  }
  function start() {
    if (!ready) return;
    if (offset >= length || (looping && (offset < lo || offset >= hi))) offset = looping ? lo : 0;
    const excerpt = looping && hi - lo <= 30 && (lo > 0 || hi < length);
    const nodes = versions.map(id => {
      const source = ctx.createBufferSource(), gain = ctx.createGain();
      source.buffer = excerpt ? clip(audio[id]) : audio[id];
      source.loop = looping;
      source.loopStart = excerpt ? 0 : lo;
      source.loopEnd = excerpt ? hi - lo : hi;
      gain.gain.value = +(id === selected);
      source.connect(gain).connect(master);
      return {id, source, gain};
    });
    group = {nodes, start: ctx.currentTime + .015};
    nodes[0].source.onended = () => {
      if (group?.nodes === nodes) {
        stop();
        offset = length;
        paint();
      }
    };
    for (const {source} of nodes) source.start(group.start, excerpt ? offset - lo : offset);
    transport();
    tick();
  }
  async function play() {
    if (group) return stop();
    const task = request;
    try {
      if (!ctx) {
        ctx = new AudioContext({sampleRate: rate});
        master = ctx.createGain();
        master.gain.value = $("volume").value / 100;
        master.connect(ctx.destination);
      }
      await ctx.resume();
      if (!group && task === request) start();
    } catch {
      if (task !== request) return;
      stop();
      $("feedback").textContent = "播放失败，请刷新页面后重试。";
    }
  }
  function move(action, value) {
    const wasPlaying = !!group;
    stop();
    if (action === "seek") {
      offset = clamp(value, 0, length);
      if (offset < lo || offset >= hi) looping = false;
    } else if (action === "spot") {
      lo = round(value - 3);
      hi = Math.min(length, round(lo + 10));
      offset = lo;
      looping = true;
    } else if (action === "near") {
      lo = round(clamp(offset - 4, 0, Math.max(0, length - 8)));
      hi = Math.min(length, lo + 8);
      looping = true;
      offset = lo;
    } else if (action === "from") {
      lo = round(Math.min(length - .25, offset));
      if (hi - lo < .25) hi = length;
      looping = true;
      offset = lo;
    } else if (action === "to") {
      hi = round(Math.max(.25, offset));
      if (hi - lo < .25) lo = 0;
      looping = true;
      offset = lo;
    } else if (action === "loop") {
      looping = !looping;
      if (looping && (offset < lo || offset >= hi)) offset = lo;
    } else if (action === "reset") {
      lo = 0;
      hi = length;
      looping = false;
    }
    if (wasPlaying) start();
    else transport();
  }
  function volume(value) {
    if (value) previousVolume = value;
    $("volume").value = value * 100;
    $("mute").setAttribute("aria-pressed", !value);
    $("mute").title = value ? "静音" : "取消静音";
    $("mute").setAttribute("aria-label", $("mute").title);
    if (master) master.gain.setTargetAtTime(value, ctx.currentTime, .005);
  }
  function keys(event) {
    if (event.ctrlKey || event.metaKey || event.altKey || event.isComposing || event.target === $("stamp")) return;
    const k = event.key.toLowerCase();
    if (k === "d" || k === "m") {
      event.preventDefault();
      if (!event.repeat) loadPair(song, k === "d" ? "dry" : "mix");
      return;
    }
    if (!ready) return;
    if (event.target === $("volume") && k.startsWith("arrow")) return;
    if (k === " ") { if (!event.repeat) play(); }
    else if (k === "x") $("swap").click();
    else if (k === "1" || k === "2") choose(order[Number(k) - 1]);
    else if (!blind && versions.includes(k.toUpperCase())) choose(k.toUpperCase());
    else if (!blind && latest && mode === "final" && k === "g") choose("G2");
    else if (k === "arrowleft" || k === "arrowright") move("seek", position() + (k === "arrowleft" ? -5 : 5));
    else if (k === "l") move("loop");
    else if (k === "[") move("from");
    else if (k === "]") move("to");
    else if (k === "escape") move("reset");
    else return;
    event.preventDefault();
  }
  function connect() {
    songs.forEach((b, i) => b.onclick = () => loadPair(i, track));
    tracks.forEach(b => b.onclick = () => loadPair(song, b.dataset.track));
    if (latest) modes.forEach(b => b.onclick = () => loadPair(song, track, false, b.dataset.mode));
    $("retry").onclick = () => loadPair(song, track, true);
    buttons.forEach((b, i) => b.onclick = () => choose(order[i]));
    $("swap").onclick = () => choose(selected === versions[0] ? versions[1] : versions[0]);
    $("blind").onclick = toggleBlind;
    $("prefer").onclick = () => vote(selected);
    $("tie").onclick = () => vote("tie");
    $("undo").onclick = () => vote(null);
    $("play").onclick = play;
    $("restart").onclick = () => move("seek", looping ? lo : 0);
    $("back").onclick = () => move("seek", position() - 5);
    $("forward").onclick = () => move("seek", position() + 5);
    $("mute").onclick = () => volume(+$("volume").value ? 0 : previousVolume);
    $("volume").oninput = e => volume(+e.target.value / 100);
    for (const id of ["loop", "near", "from", "to", "reset"]) $(id).onclick = () => move(id);
    $("seek").oninput = e => {
      const value = Number(e.target.value);
      if (group) { dragging = true; stop(); }
      move("seek", value);
    };
    $("seek").onchange = () => {
      if (dragging && ready && !group) start();
      dragging = false;
    };
    $("jump").onsubmit = e => {
      e.preventDefault();
      const parts = $("stamp").value.trim().match(/^(?:(\d+)[:：])?(\d+(?:\.\d+)?)$/);
      const at = parts && 60 * Number(parts[1] || 0) + Number(parts[2]);
      if (!parts || (parts[1] && Number(parts[2]) >= 60) || at >= length) {
        $("feedback").textContent = "请输入曲内时间，例如 1:08 或 68。";
        return;
      }
      $("stamp").blur();
      $("feedback").textContent = "";
      move("seek", at);
    };
    $("copy").onclick = async () => {
      const url = new URL("./", location.href);
      if (latest) url.searchParams.set("mode", mode);
      else if (studio && !blind) url.searchParams.set("blind", "0");
      url.searchParams.set("song", song);
      url.searchParams.set("track", track);
      url.searchParams.set("at", (looping ? lo : position()).toFixed(3));
      if (looping) url.searchParams.set("end", hi.toFixed(3));
      try {
        await navigator.clipboard.writeText(url.href);
        $("feedback").textContent = looping ? "已复制循环区间" : "已复制当前位置";
      } catch { $("feedback").textContent = url.href; }
    };
    document.addEventListener("keydown", keys);
    new ResizeObserver(resize).observe(wave);
  }
  function spots() {
    const bar = $("auditionSpots");
    bar.replaceChildren();
    bar.hidden = true;
    if (!studio || !ready) return;
    // Same windows in either order, in both dry and mixed pairs. No winner labels.
    const classicPoints = [
      [[174.76,"高音"],[209.36,"字头"]],
      [[28.12,"过渡"],[116.36,"字头"],[208.44,"过渡"],[244.11,"高音"]]
    ];
    const previousPoints = [
      [[94.66,"高音"],[209.95,"字头"]],
      [[28.12,"过渡"],[73.41,"字头"],[118.18,"高音"],[209.70,"过渡"]]
    ];
    // The original onset study used the same master, beginning at 202 s.
    const gPoints = [
      [[206.69,"开"],[210.82,"记"],[217.14,"很"]],
      [[167.93,"弱唱"],[178.21,"过渡"],[230.96,"尾音"]],
      [[94.66,"高音"],[174.76,"高音"],[209.95,"字头"]],
      [[28.12,"过渡"],[73.41,"字头"],[118.18,"高音"],[209.70,"过渡"]]
    ];
    const points = (latest ? gPoints : current ? classicPoints : previousPoints)[song];
    const hint = document.createElement("span");
    hint.textContent = "循环 10 秒";
    bar.append(hint);
    for (const [t,kind] of points) {
      if (t + 7 > length) continue;
      const button = document.createElement("button");
      button.textContent = kind + " " + time(t);
      button.onclick = () => {
        if (!ready) return;
        move("spot", t);
        if (!group) play();
      };
      bar.append(button);
      bar.hidden = false;
    }
  }
  function loading(busy) {
    ready = !busy;
    spots();
    $("workspace").setAttribute("aria-busy", busy);
    $("notice").hidden = !busy;
    $("retry").hidden = true;
    for (const control of document.querySelectorAll(".deck button, .deck input, .vote button, #jump input, #jump button")) {
      if (!control.dataset.track && !control.dataset.mode && control.id !== "retry") control.disabled = busy;
    }
    render();
    if (ready) transport();
  }

  function updateTabs() {
    document.documentElement.dataset.songIndex = String(song);
    if (studio && !latest) document.querySelector(".heading img.cover").src = song ? "/nocturne.svg" : "/romance.svg";
    const name = songs[song].querySelector("span");
    const dry = track === "dry";
    $("title").textContent = name.firstChild.data;
    $("meta").textContent = name.querySelector("small").textContent + "　·　升 7 半音";
    $("voteTitle").textContent = dry ? "干声偏好" : "混音偏好";
    $("detail").textContent = dry ? "按 X 键原位切换。两版干声按整曲匹配响度。" : "按 X 键原位切换。两版共用分声部移调伴奏和整曲混音。";
    if (latest) {
      const compression = mode === "compression";
      document.querySelector(".heading img.cover").src = ["/shore.svg","/friends.svg","/romance.svg","/nocturne.svg"][song];
      modes.forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === mode));
      tracks.find(b => b.dataset.track === "dry").hidden = compression;
      $("trackKeys").hidden = compression;
      if (mode === "final" && !dry) $("detail").textContent = "共用分声部移调伴奏，对比两套人声模型及压缩设置。";
      if (compression) $("detail").textContent = "同一份干声与伴奏，比较单级压缩和双级压缩。";
      $("advice").textContent = compression
        ? "两版共用同一条干声。循环听一句，注意字头冲击、呼吸和尾音的轻重。按 X 原位切换。"
        : "先用干声比较弱字和高音起声，再切回混音。切换对照方式时保留进度和循环区间，每组独立随机编号。";
    }
    $("feedback").textContent = "";
    songs.forEach((b, i) => b.setAttribute("aria-pressed", song === i));
    tracks.forEach(b => b.setAttribute("aria-pressed", track === b.dataset.track));
  }

  async function loadPair(nextSong, nextTrack, retry = false, nextMode = mode) {
    if (nextMode === "compression") nextTrack = "mix";
    if (song === nextSong && track === nextTrack && mode === nextMode && !retry) return;
    const first = song === undefined;
    restart = !!group || dragging || (!ready && restart);
    dragging = false;
    stop();
    request?.abort();
    request = new AbortController();
    const {signal} = request;
    if (nextSong !== song && !first) {
      offset = lo = 0;
      hi = length = 1;
      looping = deepLink = false;
      lastOrder = null;
      if (studio && !latest) blind = trials.has(nextSong) || (blindEntry && !revealed.has(nextSong));
      order = blind && !studio && Math.random() < .5 ? [...versions].reverse() : versions;
      if (blind) selected = order[0];
    }
    if (latest && (nextSong !== song || nextMode !== mode || retry)) {
      if (!blind || retry) trials.delete(trialKey());
      mode = nextMode;
      order = versions = pairs[mode];
      blind = true;
      lastOrder = null;
      selected = order[0];
    }
    song = nextSong;
    track = nextTrack;
    audio = preference = null;
    hideVote = blind;
    updateTabs();
    loading(true);
    $("choice").textContent = "";
    $("stamp").value = "";
    $("elapsed").textContent = time(offset);
    $("length").textContent = "–";
    peaks.fill(0);
    paint();
    try {
      const buffers = {}, revision = [];
      if (current && !checkedServer) {
        // A running older Python process can serve new static files at /listen/
        // while still backing the route with E/F. Never label its F as classic.
        const about = await fetch("/api/about", {signal, cache:"no-store"});
        if (!about.ok || (await about.json()).studio09 !== true) {
          throw Error("这是旧版工作室。请双击「tomorin_sing.bat」，从新窗口打开网络原版对照。");
        }
        if (signal.aborted) return;
        checkedServer = true;
      }
      const key = trialKey();
      if (studio && (blind || latest) && !trials.has(key)) {
        $("loading").textContent = "正在核对音轨并随机编号…";
        const trial = await trialRequest("start", latest ? {song, mode} : {song}, signal);
        if (signal.aborted) return;
        trials.set(key, {token:trial.token, votes:new Map()});
      }
      const trial = studio && (blind || latest) ? trials.get(key) : null;
      const decoder = new OfflineAudioContext(2, 1, rate);
      // Decode sequentially. Aborting fetch cannot cancel decodeAudioData;
      // only a current, complete pair may update the display or start playing.
      for (const id of trial?.order || versions) {
        $("loading").textContent = "正在读取" + (track === "dry" ? "干声" : "混音") + " " + (revision.length + 1) + " / 2…";
        const base = trial ? "./trial/" + trial.token + "/" + (revision.length + 1) : "./audio/" + song + "/" + id;
        const response = await fetch(base + "_" + track + ".wav", {signal, cache:"no-store"});
        if (signal.aborted) return;
        if (trial && response.status === 404) {
          trials.delete(key);
          throw Error("本轮盲听已过期。点击重试重新编号。");
        }
        if (!response.ok) throw Error(response.status === 409 ? "音轨已更新，请重启试听服务。" : "音轨读取失败，请重试。");
        revision.push(response.headers.get("X-Audio-Revision"));
        const raw = await response.arrayBuffer();
        if (signal.aborted) return;
        buffers[id] = await decoder.decodeAudioData(raw);
        if (signal.aborted) return;
      }
      const reference = buffers[versions[0]];
      if (reference.length !== buffers[versions[1]].length) throw Error("两版时长不同，无法同步播放。");
      if (latest && (!revision[0] || revision[0] !== revision[1])) throw Error("音轨版本不同，请刷新重试。");
      audio = buffers;
      for (const id of versions) measure(audio[id]);
      const top = Math.max(...peaks) || 1;
      for (let i = 0; i < peaks.length; i++) peaks[i] = .94 * Math.sqrt(peaks[i] / top);
      // The server enforces the exact same timeline across both tracks.
      if (length === 1) hi = reference.duration;
      length = reference.duration;
      if (deepLink) {
        const at = Number(params.get("at")), end = Number(params.get("end"));
        if (at >= 0 && at < length) {
          offset = round(at);
          if (end - at >= .25 && end <= length + .001) {
            looping = true;
            lo = offset;
            hi = Math.min(length, round(end));
          }
        }
        deepLink = false;
      }
      $("seek").max = length;
      $("length").textContent = time(length);
      voteKey = [namespace, key, track, ...revision].join(".");
      if (trial && blind) {
        preference = trial.votes.get(voteKey) || null;
        hideVote = !preference;
      } else preference = recall(voteKey);
      loading(false);
      if (restart) start();
      restart = false;
    } catch (error) {
      if (signal.aborted) return;
      restart = false;
      $("workspace").setAttribute("aria-busy", false);
      $("loading").textContent = error.message || "整曲读取失败，请重试。";
      $("retry").hidden = false;
    }
  }
  connect();
  const firstMode = latest && modes.some(b => b.dataset.mode === params.get("mode")) ? params.get("mode") : "final";
  loadPair(Math.max(initial, 0), params.get("track") === "dry" ? "dry" : "mix", false, firstMode);
})();
