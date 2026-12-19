(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const buttons = [...$("versions").querySelectorAll("button")];
  const versions = ["H", "K"], titles = {H: "人声融合", K: "整曲混音"};
  const rate = 44100, audio = {}, revision = [];
  const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
  const round = t => Math.round(rate * t) / rate;
  const pad = n => String(n).padStart(2, "0");
  function time(t) {
    const tenths = Math.round(t * 10);
    return pad(Math.floor(tenths / 600)) + ":" + pad(Math.floor(tenths / 10) % 60) + "." + tenths % 10;
  }
  let selected = "H", order = versions, blind = false, lastOrder = null;
  let preference = null, voteKey, hideVote = false;
  let ctx, master, group, frame, offset = 0, length, previousVolume = .72;
  let looping = false, lo = 0, hi;

  function label(id) {
    if (blind) return "版本 " + (order.indexOf(id) + 1);
    const slot = lastOrder ? "（盲听 " + (lastOrder.indexOf(id) + 1) + "）" : "";
    return titles[id] + slot;
  }
  function render() {
    buttons.forEach((button, i) => {
      button.firstElementChild.hidden = !blind;
      button.firstElementChild.textContent = blind ? i + 1 : "";
      button.lastElementChild.textContent = blind ? "盲听版" : titles[order[i]];
      button.setAttribute("aria-pressed", order[i] === selected);
    });
    $("now").textContent = label(selected);
    $("blind").textContent = blind ? "揭晓版本" : lastOrder ? "重新盲听" : "随机盲听";
    $("blind").setAttribute("aria-pressed", blind);
    $("swap").textContent = blind ? "切换 1 / 2" : "切换混音";
    const choice = hideVote ? null : preference;
    $("choice").textContent = choice === "tie" ? "已选 · 听不出差别"
      : choice ? "已选 · " + label(choice)
      : blind ? "两个编号已随机分配。选择喜欢的一版，再揭晓版本。"
      : "可以先听完整首，再循环比较同一句。";
    $("prefer").textContent = choice === selected ? "已选当前版本" : "更喜欢" + (blind ? label(selected) : "当前版本");
    $("prefer").setAttribute("aria-pressed", choice === selected);
    $("tie").setAttribute("aria-pressed", choice === "tie");
    $("undo").disabled = !choice;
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
  function toggleBlind() {
    blind = !blind;
    hideVote = blind;
    if (blind) {
      order = Math.random() < .5 ? ["K", "H"] : versions;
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
    try {
      if (value) localStorage.setItem(voteKey, value);
      else localStorage.removeItem(voteKey);
    } catch { $("voteStorage").textContent = "偏好仅在当前页面有效。"; }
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
      draw.fillStyle = x < cursor ? "#86eed0" : "#688a99";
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
    try {
      if (!ctx) {
        ctx = new AudioContext({sampleRate: rate});
        master = ctx.createGain();
        master.gain.value = $("volume").value / 100;
        master.connect(ctx.destination);
      }
      await ctx.resume();
      if (!group) start();
    } catch {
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
    if (event.target === $("volume") && k.startsWith("arrow")) return;
    if (k === " ") { if (!event.repeat) play(); }
    else if (k === "x") $("swap").click();
    else if (k === "1" || k === "2") choose(order[Number(k) - 1]);
    else if (!blind && (k === "h" || k === "k")) choose(k.toUpperCase());
    else if (k === "arrowleft" || k === "arrowright") move("seek", position() + (k === "arrowleft" ? -5 : 5));
    else if (k === "l") move("loop");
    else if (k === "[") move("from");
    else if (k === "]") move("to");
    else if (k === "escape") move("reset");
    else return;
    event.preventDefault();
  }
  function connect() {
    buttons.forEach((b, i) => b.onclick = () => choose(order[i]));
    $("swap").onclick = () => choose(selected === "H" ? "K" : "H");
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
    let resume = false;
    $("seek").oninput = e => {
      const value = Number(e.target.value);
      if (group) { resume = true; stop(); }
      move("seek", value);
    };
    $("seek").onchange = () => {
      if (resume && !group) start();
      resume = false;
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
      const url = new URL("/", location.href);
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
  async function setup() {
    const decoder = new OfflineAudioContext(2, 1, rate);
    // Decode sequentially so only one WAV transfer buffer is needed at a time.
    for (const id of versions) {
      $("loading").textContent = "正在读取整曲 " + (revision.length + 1) + " / 2…";
      const response = await fetch("./" + id + ".wav");
      if (!response.ok) throw new Error(response.status === 409 ? "音轨已更新，请重启试听服务。" : "音轨读取失败，请刷新重试。");
      revision.push(response.headers.get("X-Audio-Revision"));
      audio[id] = await decoder.decodeAudioData(await response.arrayBuffer());
      measure(audio[id]);
    }
    if (audio.H.length !== audio.K.length) throw new Error("两版时长不同，无法同步播放。");
    const top = Math.max(...peaks) || 1;
    for (let i = 0; i < peaks.length; i++) peaks[i] = .94 * Math.sqrt(peaks[i] / top);
    length = hi = audio.H.duration;
    $("seek").max = length;
    $("length").textContent = time(length);
    const params = new URL(location.href).searchParams;
    const at = Number(params.get("at")), end = Number(params.get("end"));
    if (at >= 0 && at < length) {
      offset = round(at);
      if (end - at >= .25 && end <= length + .001) {
        looping = true;
        lo = offset;
        hi = Math.min(length, round(end));
      }
    }
    voteKey = "xiaodeng.whole.v1." + revision.join(".");
    try {
      const saved = localStorage.getItem(voteKey);
      if ([...versions, "tie"].includes(saved)) preference = saved;
    } catch { $("voteStorage").textContent = "偏好仅在当前页面有效。"; }
    $("workspace").hidden = false;
    $("loading").hidden = true;
    connect();
    render();
    resize();
    transport();
  }
  setup().catch(error => {
    $("loading").hidden = false;
    $("loading").textContent = error.message || "整曲读取失败，请刷新重试。";
  });
})();
