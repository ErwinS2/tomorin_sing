// Exercise the browser script locally, with no model, service or persisted votes.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = name => fs.readFileSync(path.join(__dirname, "../studio", name), "utf8");
const script = new vm.Script(read("compare.js"), {filename:"compare.js"});
const html = read("compare.html");
const flush = () => new Promise(resolve => setImmediate(resolve));
const rows = (count = 43, prefix = "") => Array.from({length:count}, (_, i) => ({
  artist:"歌手", title:"歌曲" + (i + 1), pitch:5, start:i,
  tracks:[0,1,2,3].map(n => ({id:prefix + i + "-" + n}))
}));

class Element {
  constructor(tag) {
    this.tag = tag;
    this.value = "";
    this.children = [];
    this.classList = {toggle() {}};
    this.clientWidth = this.clientHeight = 0;
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(k, v) { this[k] = v; }
  querySelector(selector) {
    return this.children.find(c => c.tag === selector || "." + c.className === selector ||
      (selector === "button:enabled" && c.tag === "button" && !c.disabled));
  }
  getContext() { return {setTransform() {}}; }
  blur() {}
  click() { if (!this.disabled) this.onclick(); }
  close() { this.open = false; }
  showModal() { this.open = true; }
}

async function page(data, query = "", storage = new Map()) {
  const el = Object.fromEntries([...html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"[^>]*>/g)]
    .map(([raw, tag, id]) => [id, Object.assign(new Element(tag), {hidden:raw.includes(" hidden")})]));
  el.progress.max = Number(html.match(/id="progress"[^>]*max="(\d+)"/)[1]);
  const location = new URL("http://127.0.0.1/compare" + query);
  const requests = [];
  const state = {el, data, location, requests, storage};
  const context = vm.createContext({
    document:{getElementById:id => el[id], createElement:tag => new Element(tag),
              querySelectorAll:() => [], addEventListener() {}},
    window:{addEventListener() {}}, location, history:{replaceState(a,b,url) { location.href = url.href; }},
    localStorage:{getItem:key => storage.get(key) ?? null, setItem:(k,v) => storage.set(k,v)},
    setTimeout() {}, clearTimeout() {}, setInterval(fn) { state.poll = fn; },
    URL, URLSearchParams, AbortController, cancelAnimationFrame() {},
    matchMedia:() => ({matches:false}), ResizeObserver:class {observe() {}},
    AudioContext:class {
      createGain() { return {gain:{},connect(){}}; }
      decodeAudioData(id) { return {duration:16, id}; }
    },
    async fetch(url, options) {
      if (url === "/api/duels") return {ok:true, json:async () => state.data};
      if (url.startsWith("/audio/")) {
        if (state.audioWait) await state.audioWait;
        return {ok:true, arrayBuffer:async () => url.slice(7)};
      }
      const {ids} = JSON.parse(options.body);
      requests.push({url, ids, signal:options.signal});
      if (state.revealWait) await state.revealWait;
      const labels = Object.fromEntries(ids.map(id => [id, url + "_" + id]));
      return {ok:true, json:async () => labels};
    }
  });
  state.inspect = code => vm.runInContext(code, context);
  script.runInContext(context);
  await flush();
  assert.equal(el.offline.hidden, true);
  return state;
}

test("empty and partial batches never displace an ongoing audition", async () => {
  const state = await page({models5:[], retrain5:[]});
  const {el, poll} = state;
  assert.ok(el.workspace.hidden);
  const partial = rows();
  partial[0].pitch = 12;
  partial[1].tracks[0] = partial[1].tracks[1];
  state.data = {models5:rows(), retrain5:partial};
  poll(); await flush();
  assert.equal(el.models5["aria-pressed"], "true");
  assert.equal(el.retrain5.textContent, "本轮 · 41 首");
  state.data.retrain5 = rows();
  poll(); await flush();
  assert.equal(el.models5["aria-pressed"], "true");
  assert.match(el.notice.textContent, /已就绪/);
  assert.equal((await page(state.data)).el.retrain5["aria-pressed"], "true");
  assert.equal((await page(state.data, "?set=models5")).el.models5["aria-pressed"], "true");
  const partialOnly = await page({retrain5:rows(3)});
  assert.equal(partialOnly.el.queue.children.length, 3);
  const requested = await page({models5:rows(), retrain5:rows(7)}, "?set=retrain5");
  assert.equal(requested.el.queue.children.length, 7);
});

test("song deep links open only an exact, playable match and never vote, reveal or play", async () => {
  const data = {models5:rows(), retrain5:rows()};
  for (const batch of Object.values(data)) {
    batch[0].title = "可惜没如果（现场）";
    batch[3].title = "可惜没如果";
  }
  const prior = await page(data);
  prior.el.queue.children[12].click(); await flush();
  const link = "?set=retrain5&song=" + encodeURIComponent("可惜没如果");
  const {el, inspect, requests, location} = await page(data, link, prior.storage);
  assert.equal(el.song.textContent, "可惜没如果");
  assert.equal(el.queue.children[3]["aria-current"], "true");
  assert.equal(el.queue.children.length, 43);
  assert.equal(inspect("group"), null);
  assert.equal(inspect("active.session.vote"), null);
  assert.equal(inspect("active.session.open"), false);
  assert.equal(requests.length, 0);
  el.next.click(); await flush();
  el.refresh.click(); await flush();
  assert.equal(el.song.textContent, "歌曲5");
  el.models5.click(); await flush();
  assert.equal(location.search, "?set=models5");
  assert.equal(el.song.textContent, "可惜没如果（现场）");
  el.retrain5.click(); await flush();
  assert.equal(el.song.textContent, "歌曲5");
  const missing = await page(data, "?set=retrain5&song=可惜", prior.storage);
  assert.equal(missing.el.song.textContent, "歌曲5");
  data.retrain5[3].tracks.pop();
  assert.equal((await page(data, link, prior.storage)).el.song.textContent, "歌曲5");
});

test("existing preferences, search, reveal and statistics stay separate even with identical IDs", async () => {
  const data = {models5:rows(), retrain5:rows()};
  const key = JSON.stringify(["歌手", "歌曲1", 0, 5, ["0-0","0-1","0-2","0-3"]]);
  const old = JSON.stringify({order:["0-2","0-3","0-1","0-0"],vote:1,open:false});
  const store = new Map([["tomori.models5.v1." + key, old]]);
  const {el, requests, location} = await page(data, "", store);
  assert.equal(el.progress.value, 0);
  el.prefer.click();
  el.show.click(); await flush();
  assert.equal(requests[0].url, "/api/reveal-retrain5");
  assert.ok(el.now.textContent.includes("reveal-retrain5"));
  assert.equal(store.get("tomori.models5.v1." + key), old);
  el.models5.click(); await flush();
  assert.equal(location.search, "?set=models5");
  assert.equal(el.progress.value, 1);
  assert.ok(!el.now.textContent.includes("reveal-"));
  el.search.value = "歌手 歌曲43";
  el.search.oninput();
  assert.equal(el.queue.children.length, 1);
  el.search.onkeydown({key:"Enter"}); await flush();
  assert.equal(el.song.textContent, "歌曲43");
  el.tie.click();
  el.stats.click();
  el.showAll.click(); await flush();
  assert.equal(requests[1].url, "/api/reveal-models5");
  assert.equal(requests[1].ids.length, 8);
  assert.equal(el.bars.children.at(-1).children[1].textContent, "1 首");
  el.cancel.click();
  el.retrain5.click(); await flush();
  assert.equal(el.progress.value, 1);
  assert.ok(el.bars.hidden || !el.dialog.open);
  const reloaded = await page(data, "", store);
  assert.equal(reloaded.el.progress.value, 1);
  reloaded.el.stats.click();
  assert.equal(reloaded.el.bars.children.at(-1).children[1].textContent, "0 首");
});

test("architecture links, votes and last songs cannot change either older round", async () => {
  const data = {models5:rows(),retrain5:rows(),arch1:rows(8),arch2:rows(6)};
  const old = await page(data);
  assert.equal(old.el.retrain5["aria-pressed"], "true");
  assert.equal(old.el.arch1.textContent,"架构一 · 8 首");
  const state = await page(data,"?set=arch1&song="+encodeURIComponent("歌曲4"));
  const {el,storage,requests,inspect,location} = state;
  assert.equal(el.song.textContent,"歌曲4");
  assert.match(el.meta.textContent,/音高与能量/);
  el.prefer.click();
  el.show.click(); await flush();
  assert.equal(requests[0].url,"/api/reveal-arch1");
  el.arch2.click(); await flush();
  assert.equal(location.search,"?set=arch2");
  assert.equal(el.progress.value,0);
  assert.match(el.meta.textContent,/分层、检索与声源/);
  el.next.click(); await flush();
  el.tie.click();
  el.show.click(); await flush();
  assert.equal(requests[1].url,"/api/reveal-arch2");
  el.models5.click(); await flush();
  assert.equal(el.progress.value,0);
  el.retrain5.click(); await flush();
  assert.equal(el.progress.value,0);
  el.arch1.click(); await flush();
  assert.equal(el.song.textContent,"歌曲4");
  assert.equal(inspect("active.session.vote"),0);
  const restored = await page(data,"?set=arch2",storage);
  assert.equal(restored.el.song.textContent,"歌曲2");
  assert.equal(restored.inspect("active.session.vote"),"tie");
});

test("an empty architecture link waits and an expanding playlist preserves the selected phrase", async () => {
  const data = {models5:rows(),retrain5:rows(),arch1:rows(),arch2:[]};
  const {el,poll,inspect} = await page(data,"?set=arch2");
  assert.ok(el.workspace.hidden);
  assert.match(el.waitingTitle.textContent,/架构二/);
  data.arch2 = rows(3,"new");
  poll(); await flush();
  assert.equal(el.queue.children.length,3);
  el.next.click(); await flush();
  el.tie.click();
  inspect("offset = 3.75; selected = 2");
  data.arch2 = rows(43,"new");
  poll(); await flush();
  assert.equal(el.queue.children.length,43);
  assert.equal(el.song.textContent,"歌曲2");
  assert.equal(el.progress.value,1);
  assert.equal(inspect("position()"),3.75);
  assert.equal(inspect("selected"),2);
});

test("late audio and reveal responses do not leak into another round", async () => {
  const state = await page({models5:rows(43, "old"), retrain5:rows(43, "new")});
  const {el, requests, inspect} = state;
  let finishReveal, finishAudio;
  state.revealWait = new Promise(resolve => { finishReveal = resolve; });
  el.tie.click();
  el.show.click();
  state.audioWait = new Promise(resolve => { finishAudio = resolve; });
  el.models5.click();
  assert.ok(requests[0].signal.aborted);
  state.audioWait = null;
  el.retrain5.click(); await flush();
  finishReveal(); finishAudio(); await flush();
  assert.ok(inspect('buffers.every(b => b.id.startsWith("new"))'));
  assert.equal(el.show.hidden, false);
  assert.equal(el.show.disabled, false);
  assert.equal(el.progress.value, 1);
  el.models5.click(); await flush();
  assert.equal(el.progress.value, 0);
  assert.ok(inspect('buffers.every(b => b.id.startsWith("old"))'));
});
