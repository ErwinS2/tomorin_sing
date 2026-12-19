// Run against the test fixture, or manually with a local whole_listen URL.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const url = process.argv[2];
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
  const browser = await chromium.launch({headless:true, chromiumSandbox:true,
    executablePath: process.env.ARCH_BROWSER, args:["--disable-gpu", "--mute-audio", "--disable-background-networking"]});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:850}});
    page.setDefaultTimeout(14000);
    const errors = [], wav = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", r => {if (r.url().endsWith(".wav")) wav.push(r.url())});
    await page.addInitScript(() => {
      const start = AudioBufferSourceNode.prototype.start;
      window.starts = [];
      AudioBufferSourceNode.prototype.start = function(...args) {
        starts.push(args);
        return start.apply(this, args);
      };
      Math.random = () => .1;
    });
    const key = k => page.keyboard.press(k);
    const now = async () => page.textContent("#now");
    const seek = async () => Number(await page.inputValue("#seek"));
    const starts = () => page.evaluate(() => window.starts);
    const passed = t => page.waitForFunction(min => Number(document.querySelector("#seek").value) > min, t);
    await page.goto(url + "?at=3&end=4.5");
    await page.waitForSelector("#workspace:visible");
    assert.deepEqual(wav, [url + "H.wav", url + "K.wav"]);
    assert.equal(await seek(), 3);
    await page.click("#play");
    await passed(3.1);
    await key("x");
    assert.match(await now(), /整曲混音/);
    await key("1");
    assert.match(await now(), /人声融合/);
    await page.click("#blind");
    assert.equal(await now(), "版本 1");
    await key("h");
    assert.equal(await now(), "版本 1");
    await key("2");
    assert.equal(await now(), "版本 2");
    await page.click("#prefer");
    await page.click("#blind");
    assert.match(await now(), /人声融合.*盲听 2/);
    assert.match(await page.textContent("#choice"), /已选.*人声融合/);
    const times = await starts();
    assert.equal(times.length, 2);
    assert.deepEqual(times[0], times[1]);
    await passed(4);
    await page.waitForFunction(() => Number(document.querySelector("#seek").value) < 3.5);
    assert.ok((await seek()) >= 3);
    await key("Escape");
    const box = await page.locator("#seek").boundingBox();
    await page.mouse.click(box.x + box.width * .55, box.y + box.height / 2);
    const midpoint = Number(await page.getAttribute("#seek", "max")) / 2;
    await passed(midpoint);
    await key("Space");
    await page.fill("#stamp", "0:06.5");
    await key("Enter");
    assert.equal(await seek(), 6.5);
    await page.click("#near");
    assert.equal(await seek(), 2.5);
    assert.equal(await page.getAttribute("#loop", "aria-pressed"), "true");
    await key("Escape");
    await key("[");
    await key("ArrowRight");
    await key("]");
    assert.equal(await seek(), 2.5);
    assert.match(await page.textContent("#rangeStatus"), /00:02.5.*00:07.5/);
    assert.equal(wav.length, 2);
    for (const width of [960, 810, 390, 320]) {
      await page.setViewportSize({width, height:800});
      assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth), String(width));
    }
    const duration = Number(await page.getAttribute("#seek", "max"));
    await page.goto(url + "?at=" + (duration - .8));
    await page.waitForSelector("#workspace:visible");
    assert.match(await page.textContent("#choice"), /已选.*人声融合/);
    assert.equal(await page.getAttribute("#loop", "aria-pressed"), "false");
    await page.click("#play");
    await passed(duration - .2);
    await page.waitForSelector('#play[aria-label="播放"]');
    await page.click("#play");
    await passed(.05);
    assert.ok((await seek()) < 1);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
