// Run after the parent task verifies and serves the released W/X WAVs.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.ARCH_BROWSER, headless: true, chromiumSandbox: true,
    args: ["--mute-audio", "--disable-gpu", "--disable-background-networking"],
  });
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 860}});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.addInitScript(() => {
      window.trials = [];
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function (...args) {
        window.trials.push([this.buffer.length, ...args]);
        return start.apply(this, args);
      };
    });
    const ready = () => page.waitForSelector("#play:enabled");
    const pressed = id => page.getAttribute(id, "aria-pressed");
    const checkLoop = async count => {
      const trials = await page.evaluate(() => window.trials);
      assert.equal(trials.length, count);
      assert.deepEqual(trials.at(-2), trials.at(-1));
      assert.equal(trials.at(-1)[0], 44100 * 4);
      assert.equal(trials.at(-1)[2], 0);
    };
    const checkBlind = async () => {
      assert.equal(await pressed("#blind"), "true");
      assert(!await page.isVisible("#downloads"));
      assert(!await page.isVisible("#arms"));
      assert.deepEqual(await page.locator("#sides .side span").allTextContents(), ["盲听", "盲听"]);
      for (const name of await page.locator("#spots button span").allTextContents()) {
        assert.match(name, /^片段 \d+$/);
      }
    };
    await page.goto("http://127.0.0.1:17919/?song=0&at=37.7&arm=X&blind=1");
    await ready();
    await checkBlind();
    assert.equal(await page.textContent("#interval"), "00:36.10 – 00:40.10");
    assert(await page.isVisible("#again"));
    await page.click("#play");
    await page.keyboard.press("x");
    assert.equal(await pressed("#b"), "true");
    await checkLoop(2);
    await page.keyboard.press("r");
    await checkLoop(4);
    assert.equal(await pressed("#b"), "true");
    await page.keyboard.press("c");
    await checkLoop(6);
    assert.equal(await pressed("#a"), "true");
    await page.click("#blind");
    assert(await page.isVisible("#downloads"));
    assert(await page.isVisible("#arms"));
    assert.equal(await pressed("#a"), "true");
    assert.deepEqual(await page.locator("#arms em").allTextContents(), ["01", "02"]);
    const names = ["基础气声", "自适应气声"];
    assert.deepEqual(await page.locator("#downloads a").allTextContents(), names);
    assert.deepEqual(await page.locator("#sides .side span").allTextContents().then(xs => xs.sort()), [...names].sort());
    for (const [j, name] of names.entries()) {
      assert((await page.getAttribute("#file" + j, "download")).endsWith(" +7 " + name + ".wav"));
    }
    await page.click("#loop");
    assert.equal(await page.textContent("#interval"), "整曲");
    assert(!await page.isVisible("#again"));
    await page.click("#play"); // pause after leaving the loop
    assert.equal(await page.locator("#songs button").count(), 4);
    for (let i = 0; i < 4; i++) {
      if (i) await page.locator("#songs button").nth(i).click();
      await ready();
      assert.equal(await page.getAttribute("#file0", "href"), i + "/W.wav");
      assert.equal(await page.getAttribute("#file1", "href"), i + "/X.wav");
      if (i) assert.equal(await pressed("#arms button:first-child"), "true");
      assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
      await page.click("#play");
      const pair = await page.evaluate(() => window.trials.slice(-2));
      assert.deepEqual(pair[0], pair[1]);
      assert(pair[0][0] > 60 * 44100);
      const count = await page.evaluate(() => window.trials.length);
      for (const [j, name] of names.entries()) {
        await page.locator("#arms button").nth(j).click();
        assert.equal(await page.textContent('#arms button[aria-pressed=true]'), "0" + (j + 1) + name);
        const selected = await page.textContent('#sides button[aria-pressed=true] span');
        assert.equal(selected, name);
        assert.equal("下载" + selected, await page.getAttribute("#file" + j, "title"));
      }
      assert.equal(await page.evaluate(() => window.trials.length), count);
      await page.click("#play");
      const spots = page.locator("#spots button");
      if (await spots.count()) {
        const original = await page.locator("#spots button span").allTextContents();
        await spots.first().click();
        assert.equal(await pressed("#loop"), "true");
        await page.click("#blind");
        assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
        await checkBlind();
        await page.click("#blind");
        assert.deepEqual(await page.locator("#spots button span").allTextContents(), original);
        await spots.first().click();
        assert.equal(await page.textContent("#interval"), "整曲");
      }
      console.log(await page.textContent("#title"), await page.textContent("#end"), names.join(" / "));
    }
    for (const width of [375, 780, 1280]) {
      await page.setViewportSize({width, height: 850});
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
