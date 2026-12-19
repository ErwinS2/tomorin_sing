// Exercise the final listening page and its exact masters. The app runs separately.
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
    const checkPair = async count => {
      const trials = await page.evaluate(() => window.trials);
      assert.equal(trials.length, count);
      assert.deepEqual(trials.at(-2), trials.at(-1));
      assert.equal(trials.at(-1)[0], 44100 * 4);
      assert.equal(trials.at(-1)[2], 0);
    };
    await page.goto("http://127.0.0.1:17918/?song=0&at=37.7&arm=W&blind=1");
    await ready();
    assert.equal(await pressed("#blind"), "true");
    assert.equal(await page.textContent("#interval"), "00:36.10 – 00:40.10");
    assert(!await page.isVisible("#downloads"));
    assert(!await page.isVisible("#arms"));
    assert(await page.isVisible("#again"));
    assert.deepEqual(await page.locator("#sides .side span").allTextContents(), ["盲听", "盲听"]);
    for (const label of await page.locator("#spots button span").allTextContents()) {
      assert.match(label, /^片段 \d+$/);
    }
    await page.click("#play");
    await page.keyboard.press("x");
    assert.equal(await pressed("#b"), "true");
    await checkPair(2);
    await page.keyboard.press("r");
    await checkPair(4);
    assert.equal(await pressed("#b"), "true");
    await page.keyboard.press("c");
    await checkPair(6);
    assert.equal(await pressed("#a"), "true");
    await page.click("#blind");
    assert(await page.isVisible("#downloads"));
    assert(await page.isVisible("#arms"));
    assert.equal(await pressed("#a"), "true");
    assert.equal(await page.getAttribute("#file1", "href"), "0/W.wav");
    await page.click("#loop");
    assert.equal(await page.textContent("#interval"), "整曲");
    assert(!await page.isVisible("#again"));
    await page.click("#play"); // pause
    const badges = await page.locator("#arms em").allTextContents();
    assert.deepEqual(badges, badges.length === 1 ? ["01"] : ["01", "02"]);
    const variants = badges.length === 1 ? ["W"] : ["W", "B"];
    assert.equal(await page.textContent("#file0"), "咬字与声区");
    assert.equal(await page.textContent("#file1"), "基础气声");
    assert.equal(await page.locator("#songs button").count(), 4);
    for (let i = 0; i < 4; i++) {
      if (i) await page.locator("#songs button").nth(i).click();
      await ready();
      for (const [index, arm] of variants.entries()) {
        await page.locator("#arms button").nth(index).click();
        await ready();
        assert.equal(await page.getAttribute("#file0", "href"), i + "/G.wav");
        assert.equal(await page.getAttribute("#file1", "href"), i + "/" + arm + ".wav");
        assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
        await page.click("#play");
        const pair = await page.evaluate(() => window.trials.slice(-2));
        assert.deepEqual(pair[0], pair[1]);
        assert(pair[0][0] > 60 * 44100);
        await page.click("#play");
      }
      const spots = page.locator("#spots button");
      if (await spots.count()) {
        await spots.first().click();
        assert.equal(await pressed("#loop"), "true");
        await page.click("#blind");
        assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
        assert.equal(await pressed("#a"), "true");
        await page.click("#blind");
        await spots.first().click();
        assert.equal(await page.textContent("#interval"), "整曲");
      }
      console.log(await page.textContent("#title"), await page.textContent("#end"), variants);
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
