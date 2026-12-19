// Optional test runner for test_arch_listen.py, using local prerecorded fixtures.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
(async () => {
  const browser = await chromium.launch({executablePath: process.env.ARCH_BROWSER,
    headless:true, chromiumSandbox:true, args:["--disable-gpu","--mute-audio","--disable-background-networking"]});
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1200,height:820}});
    const errors = [];
    page.on("pageerror", e => { console.error(e); errors.push(e.message); });
    page.setDefaultTimeout(6000);
    await page.goto(process.argv[2]);
    await page.waitForSelector("#play:enabled");
    assert.equal(await page.locator("#takes small:visible").count(), 0);
    const order = await page.evaluate(() => song.session.order);
    await page.keyboard.press("Space");
    await page.waitForFunction(() => position() > .4);
    await page.keyboard.press("3");
    await page.waitForFunction(() => selected === 2 && tracks[2].volume > .7 && position() > .45);
    const times = await page.evaluate(() => tracks.map(a => a.currentTime));
    assert.ok(Math.max(...times)-Math.min(...times) < .08);
    await page.keyboard.press("Space");
    await page.click("#prefer");
    await page.reload();
    await page.waitForSelector("#play:enabled");
    assert.deepEqual(await page.evaluate(() => song.session.order),order);
    assert.equal(await page.locator("#choice").textContent(),"你选择了 C");
    await page.click("#show");
    assert.equal(await page.locator("#takes small:visible").count(),4);
    await page.click("#next");
    await page.click("#tie");
    assert.equal(await page.locator("#takes small:visible").count(),0);
    assert.equal(await page.locator("#progress").evaluate(e => e.value),2);
    const [download] = await Promise.all([page.waitForEvent("download"),page.click("#export")]);
    const records = JSON.parse(require("fs").readFileSync(await download.path(),"utf8"));
    assert.equal(records[0].choice,"C");
    assert.equal(records[0].version,records[0].order[2]);
    assert.equal(records[1].choice,"tie");
    await page.setViewportSize({width:375,height:800});
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
