// Optional acceptance check once the local H/J archive has been published on 17879.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.ARCH_BROWSER, headless: true, chromiumSandbox: true,
    args: ["--disable-gpu","--mute-audio","--disable-background-networking"]
  });
  const errors = [];
  try {
    for (const offline of [false,true]) {
      const page = await browser.newPage({viewport:{width:1280,height:850},offline});
      page.setDefaultTimeout(45000);
      page.on("pageerror", e => {errors.push(e.message);console.error(e.message)});
      const file = path.resolve("输出/H与J伴奏升调等响对照.html");
      const src = offline ? pathToFileURL(file).href : "http://127.0.0.1:17879/";
      await page.goto(src+"?song=4&at=8.78", {timeout:90000});
      await page.waitForSelector("#play:enabled");
      assert.equal(await page.textContent("#title"),"搁浅");
      assert.ok(Math.abs(Number(await page.inputValue("#seek"))-7.78)<.05);
      assert.equal(await page.locator("#songs button").count(),8);
      assert.equal(await page.locator("#quick button").count(),5);
      const now = async label => assert.ok((await page.textContent("#now")).includes(label),label);
      await now("只听伴奏");
      await now("保留鼓点");
      await page.click("#play");
      const seekAfter = async t => page.waitForFunction(n=>Number(document.querySelector("#seek").value)>n,t);
      await seekAfter(8.0);
      for (const [key,text] of [["x","分声部升调"],["g","原调伴奏"],["g","分声部升调"],
                              ["m","完整混音"],["h","保留鼓点"],["r","原曲参考"],
                              ["r","完整混音"],["j","分声部升调"],["i","只听伴奏"]]) {
        await page.keyboard.press(key);
        await now(text);
      }
      await seekAfter(9.3);
      await page.waitForFunction(()=>Number(document.querySelector("#seek").value)<8.3);
      await page.click("#blind");
      assert.equal(await page.locator("#versions button:visible").count(),2);
      await now("版本 1");
      await page.click("#swap");
      await now("版本 2");
      await page.keyboard.press("m");
      await now("版本 2");
      await now("完整混音");
      await page.click("#blind");
      await page.keyboard.press("i");
      await page.locator("#quick button").filter({hasText:"晴天"}).click();
      await page.waitForSelector('#play:enabled');
      assert.equal(await page.textContent("#title"),"晴天");
      const t = Number(await page.inputValue("#seek"));
      assert.ok(t>=3.18 && t<=5.2,t.toString());
      await page.setViewportSize({width:390,height:840});
      assert.ok(await page.evaluate(()=>document.body.scrollWidth <= innerWidth));
      console.log(offline?"offline":"server", "H/J band, mix, references, 2s loop, blind, quick links, mobile passed");
      await page.close();
    }
    assert.deepEqual(errors,[]);
  } finally { await browser.close() }
})().catch(e=>{console.error(e);process.exitCode=1});
