// Opt-in, real local studio only. Uses a disposable browser profile and muted audio.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const url = (process.argv[2] || "http://127.0.0.1:17862").replace(/\/$/,"");
assert.match(url,/^http:\/\/127\.0\.0\.1:\d+$/);
(async () => {
  const browser = await chromium.launch({executablePath:process.env.ARCH_BROWSER,
    headless:true, chromiumSandbox:true, args:["--disable-gpu","--mute-audio","--disable-background-networking"]});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:850}});
    page.setDefaultTimeout(20000);
    const errors = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.goto(url);
    await page.waitForFunction(() => document.querySelector("#voice").options.length > 0);
    assert.equal(await page.locator("#voice option").count(),1);
    assert(await page.isHidden("#voiceShelf"));
    const initial=await page.inputValue("#voice");
    await page.click("#modelArchive");
    assert(await page.isVisible("#voiceShelf"));
    const presets = await page.locator("#voice option").evaluateAll(opts =>
      opts.map(x => x.value).filter(v => !v.startsWith("run")));
    const silk = presets.includes("silk");
    const performance = ["stage15", "stage14", "stage06"].filter(key => presets.includes(key));
    const stage = performance.length > 0;
    assert.match(await page.title(), /tomorin_sing/);
    assert.deepEqual(presets, [...performance, "harmonic", ...(silk ? ["silk"] : []),
      "archPitch", "selected", ...(presets.includes("classic") ? ["classic"] : [])]);
    assert.equal(initial, performance[0] || "harmonic");
    if (presets.includes("classic")) {
      await page.selectOption("#voice","classic");
      assert.match(await page.textContent("#voiceLabel"),/TogetsuDo/);
      assert(await page.isEnabled("#rate"));
      for (const width of [320,390,820,1280]) {
        await page.setViewportSize({width,height:850});
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      }
      await page.click("#modelArchive");
      assert.equal(await page.inputValue("#voice"),initial);
      assert.equal(await page.locator("#voice option").count(),1);
      await page.click("#modelArchive");
    }
    assert.equal(await page.inputValue("#voice"), initial);
    assert.equal(await page.inputValue("#backingMode"), stage ? "parts" : "smart");
    assert.equal(await page.inputValue("#mixMode"), stage ? "whole" : "auto");
    assert.equal(await page.isChecked("#lift"), stage);
    assert.equal(await page.isChecked("#compress"), stage);
    assert.equal(await page.inputValue("#room"), stage ? "8" : "10");
    await page.selectOption("#backingMode", "classic");
    await page.selectOption("#mixMode", "native");
    assert.equal(await page.inputValue("#quality"), "full");
    assert.ok(await page.isDisabled("#rate"));
    assert.equal(await page.inputValue("#fullness"), "natural");
    await page.selectOption("#voice", "harmonic");
    assert.deepEqual(await page.locator("#fullness option").allTextContents(), ["A 原自然", "B 周期与噪声", "C 谐波与清浊"]);
    await page.selectOption("#fullness", "clean");
    await page.selectOption("#fullness", "smooth");
    if (silk) {
      await page.selectOption("#voice", "silk");
      assert.equal(await page.inputValue("#fullness"), "natural");
      assert.equal(await page.locator("#fullness option").count(), 1);
      assert.ok(await page.isDisabled("#rate"));
      assert.equal(await page.inputValue("#rate"), "52");
    }
    await page.selectOption("#voice", "selected");
    assert.equal(await page.inputValue("#fullness"), "base");
    assert.ok(await page.isEnabled("#rate"));
    await page.locator("#rate").fill("63");
    for (const key of performance) {
      await page.selectOption("#voice", key);
      assert.equal(await page.inputValue("#fullness"), "natural");
      assert.deepEqual(await page.locator("#fullness option").allTextContents(), ["自然 · 内置乐句规划"]);
      assert.ok(await page.isDisabled("#rate"));
      assert.equal(await page.inputValue("#rate"), "52");
    }
    await page.selectOption("#voice", "harmonic");
    assert.equal(await page.inputValue("#rate"), "52");
    assert.ok(await page.isDisabled("#rate"));
    assert.equal(await page.inputValue("#fullness"), "natural");
    await page.selectOption("#voice","archPitch");
    assert.equal(await page.inputValue("#fullness"), "base");
    assert.equal(await page.locator("#fullness option").count(), 4);
    await page.selectOption("#fullness", "both");
    assert.equal(await page.inputValue("#rate"), "52");
    assert.ok(await page.isDisabled("#rate"));
    await page.selectOption("#voice","selected");
    assert.equal(await page.inputValue("#rate"), "63");
    await page.selectOption("#quality", "seven");
    assert.ok(!(await page.isChecked("#lead")));
    assert.ok(!(await page.isChecked("#dereverb")));
    await page.click("#reset");
    assert.equal(await page.locator("#voice option").count(),1);
    assert(await page.isHidden("#voiceShelf"));
    if (presets.includes("classic")) {
      await page.click('[data-kind="history"]');
      const old = page.locator("#history .item").filter({hasText:"TogetsuDo"});
      if (await old.count()) {
        await old.first().locator(".use").click();
        assert.equal(await page.inputValue("#voice"),"classic");
        assert(await page.isVisible("#voiceShelf"));
        await page.click("#reset");
      }
    }
    assert.equal(await page.inputValue("#voice"), initial);
    assert.equal(await page.inputValue("#backingMode"), stage ? "parts" : "smart");
    assert.equal(await page.inputValue("#mixMode"), stage ? "whole" : "auto");
    assert.equal(await page.inputValue("#fullness"), "natural");
    assert.ok(await page.isChecked("#lead"));
    assert.ok(await page.isChecked("#dereverb"));
    for (const id of ["arch1","arch2"]) {
      await page.goto(url+"/compare?set="+id+"&song="+encodeURIComponent("可惜没如果"));
      await page.waitForSelector("#play:enabled");
      assert.equal(await page.locator("#song").textContent(),"可惜没如果");
      assert.equal(await page.locator("#"+id).getAttribute("aria-pressed"),"true");
      assert.equal(await page.locator("#takes small:visible").count(),0);
      await page.keyboard.press("Space");
      await page.waitForFunction(() => Number(document.querySelector("#position").value) > .4);
      await page.keyboard.press("3");
      await page.waitForFunction(() => document.querySelectorAll("#takes button")[2].getAttribute("aria-pressed")==="true");
      assert.ok(Number(await page.inputValue("#position")) >= .4);
      await page.keyboard.press("Space");
      await page.click("#prefer");
      await page.click("#show");
      await page.waitForSelector("#takes small:visible");
      const labels = await page.locator("#takes small").allTextContents();
      assert.equal(new Set(labels).size,4);
      console.log(id, await page.locator("#count").textContent(), labels.slice().sort());
      await page.setViewportSize({width:375,height:800});
      assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
      await page.setViewportSize({width:1280,height:850});
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
