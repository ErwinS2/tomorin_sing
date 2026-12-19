// Verify the actual local export, headless and muted. No remote resources.
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const base = "http://127.0.0.1:17916/";
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.ARCH_BROWSER, chromiumSandbox:true, headless:true,
    args:["--mute-audio","--disable-gpu","--disable-background-networking"]
  });
  try {
    const p = await browser.newPage({viewport:{width:1240,height:850}});
    const errors = [];
    p.on("pageerror", e=>errors.push(e.message));
    await p.addInitScript(()=>{
      window.triggers=[];
      const real=AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start=function(...args){
        window.triggers.push([this.buffer.length,...args]);
        return real.apply(this,args);
      };
    });
    const ready=()=>p.waitForSelector("#play:enabled");
    await p.goto(base+"?song=0&arm=T&at=217.13");
    await ready();
    assert.equal(await p.textContent("#title"),"搁浅");
    assert.equal(await p.getAttribute("#loop","aria-pressed"),"true");
    assert.equal(await p.getAttribute("#file1","href"),"0/T.wav");
    await p.click("#play");
    await p.keyboard.press("x");
    assert.equal(await p.getAttribute("#b","aria-pressed"),"true");
    const pair = await p.evaluate(()=>window.triggers);
    assert.equal(pair.length,2);
    assert.deepEqual(pair[0],pair[1]);
    assert.equal(pair[0][0],4*44100);
    await p.click("#blind");
    await p.click("#blind");
    await p.click("#loop");
    assert.equal(await p.textContent("#interval"),"整曲");
    await p.click("#play");
    for (let i=1;i<4;i++){
      await p.locator("#songs button").nth(i).click();
      await ready();
      assert.equal(await p.getAttribute("#file1","href"),i+"/T.wav");
      assert.equal(await p.getAttribute("#file0","href"),i+"/G.wav");
      console.log(await p.textContent("#title"),await p.textContent("#end"));
    }
    for (let i=0;i<3;i++){
      await p.locator("#arms button").nth(i).click();
      await ready();
      assert.equal(await p.getAttribute("#file1","href"),"3/"+["P","N","PN"][i]+".wav");
    }
    for (const width of [375,900,1240]){
      await p.setViewportSize({width,height:850});
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("G audio, synchronized loop and switching passed");
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
