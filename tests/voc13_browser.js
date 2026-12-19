// Exercise the published masters, including the alternate blind-listening entry.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.ARCH_BROWSER,headless:true,
      chromiumSandbox:true,args:["--mute-audio","--disable-gpu","--disable-background-networking"]});
  try{
    const p=await browser.newPage({viewport:{width:1280,height:860}});
    const errors=[];
    p.on("pageerror",e=>errors.push(e.message));
    await p.addInitScript(()=>{
      window.trials=[];
      const begin=AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start=function(...args){
        window.trials.push([this.buffer.length,...args]);
        return begin.apply(this,args);
      };
    });
    const ready=()=>p.waitForSelector("#play:enabled");
    await p.goto("http://127.0.0.1:17917/?song=0&arm=V&at=217.13&blind=1");
    await ready();
    assert(!await p.locator("#downloads").isVisible());
    await p.click("#play");
    await p.keyboard.press("x");
    const trials=await p.evaluate(()=>window.trials);
    assert.equal(trials.length,2);
    assert.deepEqual(trials[0],trials[1]);
    assert.equal(trials[0][0],176400);
    await p.click("#blind");
    await p.click("#loop");
    assert.equal(await p.textContent("#interval"),"整曲");
    await p.click("#play");
    for(let i=0;i<4;i++){
      if(i)await p.locator("#songs button").nth(i).click();
      await ready();
      for(let n=0;n<2;n++){
        await p.locator("#arms button").nth(n).click();
        await ready();
        assert.equal(await p.getAttribute("#file1","href"),i+"/"+["V","U"][n]+".wav");
        assert.equal(await p.getAttribute("#file0","href"),i+"/G.wav");
      }
      console.log(await p.textContent("#title"),await p.textContent("#end"));
    }
    for(const width of [375,780,1280]){
      await p.setViewportSize({width,height:850});
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
