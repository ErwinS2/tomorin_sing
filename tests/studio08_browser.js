// Integration check using a populated local workspace, no generation or training requests.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const base=process.argv[2];
assert.match(base,/^http:\/\/127\.0\.0\.1:\d+\/$/);
(async()=>{
  const browser=await chromium.launch({headless:true,chromiumSandbox:true,
    executablePath:process.env.ARCH_BROWSER,args:["--disable-gpu","--mute-audio","--disable-background-networking"]});
  try {
    const p=await browser.newPage({viewport:{width:1420,height:910}});
    p.setDefaultTimeout(14000);
    const errors=[];
    p.on("pageerror",e=>errors.push(e.message));
    p.on("response",r=>{if(r.status()>=400)errors.push(r.status()+" "+r.url())});
    const fit=async(name)=>{
      for(const width of [320,390,820,1024,1440]){
        await p.setViewportSize({width,height:900});
        const size=await p.evaluate(()=>document.documentElement.scrollWidth);
        assert(size<=width,name+" overflow "+width+" -> "+size);
      }
    };
    const nav=async key=>{
      await p.click('#nav [data-page="'+key+'"]');
      await p.waitForSelector("#"+key+":visible");
    };
    const ready=()=>p.waitForSelector('#workspace[aria-busy="false"] #play:enabled');
    await p.goto(base);
    await p.waitForSelector("#history .item");
    await fit("home");
    assert.deepEqual(await p.locator("#backingMode option").allTextContents(),["分声部移调","鼓点保护","整体移调"]);
    assert.deepEqual(await p.locator("#mixMode option").allTextContents(),
      ["整曲混音","人声融合","基础插件混音","内置自适应","原流程"]);
    assert.doesNotMatch(await p.textContent(".duel .tag"),/[A-Z] *\//);
    await p.click('[data-kind="history"]');
    const historical=await p.locator("#history .use").count();
    assert(historical>0);
    await p.click('[data-kind="all"]');
    assert(await p.locator("#history .use").count()>0);
    await p.click("#play");
    await p.waitForFunction(()=>document.getElementById("audio").currentTime>.08);
    await nav("archive");
    assert.equal(p.url(),base+"#archive");
    assert(await p.$eval("#audio",a=>a.paused));
    await p.waitForSelector(".archiveItem");
    const groups=await p.locator("#archiveGroup option").count()-1;
    assert(groups>0);
    assert.equal(await p.evaluate(()=>archiveLabel("周杰伦 - 搁浅 · E 阶段版 · 干声")),"周杰伦 - 搁浅 · 咬字与共鸣 · 干声");
    assert.equal(await p.evaluate(()=>archiveLabel("林俊杰 - 浪漫血液 · K 整曲混音")),"林俊杰 - 浪漫血液 · 整曲混音");
    assert.equal(await p.locator(".archiveItem").count(),18);
    await p.click("#nextPage");
    assert.match(await p.textContent("#archivePage"),/^2 /);
    await p.click("#prevPage");
    await p.fill("#archiveSearch","黑色幽默");
    await p.waitForSelector(".archiveItem");
    await p.locator(".archiveItem").first().click();
    await p.waitForFunction(()=>document.querySelector("#archiveAudio").currentTime>.08);
    assert(!(await p.locator("#archiveOrigin").evaluate(el=>el.open)));
    assert.ok(await p.textContent("#archivePath"));
    const download=await p.getAttribute("#archiveDownload","href");
    const head=await p.request.head(base.slice(0,-1)+download);
    assert.equal(head.status(),200);
    assert.match(head.headers()["content-disposition"],/^attachment/);
    await p.click("#archiveReset");
    const group=await p.locator("#archiveGroup option").filter({hasText:"速听合辑"}).getAttribute("value");
    await p.selectOption("#archiveGroup",group);
    await p.locator(".archiveItem").filter({hasText:"新声联合 五曲试听"}).click();
    await p.locator("#archiveChapters button").nth(1).click();
    await p.waitForFunction(()=>document.querySelector("#archiveAudio").currentTime>=17);
    await fit("archive");
    await p.click("#archivePrev");
    assert(!(await p.textContent("#archiveName")).includes("五曲试听"));
    await p.click("#archiveNext");
    assert((await p.textContent("#archiveName")).includes("五曲试听"));
    await nav("materials");
    assert(await p.$eval("#archiveAudio",a=>a.paused));
    await fit("materials");
    await nav("train");
    await fit("train");
    await p.goBack();
    await p.waitForSelector("#materials:visible");
    await nav("home");
    assert.equal(p.url(),base);
    if(await p.locator("#classicListen").count()){
      // Once G is published the original E / network pair lives in the archive.
      await nav("archive");
      await p.click("#classicListen");
      await p.click('[data-song="1"]');
    }else await p.locator(".album").last().click();
    await ready();
    assert.equal(await p.textContent("#title"),"黑色幽默");
    assert.equal(await p.locator("#auditionSpots button").count(),4);
    await p.locator("#auditionSpots button").first().click();
    await p.waitForFunction(()=>Number(document.querySelector("#seek").value)>25.2);
    const loop=await p.textContent("#rangeStatus");
    assert.match(loop,/00:25\.1.*00:35\.1/);
    await p.keyboard.press("x");
    assert.equal(await p.textContent("#now"),"版本 2");
    for(const key of ["d","m"]){
      await p.keyboard.press(key);
      await ready();
      assert.equal(await p.textContent("#now"),"版本 2");
      assert.equal(await p.textContent("#rangeStatus"),loop);
      const t=Number(await p.inputValue("#seek"));
      assert(t>=25.1&&t<35.2);
    }
    await fit("blind");
    await p.click('[data-song="0"]');
    await ready();
    assert.equal(await p.locator("#auditionSpots button").count(),2);
    await p.click("#studioHome");
    await p.waitForSelector("#home:visible");
    await p.goto(base+"#archive");
    await p.waitForSelector(".archiveItem");
    assert.deepEqual(errors,[]);
    console.log("Studio OK",groups,"groups,",historical,"historical renders, 6 loop presets, 5 screen sizes");
  } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
