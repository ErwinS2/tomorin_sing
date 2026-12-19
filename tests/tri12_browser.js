// Local integration test. Use a temporary browser profile, never the listener's votes.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const url='http://127.0.0.1:17887/';
(async()=>{
  const browser=await chromium.launch({headless:true,chromiumSandbox:true,
    executablePath:process.env.ARCH_BROWSER,args:['--mute-audio','--disable-background-networking','--disable-gpu']});
  try{
    const p=await browser.newPage({viewport:{width:1366,height:840}});
    await p.addInitScript(()=>Object.defineProperty(navigator,'clipboard',{value:{writeText:async t=>{window.copied=t}}}));
    const errors=[],wav=new Set();
    let reveals=0;
    p.on('pageerror',e=>errors.push(e.message));
    p.on('response',r=>{
      if(r.status()>=400)errors.push(r.url()+' '+r.status());
      if(r.url().includes('/api/reveal/'))reveals++;
      if(r.url().endsWith('.wav'))wav.add(r.url());
    });
    const ready=()=>p.waitForFunction(()=>!busy && clips?.length===3 && !document.querySelector('#retry:not([hidden])'));
    await p.goto(url);
    await ready();
    assert.equal(await p.locator('#songs button').count(),4);
    assert.equal(reveals,0);
    assert.doesNotMatch(await p.innerText('body'),/GanbareShamiko|E435|G 版|E 版/);
    if(process.env.TRI_PREVIEW)await p.screenshot({path:process.env.TRI_PREVIEW,fullPage:true});
    for(const width of [360,800,1024,1366]){
      await p.setViewportSize({width,height:840});
      assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow '+width);
    }
    for(let i=0;i<4;i++){
      if(i){
        await p.locator('#songs button').nth(i).click();
        await ready();
      }
      assert.equal(await p.locator('#spots button').count(),3);
      await p.locator('#spots button').nth(1).click();
      await p.waitForFunction(()=>streams.length===3 && ctx.state==='running' && loop && Math.abs(loop.end-loop.start-10)<.001);
      await p.waitForFunction(()=>position()>loop.start+.05);
      const before=await p.evaluate(()=>[started,position()]);
      await p.keyboard.press('3');
      const after=await p.evaluate(()=>[started,position(),selected]);
      assert.equal(before[0],after[0]);assert.equal(after[2],2);
      assert.ok(Math.abs(after[1]-before[1])<2);
      await p.keyboard.press('x');
      const mode=await p.evaluate(()=>track);
      await p.keyboard.press(mode==='dry'?'m':'d');
      await ready();
      assert.ok(await p.evaluate(()=>loop && streams.length===3 && selected===0 && position()>=loop.start && position()<loop.end));
      await p.keyboard.press('Space');
      assert.ok(await p.evaluate(()=>!wantsPlay));
      assert.equal(await p.locator('#reveal').isDisabled(),true);
      await p.click('[data-group=dry][data-vote=A]');
      await p.click('[data-group=mix][data-vote=tie]');
      await p.fill('#notes','临时浏览器验收');
      await p.click('#reveal');
      await p.click('#confirm [value=yes]');
      await p.waitForSelector('#answer:not([hidden])');
      assert.equal(await p.locator('#answer strong').count(),3);
      assert.equal(reveals,i+1);
      assert.equal(await p.isVisible('#summary'),i===3);
      assert.match(await p.innerText('#answer'),/E435/);
      console.log(await p.textContent('#title'),'loaded 6 tracks, switch, loop, vote, reveal OK');
    }
    assert.equal(wav.size,24);
    const counts=await p.locator('#summary td').allTextContents();
    assert.equal(counts.length,8);
    assert.equal(counts.reduce((n,x)=>n+Number(x),0),8);
    assert.equal(counts.at(-1),'4');
    await p.click('#copy');
    assert.match(await p.evaluate(()=>window.copied),/临时浏览器验收/);
    assert.deepEqual(errors,[]);
    await p.reload();
    await ready();
    assert.equal(await p.isVisible('#summary'),true);
    assert.equal(await p.inputValue('#notes'),'临时浏览器验收');
    assert.equal(await p.locator('[data-group=dry][data-vote=A]').isDisabled(),true);
    assert.equal(reveals,4);
    assert.deepEqual(errors,[]);
    console.log('24 WAVs, 8 ballots, reload OK');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
