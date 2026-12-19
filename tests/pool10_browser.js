const {chromium}=require('../.cache/mix-ui-check/node_modules/playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
(async()=>{
const dir=path.resolve('训练素材/混合10');
const browser=await chromium.launch({executablePath:process.env.ARCH_BROWSER,headless:true,chromiumSandbox:true,args:['--disable-gpu','--mute-audio','--disable-background-networking']});
try{
const p=await browser.newPage({viewport:{width:1160,height:880}});p.setDefaultTimeout(5000);
const errors=[];p.on("pageerror",e=>errors.push(e.message));
await p.goto(pathToFileURL(path.join(dir,'逐段试听.html')).href);
const count=()=>p.locator('#list .entry').count();
assert.equal(await count(),253);
await p.selectOption('#group','synthetic');assert.equal(await count(),26);
await p.selectOption('#zone','light');assert.equal(await count(),24);
await p.selectOption('#order','light');
await p.locator('#S6011 button').last().click();
await p.waitForFunction(()=> {let a=document.querySelector('#sound');return !!a.duration && !a.paused && a.currentTime>0;});
const clip=await p.locator('#sound').evaluate(a=>[a.duration,a.currentTime,a.currentSrc.slice(-21)]);
console.log('light',clip);
await p.locator('#full').click();
await p.selectOption('#group','ai');await p.selectOption('#zone','high');
// The listener includes all continuous 140 ms markers, including AI034
// (200 ms), while the headline candidate count requires 250 ms in total.
const manifest=JSON.parse(fs.readFileSync(path.join(dir,'manifest.json'),'utf8'));
assert.equal(await count(),manifest.filter(r=>r.kind==='ai' && r.high_spans.length).length);
assert.equal(manifest.filter(r=>r.kind==='ai' && r.after.high_candidate).length,37);
await p.fill('#query','AI030');assert.equal(await count(),1);
await p.locator('#AI030 button').nth(1).click();
await p.waitForFunction(()=>{const a=document.querySelector('#sound');return a.currentSrc.endsWith('AI030.wav')&&!a.paused&&a.readyState>=2});
await p.locator('#loop').check(); await p.fill('#query','');await p.locator('#next').click();assert.equal(await p.locator('#AI030.active').count(),0);
await p.setViewportSize({width:390,height:820});
await p.selectOption('#group','real');await p.selectOption('#zone','');assert.equal(await count(),174);
await p.fill('#query','T094');await p.locator('#T094 .pick').click();
await p.waitForFunction(()=>{const a=document.querySelector('#sound');return a.currentSrc.endsWith('T094.wav')&&!a.paused&&a.readyState>=2});
const widths=await p.evaluate(()=>[document.documentElement.scrollWidth,window.innerWidth]);
console.log('widths',widths,'errors',errors,'mobile real audio ok');assert.ok(widths[0]<=widths[1]);assert.deepEqual(errors,[]);
} finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1})
