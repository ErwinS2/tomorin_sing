// Optional acceptance test on the local studio, the loopback player and its single-file export.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const fusion=process.argv.includes("--fusion");
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.ARCH_BROWSER,
  headless:true,chromiumSandbox:true,args:["--disable-gpu","--mute-audio","--disable-background-networking"]});
 const errors=[];
 try{
  const page=await browser.newPage({viewport:{width:1360,height:860}});
  page.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
  page.setDefaultTimeout(30000);
  await page.goto(process.argv[2]);
  await page.waitForFunction(()=>document.querySelector("#voice").options.length>0);
  const voices=await page.evaluate(()=>Object.keys(lib.voices));
  const voice=["stage15","stage14","stage06"].find(key=>voices.includes(key));
  assert.ok(voice);
  const defaults=async()=>{
   for(const [name,value] of Object.entries({voice,room:"8",mixMode:"whole",backingMode:"parts"})){
    assert.equal(await page.inputValue("#"+name),value,name)
   }
   for(const name of ["compress","lift","autoGuide"])assert.ok(await page.isChecked("#"+name),name)
  };
  await defaults();
  assert.ok((await page.textContent("#mixHint")).includes("一次伴奏分析"));
  await page.selectOption("#backingMode","smart");
  assert.equal(await page.inputValue("#mixMode"),"whole");
  await page.selectOption("#mixMode","fusion");
  assert.equal(await page.inputValue("#mixMode"),"fusion");
  assert.ok(!(await page.textContent("#mixHint")).includes("一次伴奏分析"));
  await page.selectOption("#mixMode","auto");
  assert.ok((await page.textContent("#mixHint")).includes("基础插件混音"));
  await page.selectOption("#mixMode","native");
  await page.uncheck("#compress");
  await page.click("#reset");
  await defaults();
  // Exercise historical parameters in the page only, without submitting any job.
  await page.evaluate(() => apply({info:{
   voice_preset:"stage06",fullness:"natural",quality:"full",lead_only:true,dereverb:true,
   requested_pitch:5,room:.08,formant_semitones:0,index_rate:.52,vocal_gain_db:0,
   mix_mode:"fusion",backing_mode:"smart",full_song:true
  }}));
  assert.equal(await page.inputValue("#mixMode"),"fusion");
  assert.equal(await page.inputValue("#backingMode"),"smart");
  await page.click("#reset");
  await defaults();
  console.log("studio defaults and reset passed");
  await page.close();
  if(process.argv.includes("--studio-only"))return assert.deepEqual(errors,[]);
  for(const offline of [false,true]){
   const p=await browser.newPage({viewport:{width:1280,height:850},offline});
   p.setDefaultTimeout(45000);
   p.on("pageerror",e=>{errors.push(e.message);console.error(e.message)});
   const filename=fusion?"输出/C与H人声融合等响对照.html":"输出/伴奏升调与人声混音对照.html";
   const src=offline?pathToFileURL(path.resolve(filename)).href:"http://127.0.0.1:"+(fusion?17878:17877)+"/";
   await p.goto(src+"?song="+encodeURIComponent("搁浅")+"&at=8.78",{timeout:60000});
   await p.waitForSelector("#play:enabled");
   assert.equal(await p.textContent("#title"),"搁浅");
   const pos=async()=>Number(await p.inputValue("#seek"));
   assert.ok(Math.abs(await pos()-7.78)<.05);
   await p.click("#play");
   await p.waitForFunction(()=>Number(document.querySelector("#seek").value)>8.0);
   const old=await p.textContent("#now");
   await p.keyboard.press("x");
   assert.notEqual(await p.textContent("#now"),old);
   const shortcuts=fusion ? [["c","基准混音"],["h","融合混音"],["r","原曲参考"],["r","完整混音"]]
                         : [["i","只听伴奏"],["g","原调伴奏"],["v","只听人声"],["m","完整混音"]];
   for(const [key,text] of shortcuts){
    await p.keyboard.press(key);
    assert.ok((await p.textContent("#now")).includes(text))
   }
   await p.waitForFunction(()=>Number(document.querySelector("#seek").value)>9.3);
   await p.waitForFunction(()=>Number(document.querySelector("#seek").value)<8.3);
   await p.click("#blind");
   assert.equal(await p.locator("#versions button:visible").count(),2);
   await p.click("#swap");
   await p.click("#blind");
   await p.setViewportSize({width:390,height:840});
   assert.ok(await p.evaluate(()=>document.body.scrollWidth<=innerWidth));
   console.log(offline?"offline":"server","play, switch, 2sec loop, blind, mobile passed");
   await p.close();
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
