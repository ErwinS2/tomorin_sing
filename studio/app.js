"use strict";
const $=id=>document.getElementById(id), all=sel=>Array.from(document.querySelectorAll(sel));
const icons={
phones:"M3 15v-3a9 9 0 0 1 18 0v3M3 14a1 1 0 0 1 1-1h3v8H5a2 2 0 0 1-2-2zM21 14a1 1 0 0 0-1-1h-3v8h2a2 2 0 0 0 2-2z",
box:"M3 4h18v5H3zM5 9v11h14V9m-10 4h6",list:"M4 5h15M4 11h9M4 17h7M15 14l6 4-6 4z",
folder:"M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
layers:"M12 3 2 8l10 5 10-5zM2 12l10 5 10-5M2 16l10 5 10-5",mixer:"M3 10v4M7 6v12m5-15v18m5-14v10m4-7v4",
prev:"M5 5v14M19 5 8 12l11 7z",next:"M19 5v14M5 5l11 7-11 7z",
search:"M19 10.5a8 8 0 1 1-16 0 8 8 0 0 1 16 0ZM16 16l5 5",arrow:"M5 12h14m-6-6 6 6-6 6",
help:"M12 17h.01 M9 9a3 3 0 1 1 4 2.83c-1 .5-1 1-1 2 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0",
power:"M12 2v9M6 5a9 9 0 1 0 12 0",plus:"M12 5v14M5 12h14",down:"M6 9l6 6 6-6",save:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
loop:"M20 8V6H4v5m16 2v5H4v-2M17 3l4 3-4 3M7 15l-4 3 4 3",back:"M9 3 5 7l4 4 M5 7h9a7 7 0 1 1-7 10",
forward:"M15 3l4 4-4 4m4-4h-9a7 7 0 1 0 7 10",play:"M6 4v16l14-8z",pause:"M6 4h4v16H6z M14 4h4v16h-4z",
volume:"M4 9v6h4l5 4V5L8 9zM16 9q3 3 0 6m3-9q6 6 0 12",silent:"M4 9v6h4l5 4V5L8 9zM17 10l5 5m0-5-5 5",
refresh:"M20 3v6h-6M4 21v-6h6M4 10a8 8 0 0 1 15-3M20 14a8 8 0 0 1-15 3",reset:"M4 4v6h6m-6 0a8 8 0 1 1 1 7",
sliders:"M4 6h5m4 0h7M4 12h10m4 0h2M4 18h2m4 0h10M9 4v4m9 2v4M6 16v4",
mic:"M9 6a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0zM5 10v2a7 7 0 0 0 14 0v-2M12 19v3",
spark:"M10 4Q10 12 2 12Q10 13 10 21Q11 13 18 12Q11 11 10 4ZM19 2v6M16 5h6",close:"M5 5l14 14M19 5 5 19"
};
function icon(el,id){el.innerHTML='<svg aria-hidden="true" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(id)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[id]+'"/></svg>'}
all('[data-icon]').forEach(e=>icon(e,e.dataset.icon));
const make=(tag,cls,text)=>{let e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e};
const defaultPitch='5';
let pitchEngines=[], defaultEngine='';
let lib, active=null, track, listMode='related', timer, serial=0, lastJob, jobBusy=false, peaks=[], busyLoad=false;
const audio=$('audio'), selected=new Set(), labels={'成品':'成品','source':'原曲','01':'原人声','02':'原伴奏','03':'原主唱','04':'原和声','05':'AI 干声','06':'混音主唱','07':'混音伴奏','08':'去混响导唱','09':'AI 和声','10':'纯乐器'};
const fmt=s=>{s=Number.isFinite(+s)?Math.max(0,Math.round(s)):0;return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')};
const sign=n=>n>0?'+'+n:String(n), val=id=>$(id).value, activeSong=()=>lib?.songs.find(x=>x.id===val('song'));
function toast(msg){$('notice').textContent=msg;$('notice').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('notice').hidden=true,4600)}
window.addEventListener('unhandledrejection',ev=>{toast(ev.reason?.message||'操作失败');ev.preventDefault()});
function dialog(title,text,cb,label='确认'){
 $('dialogTitle').textContent=title;$('dialogBody').textContent=text;
 $('confirm').hidden=!cb;$('confirm').textContent=label;$('confirm').onclick=()=>{$('dialog').close();cb?.()};$('dialog').showModal()
}
$('close').onclick=()=>$('dialog').close();
async function api(url,data,file){
 const opts=data||file?{method:'POST',headers:{'X-Studio':'1',...(file?{'X-Filename':encodeURIComponent(file.name)}:{'Content-Type':'application/json'})},body:file||JSON.stringify(data)}:{};
 const res=await fetch('/api/'+url,opts);const obj=await res.json();if(!res.ok)throw Error(obj.error||'操作失败');return obj
}
function options(id,items,prefer){
 const e=$(id);let current=prefer??e.value;e.replaceChildren(...items.map(([v,k])=>new Option(k,v)));if(items.some(x=>x[0]===current))e.value=current
}
function title(name){return name.replace(/\.[a-z0-9]+$/i,'').replace(/^\d+[.、]/,'').replaceAll('+','').trim()}
function info(s){const parts=title(s.name).split(/\s*-\s*/);return [parts.pop(),parts.join(' · '),s.name.split('.').pop().toUpperCase(),(s.bytes/1048576).toFixed(1)+' MB']}
function populate(){
 const s=activeSong();$('songName').textContent=s?info(s)[0]:'导入一首歌';
 $('songMeta').textContent=s?info(s).slice(1).filter(Boolean).join('  ·  '):'拖入 WAV、FLAC 或 MP3';
 $('song').title=s?.name||'';options('backing',lib.songs.filter(t=>t.id!==s?.id).map(t=>[t.id,title(t.name)]));
 $('sections').value='';$('clip').checked=false;$('start').value=0;scope()
}
const voiceButtons=all('#voiceModes [data-voice]');
const mainVoices=new Map(voiceButtons.map(b=>[b.dataset.voice,b.querySelector('b').textContent]));
const voiceText=k=>mainVoices.get(k)||lib.voices[k]?.label||'暂无可用音色';
const harmonicLabels=new Map(Array.from($('fullness').options,o=>[o.value,o.textContent]));
const fullnessLabels=new Map([['base','现状'],['dynamics','自主力度'],['source','声源饱满'],['both','两者组合']]);
const silkLabels=new Map([['natural','平滑高音']]);
const harmonyVoices=new Set([...mainVoices.keys(),'stage14']);
const studioVoices=new Set([...harmonyVoices,'stage06']);
let harmonyPreference=null;
const naturalLabels=new Map([['natural','自然 · 内置乐句规划']]);
const voiceLevels=new Map([['harmonic',harmonicLabels],['silk',silkLabels],['archPitch',fullnessLabels],
 ...Array.from(studioVoices.keys(),key=>[key,naturalLabels])]);
const levelsFor=k=>voiceLevels.get(k)||fullnessLabels;
const retiredRich=i=>i.voice_preset==='harmonic'&&i.fullness==='rich';
function availableVoices(){
 const current=Array.from(mainVoices.keys()).filter(k=>lib.voices[k]);
 if(current.length)return current;
 const legacy=['stage14','stage06','harmonic','silk','archPitch','selected','classic'];
 return [...legacy.filter(k=>lib.voices[k]),...Object.keys(lib.voices).filter(k=>k.startsWith('run'))]
}
function showVoices(preferred,expand=false){
 const keys=availableVoices();
 const current=keys.includes(preferred)?preferred:keys[0];
 const installed=keys.filter(k=>mainVoices.has(k));
 const paired=installed.length>=2;
 const primary=paired?installed:keys.slice(0,1);
 voiceButtons.forEach(b=>b.hidden=!installed.includes(b.dataset.voice));
 const archived=keys.length>primary.length;
 const open=archived&&(expand||!primary.includes(current));
 $('modelArchive').hidden=!archived;
 $('modelArchive').setAttribute('aria-expanded',open);
 $('voiceShelf').hidden=!open;
 $('voiceModes').hidden=!paired||open;
 $('voiceLabel').closest('.voiceselect').hidden=!$('voiceModes').hidden;
 const visible=open?keys:primary;
 $('voice').size=Math.min(visible.length,6);
 options('voice',visible.map(k=>[k,voiceText(k)]),current);
 updateVoice()
}
$('modelArchive').onclick=()=>{
 const open=$('voiceShelf').hidden;
 showVoices(mainVoices.has(val('voice'))?val('voice'):null,open);
 if(open)$('voice').focus()
};
voiceButtons.forEach(b=>b.onclick=()=>{
 if(!lib.voices[b.dataset.voice])return;
 $('voice').value=b.dataset.voice;
 updateVoice()
});
let supportsBody=false,bodyPreference=true;
$('bodyDynamics').onchange=()=>{bodyPreference=$('bodyDynamics').checked};
function updateBody(){
 const ddsp=val('voice')==='ddsp';
 $('ddspRow').hidden=!ddsp;
 $('ddspProtect').disabled=$('ddspSupport').disabled=!ddsp;
 const allowed=supportsBody&&val('voice')==='stage21';
 $('bodyRow').hidden=$('bodyDynamics').disabled=!allowed;
 $('bodyDynamics').checked=allowed&&bodyPreference
}
function updateVoice(){
 updateBody();
 const preset=val('voice'), hasLevels=voiceLevels.has(preset);
 voiceButtons.forEach(b=>b.setAttribute('aria-pressed',preset===b.dataset.voice));
 $('voiceLabel').textContent=(!preset||preset.startsWith('run')||preset==='classic'?'':'高松灯 · ')+voiceText(preset);
 $('modelArchive').textContent=$('voiceShelf').hidden?'模型归档':$('voice').selectedIndex===0||mainVoices.has(preset)?'收起归档':
   '回到默认音色';
 options('fullness',Array.from(levelsFor(preset)),hasLevels?val('fullness'):'base');
 $('fullness').disabled=!hasLevels;
 $('fullness').hidden=$('fullnessLabel').hidden=!hasLevels||levelsFor(preset).size===1;
 const fixed=hasLevels||!!lib.voices[preset]?.fixed_rate;
 const slider=$('rate');
 if(fixed&&!slider.disabled){slider.dataset.previous=slider.value;slider.value=52;slider.oninput()}
 if(!fixed&&slider.disabled&&slider.dataset.previous!==undefined){
  slider.value=slider.dataset.previous;delete slider.dataset.previous;slider.oninput()
 }
 slider.disabled=fixed;
 slider.title=preset==='ddsp'?'DDSP 主唱不使用检索索引':fixed?'该音色的检索率固定为 52%':'';
 slider.closest('.range').hidden=fixed;
 $('rateNote').hidden=!fixed;
 $('rateNote').classList.toggle('ddsp',preset==='ddsp');
 $('rateNote').textContent=preset==='ddsp'?'DDSP 6.3 · 22,000 步':'固定索引率 '+slider.value+'%';
 syncHarmony()
}
function voiceOf(h){
 const i=h.info,k=i.voice_preset;
 if(k==='stage20')return '高音特化版';
 if(mainVoices.has(k))return voiceText(k);
 if(['selected','high','pure20','focus20'].includes(k))return i.voice?.split(' RVC')[0]||voiceText(k);
 if(k==='custom')return i.voice.split('.')[0];
 return lib.voices[k]?voiceText(k):(h.voice_label||i.voice?.split(' RVC')[0]||'历史版本')
}
async function loadLibrary(focus){
 const saved=val('song'),was=active,oldVoice=val('voice');
 lib=await api('library');$('device').textContent=lib.device;
 const newestInput=lib.history.find(h=>!h.archived&&h.info.full_song)?.info.input;
 const latest=lib.songs.find(s=>s.name===newestInput);
 options('song',lib.songs.map(s=>[s.id,title(s.name)]),saved||lib.initial||latest?.id);
 showVoices(oldVoice,!$('voiceShelf').hidden);
 if(!oldVoice)resetMix();
 const newest=['纯净微调','新声联合','高音增补','精训'].find(k=>lib.datasets.some(g=>g.name===k));
 options('dataset',lib.datasets.map(g=>[g.name,g.name+' · '+g.clips+' 段']),val('dataset')||newest);
 options('parent',[...lib.parents.map(p=>[p,'联合精训 · 20 轮（辅助状态重建）']),['预训练','通用预训练权重']],val('parent')||lib.parents[0]||'预训练');
 showDataset();renderCandidates();
 const target=lib.history.find(h=>h.name===focus);
 if(target){$('song').value=lib.songs.find(s=>s.name===target.info.input)?.id||val('song');populate();setMode('related');selectTake(target,false)}
 else if(focus&&lib.songs.find(s=>s.name===focus)){$('song').value=lib.songs.find(s=>s.name===focus).id;chooseSong()}
 else if(!track||saved!==val('song'))chooseSong();
 else {active=lib.history.find(h=>h.name===was?.name)||null;rows();scope()}
}
function chooseSong(){
 populate();setMode('related');const h=lib.history.find(t=>!t.archived&&t.info.input===activeSong()?.name&&t.info.full_song);
 if(h){
  // Automatic history playback must not overwrite the current separation or voice settings.
  selectTake(h,false);
  $('sections').value=(h.info.instrumental_sections_seconds||[]).map(a=>a.join('-')).join(', ')
 }else{active=null;selectTrack('source',false,false)}
 rows()
}
function parts(){
 let d={};if(active?.files)d={...active.files};
 if(harmonySkipped(active?.info))delete d['09'];
 const original=lib.songs.find(t=>t.name===active?.info.input)||activeSong();
 if(original)d.source=original;
 return d
}
function selectTake(h,autoplay){
 const keep=$('sync').checked&&active?.info.input===h.info.input&&active?.info.offset_seconds===h.info.offset_seconds;
 active=h;
 const tag=keep&&track?.tag!=='source'&&parts()[track?.tag]?track.tag:'成品';
 selectTrack(tag,keep,autoplay);rows()
}
function selectTrack(tag,keep,auto){
 const obj=parts()[tag];if(!obj){audio.pause();audio.removeAttribute('src');audio.load();track=null;renderTabs();return}
 const off=tag==='source'?(active?.info.offset_seconds||0):0;
 switchAudio({...obj,tag,off,cap:tag==='source'?active?.info.duration_seconds:null},keep,auto)
}
function renderTabs(){
 $('stems').replaceChildren();
 const choices=parts();for(const key of ['source','成品','05','06','09','10','07','01','02','03','04','08']){
   if(!choices[key])continue;
   const b=make('button',key===track?.tag?'on':'',labels[key]);
   if(choices['09']&&key==='07')b.title='已含 AI 和声和乐器，导出时请勿重复叠加。';
   if(key==='09')b.title='独立 AI 和声，已含空间效果。';
   b.setAttribute('aria-pressed',key===track?.tag);b.onclick=()=>selectTrack(key,true,!audio.paused);$('stems').append(b)
 }
}
let length=0;
async function switchAudio(t,keep,auto){
 const id=++serial;let pos=keep?Math.max(0,audio.currentTime-(track?.off||0)):0;track=t;audio.pause();
 peaks=[];length=0;$('waveMsg').hidden=false;$('waveMsg').textContent='正在绘制波形';
 $('trackName').textContent=t.tag==='source'?title(t.name):[active?voiceOf(active):'',labels[t.tag]].join(' · ');
 renderTabs();draw();$('materialAudio').pause();
 audio.onloadedmetadata=()=>{
  if(id!==serial)return;
  length=t.cap||audio.duration;audio.currentTime=(t.off||0)+(pos>=length?0:pos);draw()
 };
 audio.onerror=()=>{if(id===serial)toast('音频无法直接播放，请下载或改用 WAV 文件')};
 // load() can discard the queued pause event when switching from playing audio.
 audio.src='/audio/'+t.id;audio.load();playback();if(auto)playAudio();
 try{let r=await api('../wave/'+t.id);if(serial!==id)return;
  const a=Math.floor((t.off||0)/r.duration*r.peaks.length);
  peaks=t.cap?r.peaks.slice(a,a+Math.ceil(t.cap/r.duration*r.peaks.length)):r.peaks;
  length=t.cap||r.duration;$('waveMsg').hidden=true;draw()
 }catch(e){if(id===serial)$('waveMsg').textContent='波形不可用'}
}
const wave=$('wave'),ctx=wave.getContext('2d');
function draw(){
 const w=wave.clientWidth,h=wave.clientHeight;if(!w||!h)return;
 const scale=window.devicePixelRatio||1;
 if(wave.width!==Math.round(w*scale)||wave.height!==Math.round(h*scale)){wave.width=Math.round(w*scale);wave.height=Math.round(h*scale)}
 ctx.setTransform(scale,0,0,scale,0,0);ctx.clearRect(0,0,w,h);
 const secs=Math.max(0,audio.currentTime-(track?.off||0));const f=length?Math.min(secs/length,1):0;
 const n=Math.round(w/4);
 if(peaks.length)for(let i=0;i<n;i++){
   const peak=peaks[Math.floor(i*peaks.length/n)]||0,bh=Math.max(2,peak*(h-6)/100);
   ctx.fillStyle=i/n<f?'#ffc39d':'#a7abd9';
   ctx.beginPath();ctx.roundRect(i*w/n,(h-bh)/2,Math.max(1.8,w/n-1.5),bh,1.2);ctx.fill()
 }
 if(peaks.length){ctx.fillStyle='#ffbe8b';ctx.fillRect(Math.min(w-2,w*f),0,2,h)}
 wave.setAttribute('aria-valuenow',Math.round(f*100));$('elapsed').textContent=fmt(Math.min(length,secs));$('total').textContent=fmt(length)
}
function seek(v){if(length&&audio.readyState)audio.currentTime=(track?.off||0)+Math.min(length,Math.max(0,v));draw()}
function jump(delta){seek(audio.currentTime-(track?.off||0)+delta)}
function seekAt(ev){const r=wave.getBoundingClientRect();seek((ev.clientX-r.x)*length/r.width)}
wave.onpointerdown=ev=>{wave.setPointerCapture(ev.pointerId);seekAt(ev)};
wave.onpointermove=ev=>{if(wave.hasPointerCapture(ev.pointerId))seekAt(ev)};
wave.onkeydown=ev=>{if(ev.key==='ArrowRight'||ev.key==='ArrowLeft'){ev.preventDefault();jump(ev.key==='ArrowLeft'?-5:5)}};
new ResizeObserver(draw).observe(wave);
function playAudio(){if(!track)return; $('materialAudio').pause();audio.play().catch(e=>{if(e.name!=='AbortError')toast('无法播放，请重新点播放')})}
audio.ontimeupdate=()=>{if(track?.cap&&audio.currentTime>=track.off+length){if(!audio.loop)audio.pause();seek(0)}draw()};
function playback(){
 icon($('play'),audio.paused?'play':'pause');$('play').setAttribute('aria-label',audio.paused?'播放':'暂停');
 $('dropzone').classList.toggle('playing',!audio.paused);$('playerState').textContent=audio.paused?'歌曲试听':'正在播放';rows()
}
audio.onplay=audio.onpause=playback;
$('play').onclick=()=>audio.paused?playAudio():audio.pause();
$('forward').onclick=()=>jump(5);$('rewind').onclick=()=>jump(-5);
$('speed').onclick=()=>{audio.defaultPlaybackRate=audio.playbackRate=audio.playbackRate===1?1.25:audio.playbackRate===1.25?.75:1;$('speed').textContent=audio.playbackRate+'×'};
$('loop').onclick=()=>{$('loop').classList.toggle('on',audio.loop=!audio.loop)};
function fill(e){e.style.setProperty('--pct',100*(Number(e.value)-Number(e.min))/(Number(e.max)-Number(e.min))+'%')}
function volume(){audio.volume=+val('volume')/100;icon($('mute'),audio.muted||!audio.volume?'silent':'volume');fill($('volume'))}
$('volume').oninput=()=>{audio.muted=false;volume()};$('mute').onclick=()=>{audio.muted=!audio.muted;volume()};volume();
$('download').onclick=()=>{if(track){const a=make('a');a.href='/download/'+track.id;a.download=track.name;a.click()}};
function setMode(m){listMode=m;all('[data-kind]').forEach(e=>e.classList.toggle('on',e.dataset.kind===m));rows()}
all('[data-kind]').forEach(b=>b.onclick=()=>setMode(b.dataset.kind));
function item(label,desc,playing,fn){
 let el=make('div','item'+(playing?' on':'')), b=make('button','listen'),text=make('div','itemname');
 b.title=playing&&!audio.paused?'暂停':'试听';icon(b,playing&&!audio.paused?'pause':'play');b.onclick=text.onclick=fn;
 text.append(make('b','',label),make('small','',desc));text.title=label+' · '+desc;el.append(b,text);return el
}
function takeSettings(i){
 const full=i.quality==='full';
 const name=({full:'完整流程',seven:'七模型',guide:'独立导唱'})[i.quality]||'历史分轨';
 const mode=retiredRich(i)?'饱满':i.voice_preset==='harmonic'?harmonicLabels.get(i.fullness||'natural'):
   i.voice_preset==='archPitch'?fullnessLabels.get(i.fullness||'base'):'';
 const mix=mixLabel(i);
 const backing=i.backing_semitones?backingLabel(i):'';
 const detail=i.voice_preset==='ddsp'?[i.ddsp_protect!==false&&'基频保护',i.ddsp_support!==false&&'高音力度补偿'].filter(Boolean).join(' · '):'';
 return [backing,mix,detail,i.body_dynamics===true&&'本色力度',name,harmonyLabel(i),!full&&i.dereverb&&'去混响',mode].filter(Boolean).join(' · ')
}
function harmonySkipped(i){
 return i?.harmony_processing?.converted===false
}
function harmonyLabel(i){
 if(harmonySkipped(i))return '无独立和声';
 if(i.ai_harmony)return 'AI 和声 '+sign(i.harmony_gain_db??0)+' dB';
 return i.lead_only&&(i.quality!=='full'||i.mix_mode==='ensemble')?'保留原和声':''
}
function mixLabel(i){
 return i.mix_mode==='ensemble'?'分轨混音':'历史混音'
}
const engineName=engine=>engine.letter+' · '+engine.label;
function setPitchEngines(info){
 const list=info?.pitchEngines;
 if(!Array.isArray(list)||!list.some(e=>e.key===info.pitchDefault)){
  pitchEngines=[];defaultEngine='';
  $('pitchEngine').disabled=true;
  options('pitchEngine',[['','请重启工作室后刷新']]);
 }else{
  pitchEngines=list;defaultEngine=info.pitchDefault;
  const keep=pitchEngines.some(e=>e.key===val('pitchEngine'));
  options('pitchEngine',list.map(e=>[e.key,engineName(e)]),keep?val('pitchEngine'):defaultEngine);
  $('pitchEngine').disabled=false
 }
 syncHarmony();
 if(lib)rows()
}
function savedEngine(i){
 // The original parts pipeline used Signalsmith before engine selection was introduced.
 if(i.backing_mode==='parts')return pitchEngines.find(e=>e.key===(i.pitch_engine??'base'))
}
function backingLabel(i){
 if(i.backing_semitones===0)return '伴奏原调';
 const saved=savedEngine(i);
 if(saved)return engineName(saved);
 if(i.backing_mode==='parts')return i.pitch_engine?'历史分声部移调':'分声部移调';
 return i.backing_mode==='smart'?'鼓点保护':'整体移调'
}
function productionNote(i){
 const note=$('productionNote');
 note.hidden=!i;
 if(!i)return;
 const strings=a=>Array.isArray(a)?a.filter(v=>typeof v==='string'&&v):[];
 const plugins=strings(i.production?.plugins), warnings=strings(i.production?.fallbacks);
 if(harmonySkipped(i)&&i.harmony_processing.reason)warnings.push(i.harmony_processing.reason);
 note.textContent=[backingLabel(i),
  mixLabel(i),harmonyLabel(i),...plugins,...warnings].filter(Boolean).join(' · ');
 note.classList.toggle('warning',!!warnings.length)
}
function rows(){
 if(!lib)return;const parent=$('history');parent.replaceChildren();
 productionNote(active?.info);
 $('handoff').hidden=!active;
 $('exportFl').textContent=active?.info.ai_harmony?'导出 FL Studio 四轨':'导出 FL Studio 三轨';
 for(const h of lib.history){
  if((listMode==='history')!==!!h.archived)continue;
  const i=h.info;if(listMode==='related'&&i.input!==activeSong()?.name)continue;
  const sel=h.name===active?.name;
  const key=i.voice_semitones?sign(i.voice_semitones)+' 半音':'原调';
  const desc=[takeSettings(i),key].filter(Boolean).join(' · ')+'  ·  共振峰 '+sign(i.formant_semitones||0)+(i.voice_preset==='ddsp'?'  ·  DDSP 6.3':'  ·  索引 '+Math.round(i.index_rate*100)+'%')+(i.full_song?'':'  ·  片段 '+fmt(i.offset_seconds))+(i.auto_guide?(i.guide_processing?.changed?' · 导唱优化':' · 导唱原样保留'):'')+(i.lift?' · 补偿':'')+(i.compress?' · 压缩':'');
  let el=item((listMode!=='related'?title(i.input)+'  /  ':'')+voiceOf(h),desc,sel,()=>{
    if(sel){$('play').click();return}
    if(i.input!==activeSong()?.name){const song=lib.songs.find(t=>t.name===i.input);if(song){$('song').value=song.id;populate()}}
    selectTake(h,true)
  });
  el.append(make('small','itemtime',fmt(i.duration_seconds)));
  const use=make('button','use','套用参数');use.onclick=()=>apply(h);el.append(use);parent.append(el)
 }
 $('count').textContent=parent.children.length;if(!parent.children.length)parent.append(make('div','empty',listMode==='history'?'暂无可复用的历史参数':'暂无作品，生成后可在这里切换版本'))
}
const defaultRoom=()=>studioVoices.has(val('voice'))?8:10;
const controls=[
 ['formant','共振峰',-3,3,.1,0,v=>sign(v)+' 半音'],
 ['rate','索引率',0,100,1,52,v=>v+'%'],
 ['gain','人声音量',-12,12,.5,0,v=>sign(v)+' dB'],
 ['harmonyGain','和声音量',-12,6,.5,0,v=>sign(v)+' dB'],
 ['room','成品混响',0,30,.5,defaultRoom(),v=>v+'%']
];
for(const [id,label,min,max,step,value,show] of controls){
 const box=make('div','range'),lab=make('label','',label),e=make('input'),out=make('output');
 Object.assign(e,{id,type:'range',min,max,step,value});lab.htmlFor=id;box.append(lab,e,out);
 $(id==='harmonyGain'?'harmonyBox':'sliders').append(box);
 e.oninput=()=>{fill(e);out.textContent=show(+e.value)};
 e.ondblclick=()=>{e.value=id==='room'?defaultRoom():value;e.oninput()};e.oninput()
}
function manualBacking(n){return Math.abs(n)===12?0:n}
function pitchValue(){
 const n=$('manual').valueAsNumber;
 return Number.isInteger(n)&&Math.abs(n)<=12?n:null
}
function pitchLabel(){
 const n=pitchValue();
 if(n===null){
  $('backKey').textContent=$('mixHint').textContent='';
  $('pitchHint').hidden=false;$('pitchHint').textContent='请输入 −12 至 +12 之间的整数半音。';return
 }
 const backing=manualBacking(n);
 $('backKey').textContent=backing===0?'伴奏保持原调':'伴奏 '+sign(backing)+' 半音';
 const engine=pitchEngines.find(e=>e.key===val('pitchEngine'));
 const ai=$('aiHarmony').checked;
 let hint=engine?.note||'';
 if(engine&&backing===0){
  if(n===12)hint='主唱升一个八度，'+(ai?'AI 和声与':'')+'伴奏保持原调，跳过移调处理。';
  else if(n===-12)hint=(ai?'主唱与 AI 和声':'主唱')+'降一个八度，伴奏保持原调并跳过移调。';
  else hint='原调直接使用伴奏，跳过移调处理。'
 }
 $('mixHint').textContent=hint;
 const stats=lib?.history.find(h=>h.info.full_song&&h.info.input===activeSong()?.name&&h.info.input_hz_p10_median_p90)?.info;
 const upper=stats?.input_hz_p10_median_p90[2]*2**(n/12);
 $('pitchHint').hidden=!(upper>770);
 if(upper>770)$('pitchHint').textContent='约一成有声帧预计超过 '+Math.round(upper)+' Hz，建议先试听副歌。'
}
function setPitch(n){
 $('manual').value=n;pitchLabel()
}
$('manual').oninput=pitchLabel;
all('[data-step]').forEach(b=>b.onclick=()=>{
 $('manual').stepUp(Number(b.dataset.step));pitchLabel()
});
function setQuality(mode,lead=false,dereverb=false){
 const quality=['seven','guide'].includes(mode)?mode:'full';
 $('quality').value=quality;
 $('lead').checked=quality==='full'||(quality!=='guide'&&!!lead);
 $('dereverb').checked=quality==='full'||(quality==='seven'&&!!dereverb);
 scope()
}
function separationWarning(){
 const quality=val('quality');
 if(quality!=='full'&&quality!=='seven')return '';
 if(!lib?.separation)return '请重新启动工作室以使用七模型和完整流程。';
 const lead=$('lead').checked, dry=$('dereverb').checked;
 return lib.separation[quality==='full'||(lead&&dry)?'full':lead?'lead':dry?'dereverb':'seven']
}
function scope(){
 const quality=val('quality'),guide=quality==='guide',warning=separationWarning();
 const status={
  full:'先分离主唱与和声，再对导唱去混响。成品混响可单独调整。',
  seven:'相同选段可复用七模型分轨。分离主唱后可单独处理和声。',
  guide:'直接使用导唱和伴奏，跳过分离。'
 };
 $('stemStatus').textContent=warning||status[quality];
 $('stemStatus').classList.toggle('warning',!!warning);
 $('stemStatus').hidden=!warning&&quality!=='guide';
 $('quality').title=warning||status[quality];
 $('guideOptions').hidden=!guide;$('ranges').hidden=$('sepSwitches').hidden=guide;
 $('sepSwitches').hidden=quality!=='seven';
 $('lead').disabled=guide||quality==='full';
 $('dereverb').disabled=quality!=='seven';
 syncHarmony();
 $('generate').innerHTML='<span data-icon="spark"></span>'+($('clip').checked?'生成片段':'开始翻唱');icon($('generate').firstChild,'spark');
 $('scope').textContent=($('clip').checked?'处理片段':'本机处理')+'  ·  44.1 kHz / 24 bit WAV'
}
function syncHarmony(){
 const quality=val('quality');
 const lead=quality==='full'||(quality==='seven'&&$('lead').checked);
 const ddsp=val('voice')==='ddsp';
 const missingHarmony=ddsp&&!lib.voices.stage21;
 const supported=harmonyVoices.has(val('voice'))&&!missingHarmony;
 const eligible=supported&&lead;
 const enabled=eligible&&(harmonyPreference??(quality==='full'));
 $('aiHarmony').disabled=!eligible;$('aiHarmony').checked=enabled;
 $('harmonyGain').disabled=$('harmonyGain').closest('.range').hidden=!enabled;
 $('harmonyHint').textContent=quality==='guide'?'独立导唱没有可分离的和声轨。':
  missingHarmony?'AI 和声需要安装全音域增强版。':
  !supported?'当前音色不支持 AI 和声。':
  !lead?'请先开启「分离主唱与和声」。':
  enabled&&ddsp?'全音域增强版演唱和声，手动升 12 半音时和声保持原调。':
  enabled?'转换原有和声。多声部重叠时，建议先试听副歌。':'保留伴奏中的原和声。';
 pitchLabel()
}
function apply(h){
 const i=h.info;
 if(!availableVoices().includes(i.voice_preset))return toast('这个版本的模型当前不可用，仍可试听');
 showVoices(i.voice_preset);
 const levels=levelsFor(i.voice_preset);
 $('fullness').value=!$('fullness').disabled&&levels.has(i.fullness)?i.fullness:levels.keys().next().value;
 const legacy=['octave','octave9','post12'].includes(i.requested_pitch);
 const requested=Number(legacy?12:i.requested_pitch==='auto'?i.voice_semitones:i.requested_pitch??i.voice_semitones??defaultPitch);
 setPitch(requested);
 $('lift').checked=!!i.lift;$('compress').checked=!!i.compress;$('autoGuide').checked=!!i.auto_guide;
 if(i.voice_preset==='ddsp'){
  $('ddspProtect').checked=i.ddsp_protect!==false;
  $('ddspSupport').checked=i.ddsp_support!==false;
 }
 if(i.voice_preset==='stage21'){bodyPreference=i.body_dynamics===true;updateBody()}
 const saved=savedEngine(i);
 $('pitchEngine').value=saved?.key??defaultEngine;
 const migrated=i.mix_mode!=='ensemble';
 harmonyPreference=!migrated&&i.ai_harmony===true;
 $('harmonyGain').value=migrated?0:i.harmony_gain_db??0;$('harmonyGain').oninput();syncHarmony();
 setQuality(i.quality,i.lead_only,i.dereverb);
 for(const [key,value] of Object.entries({formant:i.formant_semitones||0,rate:$('rate').disabled?52:i.index_rate*100,gain:i.vocal_gain_db,room:i.room*100})){$(key).value=value;$(key).oninput()}
 if(i.input===activeSong()?.name){
  $('sections').value=(i.instrumental_sections_seconds||[]).map(a=>a.join('-')).join(', ');
  $('clip').checked=!i.full_song;$('start').value=i.offset_seconds;$('duration').value=i.full_song?20:i.duration_seconds;
  const b=lib.songs.find(s=>s.name===i.backing_input);if(i.quality==='guide')$('backing').value=b?.id||''
 }else{$('sections').value='';if(i.quality==='guide')$('backing').value=''}
 scope();
 const changed=!['full','seven','guide'].includes(i.quality);
 const target=manualBacking(requested);
 const shifted=Number.isInteger(target)&&Number.isInteger(i.backing_semitones)&&i.backing_semitones!==target;
 toast(['已套用参数',migrated&&'新作品改用分轨混音，AI 和声已关闭',
  !saved&&defaultEngine&&'伴奏移调改用 '+$('pitchEngine').selectedOptions[0].textContent,
  shifted&&('伴奏从 '+sign(i.backing_semitones)+(target===0?' 半音改为原调':' 改为 '+sign(target)+' 半音')),
  retiredRich(i)&&'饱满档已停用，改用自然档',changed&&'原分离方式已停用，改用完整流程',
  legacy&&'升八度已改为模型直接 +12 半音',i.requested_pitch==='auto'&&'已沿用旧作品的实际音高',
  requested===12&&$('aiHarmony').checked&&i.harmony_processing?.semitones===12&&'新作品的 AI 和声保持原调'].filter(Boolean).join('，'))
}
function resetMix(){
 const stage=studioVoices.has(val('voice'));
 $('pitchEngine').value=defaultEngine;
 harmonyPreference=null;
 $('harmonyGain').value=0;$('harmonyGain').oninput();
 syncHarmony();
 $('autoGuide').checked=true;
 $('lift').checked=$('compress').checked=stage;
 $('ddspProtect').checked=$('ddspSupport').checked=true;
 bodyPreference=true;updateBody();
 $('room').value=defaultRoom();$('room').oninput()
}
$('reset').onclick=()=>{
 showVoices();
 for(const [id,,,,,v] of controls){$(id).value=v;$(id).oninput()}
 setQuality('full');setPitch(defaultPitch);
 $('fullness').selectedIndex=0;
 resetMix();$('clip').checked=false;$('start').value=0;$('duration').value=20;$('sections').value='';scope()
};
$('quality').onchange=()=>setQuality(val('quality'));
$('aiHarmony').onchange=()=>{harmonyPreference=$('aiHarmony').checked;syncHarmony()};
$('pitchEngine').onchange=pitchLabel;
$('lead').onchange=$('dereverb').onchange=$('clip').onchange=scope;
$('current').onclick=()=>{$('start').value=Math.max(0,audio.currentTime-(track?.off||0)+(active?.info.offset_seconds||0)).toFixed(1);$('clip').checked=true;scope()};
$('voice').onchange=updateVoice;$('song').onchange=chooseSong;$('refresh').onclick=async()=>{await Promise.all([loadLibrary(),listenHome()]);toast('已刷新')};
function playbackStart(){return Math.max(0,Math.floor(audio.currentTime-(track?.off||0)+(active?.info.offset_seconds||0)))}
function generate(short){
 if(!activeSong())return toast('请先选择一首歌');
 const pitch=pitchValue();
 if(pitch===null)return toast('请输入 −12 至 +12 之间的整数半音。');
 if(!val('pitchEngine'))return toast('尚未读取移调算法，请确认工作室已更新并刷新');
 if(!val('voice'))return toast('缺少可用的声音模型，请检查权重和索引后刷新');
 const warning=separationWarning();if(warning)return toast(warning);
 const guide=val('quality')==='guide',clip=short||$('clip').checked;
 if(guide&&!val('backing'))return toast('请先导入另一条对齐的伴奏');
 const start=short?playbackStart():Number(val('start'));
 let sections=val('sections');
 if(short){
   sections=sections.split(/[,;，；]/).map(t=>t.split('-').map(Number)).filter(([a,b])=>b>start&&a<start+20)
     .map(([a,b])=>[Math.max(0,a-start),Math.min(20,b-start)].join('-')).join(',')
 }
 run({action:'sing',song:val('song'),voice:val('voice'),backing:guide?val('backing'):null,
  backing_mode:'parts',pitch_engine:val('pitchEngine'),mix_mode:'ensemble',
  ...($('aiHarmony').checked&&!$('aiHarmony').disabled?{ai_harmony:true,harmony_gain_db:+val('harmonyGain')}:{}),
  fullness:$('fullness').disabled?'base':val('fullness'),dereverb:!guide&&$('dereverb').checked,
  auto_guide:$('autoGuide').checked,lift:$('lift').checked,compress:$('compress').checked,
  ...(val('voice')==='ddsp'?{ddsp_protect:$('ddspProtect').checked,ddsp_support:$('ddspSupport').checked}:{}),
  ...($('bodyDynamics').checked&&!$('bodyDynamics').disabled?{body_dynamics:true}:{}),
  pitch:String(pitch),quality:val('quality'),
  gain:+val('gain'),formant:+val('formant'),rate:val('voice')==='ddsp'?0:val('rate')/100,room:val('room')/100,
  clip,start,duration:short?20:Number(val('duration')),sections,lead:!guide&&$('lead').checked})
}
$('generate').onclick=()=>generate(false);$('sample').onclick=()=>generate(true);
function renderCandidates(){
 const p=$('candidates');p.replaceChildren();const q=val('filter').toLowerCase();
 for(const c of lib.candidates){
  if(!(c.name+c.title+c.part).toLowerCase().includes(q))continue;
  const reserved=c.name.startsWith('BV1bgcDzkEke');
  let b=make('input');b.type='checkbox';b.checked=selected.has(c.id);b.disabled=reserved;b.ariaLabel=c.title;
  b.onchange=()=>{if(b.checked)selected.add(c.id);else selected.delete(c.id);countSelected()};
  const el=item(c.title,(reserved?'验证曲 · 不进训练集  /  ':'')+c.name+(c.duration?'  ·  '+fmt(c.duration):''),false,()=>{
    audio.pause();const a=$('materialAudio');a.src='/audio/'+c.id;$('previewName').textContent=c.part||c.title;a.play()
  });el.prepend(b);p.append(el)
 }
 $('candidateCount').textContent=p.children.length;countSelected()
}
function countSelected(){$('selectedCount').textContent='已选 '+selected.size}
$('filter').oninput=renderCandidates;$('clearSelection').onclick=()=>{selected.clear();renderCandidates()};
$('importBili').onclick=()=>run({action:'import',videos:val('videos')});
$('prepare').onclick=()=>{if(!selected.size)return toast('请先选择候选音轨');run({action:'prepare',ids:[...selected],kind:val('origin'),separate:$('split').checked})};
function dataset(){return lib.datasets.find(d=>d.name===val('dataset'))}
function estimate(){
 const d=dataset(),n=Number(val('epochs'))*Number(val('rounds'));
 $('estimate').textContent=d?'累计 '+n+' 轮，约 '+Math.ceil(d.clips/2)*n+' 步。每次循环结束后评估一次。':'请先在素材库准备训练集'
}
function showDataset(){
 const d=dataset(),p=$('sources');p.replaceChildren();$('stats').replaceChildren();
 const preview=$('sourceAudio');preview.pause();preview.hidden=true;
 if(d){
  for(const [k,v] of [['通过片段',d.clips],['总时长',fmt(d.seconds)],['C5 及以上',d.c5_s+' 秒']]){
   const el=make('div');el.append(make('small','',k),make('strong','',v));$('stats').append(el)
  }
  const extra=d.reserved||[];
  for(const r of [...d.rows.filter(r=>r.preview),...extra,...d.rows.filter(r=>!r.preview)]){
   const caption=r.reason?'仅试听 · '+r.reason:(r.solo?'新独唱 · ':r.preview?'增补 · ':'')+r.origin+' · '+r.clips+' 段 · C5 以上 '+r.c5_s+' 秒'+(r.e5_s?' · 双测 E5 以上 '+r.e5_s+' 秒':'');
   let row=make('div','item'),text=make('div','itemname');text.append(make('b','',r.name+(r.preview?' · '+fmt(r.offset):'')),make('small','',caption));
   if(r.preview){
    const b=make('button','use','试听');
    b.onclick=()=>{audio.pause();$('materialAudio').pause();preview.hidden=false;preview.src='/audio/'+r.preview;preview.play().catch(()=>toast('无法播放该片段'))};
    row.append(b)
   }
   text.title=caption;row.append(text,make('span','',r.reason?'备用':fmt(r.seconds)));p.append(row)
  }
 }
 const runs=$('runs');runs.replaceChildren();
 for(const [k,r] of Object.entries(lib.voices)){
  if(!r.summary)continue;
  const row=make('div','item'),b=make('button','use','用于翻唱');
  b.onclick=()=>{showVoices(k);page('home')};
  row.append(make('span','space',r.label+' · 高音达标 '+(r.summary.within_50_cents_pct??'—')+'%'),b);runs.append(row)
 }
 if(!runs.children.length)runs.append(make('p','','浏览器中完成循环训练后，这里会显示每次评估结果。'));
 estimate()
}
$('dataset').onchange=showDataset;$('epochs').oninput=$('rounds').oninput=estimate;
$('trainButton').onclick=()=>{
 if(!dataset())return toast('没有可用的训练集');
 const req={action:'train',dataset:val('dataset'),parent:val('parent'),rounds:Number(val('rounds')),epochs:Number(val('epochs')),learning_rate:Number(val('learningRate')),segment_policy:val('segmentPolicy')};
 const settings=['parent','learningRate','segmentPolicy'].map(k=>$(k).selectedOptions[0].textContent).join('，');
 dialog('开始训练',req.dataset+' 数据集，共 '+dataset().clips+' 段。'+$('estimate').textContent+'\n'+settings+'。\n会在本机新建模型目录，训练可能占用数 GB 磁盘空间。',()=>run(req),'确认训练')
};
function page(name,fromHistory=false){
 const sections=['home','train','materials','archive'];
 if(!sections.includes(name))name='home';
 const hash=name==='home'?'':'#'+name;
 if(!fromHistory&&location.hash!==hash)history.pushState(null,'',location.pathname+location.search+hash);
 for(const k of sections)$(k).hidden=k!==name;
 all('[data-page]').forEach(b=>{const on=b.dataset.page===name;b.classList.toggle('on',on);
   if(on)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current')});
 if(name!=='home')audio.pause();if(name!=='materials')$('materialAudio').pause();if(name!=='train')$('sourceAudio').pause();
 if(name==='archive')loadArchive();else $('archiveAudio').pause();
 if(name==='home')draw();window.scrollTo(0,0)
}
all('[data-page]').forEach(b=>b.onclick=()=>page(b.dataset.page));
window.addEventListener('popstate',()=>page(location.hash.slice(1),true));
let lastBest;
function jobView(j){
 const t=j.background||{};$('longrun').hidden=!t.status;
 if(t.status){
  $('longPct').textContent=(t.pct||0)+'%';
  $('longProgress').value=t.pct||0;
  $('longDetails').textContent='真人 '+(t.real||0)+' 段 · AI '+(t.ai||0)+' 段 · 仅真人检索 · '+(t.epoch||0)+' / '+(t.total||60)+' 轮';
  const detail=(t.message||'').replace(/^第 \d+\/(\d+) 轮 · /,'第 $1 轮后验证 · ');
  $('longBest').textContent=(t.best?'优选第 '+t.best+' 轮 · 《茜》高音跟随 '+t.best_high+'%':'每 10 轮验证一次')+'　'+(t.status==='done'?'训练已完成':detail);
  if(t.best&&t.best!==lastBest){lastBest=t.best;loadLibrary()}
 }
 lastJob=j;jobBusy=['busy','stopping'].includes(j.status);$('job').hidden=['idle','done','cancelled'].includes(j.status);
 for(const id of ['generate','sample','importBili','prepare','trainButton'])$(id).disabled=jobBusy||(id==='trainButton'&&t.status==='busy');
 $('jobTitle').textContent=j.title||'';$('jobMsg').textContent=j.message||'';$('jobPct').textContent=Math.round(j.progress||0)+'%';$('progress').value=j.progress||0;
 $('cancel').textContent=jobBusy?'停止':'收起';
 if($('dialog').open&&$('dialogTitle').textContent==='任务日志')showLog()
}
async function transfer(app,launch=false){
 if(!active)throw Error('请先选择一个已生成的版本');
 const compressed=active.info.compress, skipped=harmonySkipped(active.info);
 const result=await api('transfer',{app,take:active.name,launch});
 if(app==='fl'){
  const tip=compressed?'主唱已压缩，请先旁路额外压缩器。':'可在 02 主唱轨试用 Fruity Limiter 的 COMP 模式。';
  let tracks='请将伴奏、主唱、混响三轨对齐。';
  if(result.tracks===4)tracks=skipped?'本曲无独立和声，04 和声轨静音。请将乐器、主唱和混响三轨对齐。':
    '请将乐器、主唱、混响和 AI 和声四轨对齐。和声已含空间效果，请勿额外叠加混音伴奏。';
  dialog('FL Studio 分轨已保存',result.folder+'\n\n'+tracks+'合计比成品低约 5 dB，留给混音使用。'+tip);
  return
 }
 await loadLibrary();
 dialog('导唱已准备好',result.folder+'\\'+result.guide+'\n\n在 Melodyne 里保留原调和开头空白，另存为新文件并导出完整 WAV。回到当前版本，点「导入修好的人声并配对伴奏」。')
}
$('editGuide').onclick=()=>transfer('melodyne');
$('openGuide').onclick=()=>transfer('melodyne',true);
$('exportFl').onclick=()=>transfer('fl');
$('returnGuide').onclick=()=>{
 if(!active)return toast('请先选择要配对的翻唱版本');
 $('revised').click()
};
$('revised').onchange=async()=>{
 const file=$('revised').files[0];$('revised').value='';if(!file||!active)return;
 const pair=await api('transfer',{app:'melodyne',take:active.name});
 if([pair.guide,pair.backing].includes(file.name))return toast('请将修好的导唱另存为新的文件名');
 const {name}=await api('song',null,file);
 await loadLibrary(name);setQuality('guide');
 $('backing').value=lib.songs.find(s=>s.name===pair.backing)?.id||'';
 $('sections').value='';$('clip').checked=false;scope();
 toast('已配对原调伴奏，生成前请确认音高设置')
};
function showLog(){
 if(!$('dialog').open)dialog('任务日志','');
 const b=$('dialogBody');b.textContent=(lastJob.log||[]).join('\n')||'等待任务输出';b.scrollTop=b.scrollHeight
}
$('logs').onclick=showLog;
$('cancel').onclick=()=>{if(!jobBusy){$('job').hidden=true;return}dialog('停止任务','将停止本次处理，未保存的训练进度会丢失。',async()=>jobView(await api('cancel',{})),'停止当前任务')};
async function run(req){
 if(jobBusy)return toast('已有任务运行中');
 jobBusy=true;try{jobView(await api('run',req));window.scrollTo({top:0,behavior:'smooth'})}catch(e){jobBusy=false;toast(e.message)}
}
let stopped=false;
async function poll(){
 if(stopped)return;
 try{
  const j=await api('job'),completed=lastJob&&j.status==='done'&&(j.id!==lastJob.id||lastJob.status!=='done');
  jobView(j);
  if(completed){
   await loadLibrary(j.result);toast(j.title+' 已完成');
   if(j.title==='筛选人声素材'){selected.clear();renderCandidates();$('dataset').selectedIndex=0;showDataset();page('train')}
  }
 }catch(e){$('device').textContent='连接中断，请重新启动'}
 setTimeout(poll,jobBusy?850:3000)
}
async function uploadFiles(files,candidate){
 if(busyLoad)return;
 busyLoad=true;
 try{for(const file of files){
  toast('正在导入 '+file.name);
  const {name}=await api(candidate?'candidate':'song',null,file);await loadLibrary(candidate?null:name);toast('已导入 '+name)
 }}finally{busyLoad=false}
}
for(const [btn,id,material] of [['browse','localSong',false],['importLocal','candidateFile',true]]){
 $(btn).onclick=()=>$(id).click();$(id).onchange=()=>{const files=[...$(id).files];$(id).value='';uploadFiles(files,material)}
}
$('dropzone').ondragover=e=>{e.preventDefault();$('dropzone').classList.add('drag')};
$('dropzone').ondragleave=()=>$('dropzone').classList.remove('drag');
$('dropzone').ondrop=e=>{e.preventDefault();$('dropzone').classList.remove('drag');uploadFiles([...e.dataTransfer.files],false)};
async function listenHome(){
 const info=await api('about').catch(()=>null);
 if(info){supportsBody=info.bodyDynamics===true;updateBody()}
 if(info||!defaultEngine)setPitchEngines(info);
}
$('help').onclick=()=>dialog('使用说明',[
 '点击曲名切换歌曲，或把本机音频拖到播放区。已生成的版本可按当前时间切换，点「套用参数」恢复设置。',
 '默认用七模型提取人声，再分主唱、去混响。选「Ugamii 七模型」可分别开关后两步。成品混响单独调节，设为 0 可关闭。',
 '优先选用 DDSP 高音增强版，基频保护在生成时保持高音厚度，高音力度补偿只托住仍偏轻的长音。切换到全音域增强版或常规版可使用旧版音色。',
 '双级压缩平衡峰值与乐句音量，动态 EQ 控制刺耳频段。可单独调节 AI 和声音量，和声密集时建议先试听副歌。',
 '可先在「乐器移调对比」试听，再按相同字母选定伴奏算法。手动 +12 时仅主唱升八度，AI 和声与伴奏保持原调。手动 −12 时主唱与 AI 和声降八度，伴奏保持原调。其他手动音高下，伴奏跟随人声移调。作品记录会列出所用算法和插件。',
 '人声音高按所选半音数直接生成，默认升 5 个半音。选择 0 可保持原调。',
 '在「音频归档」搜索历史作品与分轨。已停用音色的作品仍可试听和导出。',
 '素材库可导入、试听和筛选歌声。模型训练支持自动重复多轮、保存每次权重并对照《茜》。',
 '歌曲在本机处理。成品和分轨位于项目的「输出」目录。关闭标签不会停止训练，右上角电源键可关闭本地服务。'
].join('\n\n'));
$('quit').onclick=()=>dialog('关闭本地工作室','浏览器标签页关闭后，服务仍可在后台运行。要立即停止服务吗？',async()=>{await api('quit',{});stopped=true;audio.pause();$('materialAudio').pause();$('device').textContent='已关闭';dialog('服务已关闭','重新双击「tomorin_sing.bat」即可启动。')},'关闭服务');
setPitch(defaultPitch);listenHome();loadLibrary().then(poll);
