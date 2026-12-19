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
let lib, active=null, track, listMode='related', pitch=defaultPitch, timer, serial=0, lastJob, jobBusy=false, peaks=[], busyLoad=false;
const audio=$('audio'), selected=new Set(), labels={'成品':'成品','source':'原曲','01':'原人声','02':'伴奏','03':'主唱','04':'和声','05':'AI 干声','06':'混音人声','07':'混音伴奏','08':'去混响导唱'};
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
 $('sections').value='';$('clip').checked=false;$('start').value=0;scope();pitchLabel()
}
const voiceText=k=>lib.voices[k]?.label||'暂无可用音色';
const harmonicLabels=new Map(Array.from($('fullness').options,o=>[o.value,o.textContent]));
const fullnessLabels=new Map([['base','现状'],['dynamics','自主力度'],['source','声源饱满'],['both','两者组合']]);
const silkLabels=new Map([['natural','D 五项联合重训']]);
const studioVoices=new Map([['stage15','X'],['stage14','W'],['stage06','E']]);
const naturalLabels=new Map([['natural','自然 · 内置乐句规划']]);
const voiceLevels=new Map([['harmonic',harmonicLabels],['silk',silkLabels],['archPitch',fullnessLabels],
 ...Array.from(studioVoices.keys(),key=>[key,naturalLabels])]);
const levelsFor=k=>voiceLevels.get(k)||fullnessLabels;
const retiredRich=i=>i.voice_preset==='harmonic'&&i.fullness==='rich';
function showVoices(preferred,expand=false){
 const order=[...studioVoices.keys(),'harmonic','silk','archPitch','selected','classic'];
 const keys=[...order.filter(k=>lib.voices[k]),...Object.keys(lib.voices).filter(k=>k.startsWith('run'))];
 const current=keys.includes(preferred)?preferred:keys[0];
 const open=keys.length>1&&(expand||current!==keys[0]);
 $('modelArchive').hidden=keys.length<2;
 $('modelArchive').setAttribute('aria-expanded',open);
 $('voiceShelf').hidden=!open;
 const visible=open?keys:keys.slice(0,1);
 $('voice').size=Math.min(visible.length,6);
 options('voice',visible.map(k=>[k,voiceText(k)]),current);
 updateVoice()
}
$('modelArchive').onclick=()=>{
 const open=$('voiceShelf').hidden;
 showVoices(null,open);
 if(open)$('voice').focus()
};
function updateVoice(){
 const preset=val('voice'), hasLevels=voiceLevels.has(preset);
 $('voiceLabel').textContent=(!preset||preset.startsWith('run')||preset==='classic'?'':'高松灯 · ')+voiceText(preset);
 const primary=studioVoices.get($('voice').options[0]?.value);
 $('modelArchive').textContent=$('voiceShelf').hidden?'模型归档':$('voice').selectedIndex===0?'收起归档':
   primary?'回到 '+primary+' 版':'回到默认';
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
 slider.title=fixed?'该实验按 52% 检索率训练和验证':'';
 slider.closest('.range').hidden=fixed;
 $('rateNote').hidden=!fixed;
 $('rateNote').textContent='固定索引率 '+slider.value+'%';
}
function voiceOf(h){
 const i=h.info,k=i.voice_preset;
 if(['selected','high','pure20','focus20'].includes(k))return i.voice?.split(' RVC')[0]||voiceText(k);
 if(k==='custom')return i.voice.split('.')[0];
 return lib.voices[k]?voiceText(k):(i.voice?.split(' RVC')[0]||'历史版本')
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
 const original=lib.songs.find(t=>t.name===active?.info.input)||activeSong();
 if(original)d.source=original;
 return d
}
function selectTake(h,autoplay){
 const keep=$('sync').checked&&active?.info.input===h.info.input&&active?.info.offset_seconds===h.info.offset_seconds;
 const tag=keep&&h.files[track?.tag]?track.tag:'成品';active=h;selectTrack(tag,keep,autoplay);rows()
}
function selectTrack(tag,keep,auto){
 const obj=parts()[tag];if(!obj){audio.pause();audio.removeAttribute('src');audio.load();track=null;renderTabs();return}
 const off=tag==='source'?(active?.info.offset_seconds||0):0;
 switchAudio({...obj,tag,off,cap:tag==='source'?active?.info.duration_seconds:null},keep,auto)
}
function renderTabs(){
 $('stems').replaceChildren();
 const choices=parts();for(const key of ['source','成品','01','02','05','06','03','04','08','07']){
   if(!choices[key])continue;
   const b=make('button',key===track?.tag?'on':'',labels[key]);b.setAttribute('aria-pressed',key===track?.tag);b.onclick=()=>selectTrack(key,true,!audio.paused);$('stems').append(b)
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
 const mode=retiredRich(i)?'旧版饱满':i.voice_preset==='harmonic'?harmonicLabels.get(i.fullness||'natural'):
   i.voice_preset==='archPitch'?fullnessLabels.get(i.fullness||'base'):'';
 const mix=savedMode('mixMode',i.mix_mode).textContent;
 const backing=i.backing_semitones?backingLabel(i):'';
 return [backing,mix,name,!full&&i.lead_only&&'保留和声',!full&&i.dereverb&&'去混响',mode].filter(Boolean).join(' · ')
}
function savedMode(id,value){
 return Array.from($(id).options).find(o=>o.value===value)||Array.from($(id).options).find(o=>o.value==='classic')
}
function backingLabel(i){
 if(i.backing_semitones===0)return '伴奏原调';
 return i.backing_mode==='smart'?'保留鼓点':savedMode('backingMode',i.backing_mode).textContent
}
function productionNote(i){
 const note=$('productionNote');
 note.hidden=!i;
 if(!i)return;
 const strings=a=>Array.isArray(a)?a.filter(v=>typeof v==='string'&&v):[];
 const plugins=strings(i.production?.plugins), warnings=strings(i.production?.fallbacks);
 note.textContent=[backingLabel(i),
  savedMode('mixMode',i.mix_mode).textContent,...plugins,...warnings].join(' · ');
 note.classList.toggle('warning',!!warnings.length)
}
function rows(){
 if(!lib)return;const parent=$('history');parent.replaceChildren();
 productionNote(active?.info);
 $('handoff').hidden=!active;
 for(const h of lib.history){
  if((listMode==='history')!==!!h.archived)continue;
  const i=h.info;if(listMode==='related'&&i.input!==activeSong()?.name)continue;
  const sel=h.name===active?.name;
  const key=i.voice_semitones===12&&i.vocal_post_semitones?'升八度 ('+sign(i.rvc_semitones??i.svc_semitones)+' / '+sign(i.vocal_post_semitones)+')':i.voice_semitones?sign(i.voice_semitones)+' 半音':'原调';
  const desc=[takeSettings(i),key].filter(Boolean).join(' · ')+'  ·  共振峰 '+sign(i.formant_semitones||0)+'  ·  索引 '+Math.round(i.index_rate*100)+'%'+(i.full_song?'':'  ·  片段 '+fmt(i.offset_seconds))+(i.auto_guide?(i.guide_processing?.changed?' · 导唱优化':' · 导唱原样保留'):'')+(i.lift?' · 补偿':'')+(i.compress?' · 压缩':'');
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
const controls=[
 ['manual','移调',-12,12,1,0,v=>sign(v)+' 半音'],
 ['formant','共振峰',-3,3,.1,0,v=>sign(v)+' 半音'],
 ['rate','索引率',0,100,1,52,v=>v+'%'],
 ['gain','人声音量',-12,12,.5,0,v=>sign(v)+' dB'],
 ['room','成品混响',0,30,.5,10,v=>v+'%']
];
for(const [id,label,min,max,step,value,show] of controls){
 const box=make('div','range'),lab=make('label','',label),e=make('input'),out=make('output');
 Object.assign(e,{id,type:'range',min,max,step,value});lab.htmlFor=id;box.append(lab,e,out);$(id==='manual'?'manualWrap':'sliders').append(box);
 e.oninput=()=>{fill(e);out.textContent=show(+e.value);if(id==='manual')pitchLabel()};
 e.ondblclick=()=>{e.value=value;e.oninput()};e.oninput()
}
function pitchLabel(){
 const n=pitch==='manual'?Number(val('manual')):Number(pitch);
 const back=n>6?n-12:n< -6?n+12:n;
 $('backKey').textContent=pitch==='auto'?'自动选择八度':!back?'伴奏保持原调':'伴奏 '+sign(back)+' 半音';
 const stats=lib?.history.find(h=>h.info.full_song&&h.info.input===activeSong()?.name&&h.info.input_hz_p10_median_p90)?.info;
 const upper=stats?.input_hz_p10_median_p90[2]*2**((pitch==='auto'?stats?.automatic_voice_semitones:n)/12);
 $('pitchHint').hidden=!(upper>700);
 if(upper>700)$('pitchHint').textContent='按整曲历史估算，约一成有声音高会超过 '+Math.round(upper)+' Hz。建议先试听副歌，和原调比较。'
}
function setPitch(k){
 pitch=['auto','0','5'].includes(String(k))?String(k):'manual';
 if(pitch==='manual'&&k!=='manual'){$('manual').value=k;$('manual').oninput()}
 all('[data-key]').forEach(e=>{const active=e.dataset.key===pitch;e.classList.toggle('on',active);e.setAttribute('aria-pressed',String(active))});
 $('manualWrap').hidden=pitch!=='manual';pitchLabel()
}
all('[data-key]').forEach(b=>b.onclick=()=>setPitch(b.dataset.key));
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
    full:'保留原和声，成品混响可单独调整。',
  seven:'相同选段可复用七模型分轨。保留原和声时只转换主唱。',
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
 $('generate').innerHTML='<span data-icon="spark"></span>'+($('clip').checked?'生成片段':'开始翻唱');icon($('generate').firstChild,'spark');
 $('scope').textContent=($('clip').checked?'处理片段':'本机处理')+'  ·  44.1 kHz / 24 bit WAV'
}
function mixHint(){
 const backing=val('backingMode')==='parts'?'J 在一次伴奏分析中获取多个声部，原调时跳过。':'';
 $('mixHint').textContent=backing+({
  fusion:'优先使用本机插件匹配乐句音量和空间感。插件不可用时改用内置处理。',
  whole:'沿用 H 的本机插件，按乐句调整人声远近、伴奏避让和混响。插件不可用时改用内置处理。',
  auto:'沿用 C 版插件混音。插件不可用时改用内置处理。',
  native:'根据人声自动调整内置效果。',
  classic:'沿用原来的混音处理。'
 })[val('mixMode')]
 $('backingMode').title=$('mixMode').title=$('mixHint').textContent
}
function apply(h){
 const i=h.info;if(!Object.hasOwn(lib.voices,i.voice_preset))return toast('这个版本的模型当前不可用，仍可试听');
 showVoices(i.voice_preset);
 const levels=levelsFor(i.voice_preset);
 $('fullness').value=!$('fullness').disabled&&levels.has(i.fullness)?i.fullness:levels.keys().next().value;
 const legacy=['octave','octave9','post12'].includes(i.requested_pitch);
 setPitch(legacy?12:i.requested_pitch??i.voice_semitones??defaultPitch);
 $('lift').checked=!!i.lift;$('compress').checked=!!i.compress;$('autoGuide').checked=!!i.auto_guide;
 $('backingMode').value=savedMode('backingMode',i.backing_mode).value;
 $('mixMode').value=savedMode('mixMode',i.mix_mode).value;mixHint();
 setQuality(i.quality,i.lead_only,i.dereverb);
 for(const [key,value] of Object.entries({formant:i.formant_semitones||0,rate:$('rate').disabled?52:i.index_rate*100,gain:i.vocal_gain_db,room:i.room*100})){$(key).value=value;$(key).oninput()}
 if(i.input===activeSong()?.name){
  $('sections').value=(i.instrumental_sections_seconds||[]).map(a=>a.join('-')).join(', ');
  $('clip').checked=!i.full_song;$('start').value=i.offset_seconds;$('duration').value=i.full_song?20:i.duration_seconds;
  const b=lib.songs.find(s=>s.name===i.backing_input);if(i.quality==='guide')$('backing').value=b?.id||''
 }else{$('sections').value='';if(i.quality==='guide')$('backing').value=''}
 scope();
 const changed=!['full','seven','guide'].includes(i.quality);
 toast(['已套用参数',retiredRich(i)&&'旧版饱满档已停用，改用 A 原自然',changed&&'旧版分离已停用，改用完整流程',legacy&&'旧版升八度改为模型直接 +12 半音'].filter(Boolean).join('，'))
}
function resetMix(){
 const stage=studioVoices.has(val('voice'));
 $('backingMode').value=stage?'parts':'smart';
 $('mixMode').value=stage?'whole':'auto';mixHint();
 $('autoGuide').checked=true;
 $('lift').checked=$('compress').checked=stage;
 $('room').value=stage?8:10;$('room').oninput()
}
$('reset').onclick=()=>{
 showVoices();
 for(const [id,,,,,v] of controls){$(id).value=v;$(id).oninput()}
 setQuality('full');setPitch(defaultPitch);
 $('fullness').selectedIndex=0;
 resetMix();$('clip').checked=false;$('start').value=0;$('duration').value=20;$('sections').value='';scope()
};
$('quality').onchange=()=>setQuality(val('quality'));
$('backingMode').onchange=$('mixMode').onchange=mixHint;
$('lead').onchange=$('dereverb').onchange=$('clip').onchange=scope;
$('current').onclick=()=>{$('start').value=Math.max(0,audio.currentTime-(track?.off||0)+(active?.info.offset_seconds||0)).toFixed(1);$('clip').checked=true;scope()};
$('voice').onchange=updateVoice;$('song').onchange=chooseSong;$('refresh').onclick=async()=>{await Promise.all([loadLibrary(),listenHome()]);toast('已刷新')};
function playbackStart(){return Math.max(0,Math.floor(audio.currentTime-(track?.off||0)+(active?.info.offset_seconds||0)))}
function generate(short){
 if(!activeSong())return toast('请先选择一首歌');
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
  backing_mode:val('backingMode'),mix_mode:val('mixMode'),
  fullness:$('fullness').disabled?'base':val('fullness'),dereverb:!guide&&$('dereverb').checked,
  auto_guide:$('autoGuide').checked,lift:$('lift').checked,compress:$('compress').checked,
  pitch:pitch==='manual'?val('manual'):pitch,quality:val('quality'),
  gain:+val('gain'),formant:+val('formant'),rate:val('rate')/100,room:val('room')/100,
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
 const compressed=active.info.compress;
 const result=await api('transfer',{app,take:active.name,launch});
 if(app==='fl'){
  const tip=compressed?'主唱已轻压缩，请先旁路额外压缩器。':'可在 02 主唱轨试用 Fruity Limiter 的 COMP 模式。';
  dialog('FL Studio 分轨已保存',result.folder+'\n\n请将伴奏、主唱、混响三轨拖入空白工程，对齐第一拍。三轨合计比成品低约 5 dB，留给混音使用。'+tip);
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
let listen11=false,listen11extra=false;
async function listenHome(){
 // Static files can also be served by a running older process. Keep the
 // original links unless the new service has checked every delivery.
 let ready=false,extra=false;
 try{
   const info=await api('about');
   ready=info.studio11===true && (await api('listen11/available')).ready===true;
   extra=ready && info.studio11extra===true && (await api('listen11/extra')).ready===true;
 }catch{}
 if(ready===listen11 && extra===listen11extra)return;
 const root=ready?'/listen11/':'/listen/';
 const standards=[['浪漫血液','林俊杰','romance'],['黑色幽默','周杰伦','nocturne']];
 const albums=ready?[['搁浅','周杰伦','shore'],['普通朋友','陶喆','friends']]:standards;
 if(extra)albums.push(...standards);
 const shelf=document.querySelector('.duel .albums');
 while(shelf.children.length>albums.length)shelf.lastElementChild.remove();
 while(shelf.children.length<albums.length)shelf.append(shelf.firstElementChild.cloneNode(true));
 document.querySelector('#nav a').href=root;
 const tag=document.querySelector('.duel .tag');
 tag.textContent=ready?'E / G':'E / 网络原版';
 tag.title=ready?'整曲成品 · 同混音对比模型 · 同人声对比压缩':'E 咬字与共鸣 · TogetsuDo 经典';
 all('.duel .album').forEach((a,i)=>{
   const [name,artist,cover]=albums[i];
   a.href=root+'?song='+i+'&track=mix';
   a.setAttribute('aria-label','盲听'+name);
   a.querySelector('strong').textContent=name;
   a.querySelector('small').textContent=artist;
   a.querySelector('img').src='/'+cover+'.svg';
 });
 if(ready && !listen11){
   const a=make('a','oldLink','E / 网络原版'),arrow=make('span');
   a.id='classicListen';a.href='/listen/';icon(arrow,'arrow');a.append(arrow);
   document.querySelector('.archiveLinks').prepend(a)
 }else if(!ready) $('classicListen')?.remove();
 listen11=ready;
 listen11extra=extra;
}
$('help').onclick=()=>dialog('使用说明',[
 '点击曲名切换歌曲，或把本机音频拖到播放区。已生成的版本可按当前时间切换，点「套用参数」恢复设置。',
 '默认用七模型提取人声，再分主唱、去混响。选「Ugamii 七模型」可分别开关后两步。成品混响单独调节，设为 0 可关闭。',
 '优先使用 X 版，其次为 W、E 版，默认搭配「J 分声部升调」和「K 整曲融合」。要复听上一版混音，请保留音色与伴奏设置，选择「H 人声融合」。实际使用的插件会列在翻唱作品中。',
 '点击「模型归档」可临时使用 W 版、网络原版或其他历史音色。回到默认音色时保留当前设置，点「重置」同时恢复翻唱设置。历史作品仍可套用原参数。',
 '新翻唱默认升 5 个半音。「试听 20 秒」从当前播放位置生成新版本。'+(listen11?
 '模型盲听提供《搁浅》《普通朋友》'+(listen11extra?'《浪漫血液》《黑色幽默》':'')+'升 7 半音等响对照。可比较整曲成品，固定 K 混音对比 E 与 G，或固定 G 人声单独对比双级压缩。按 X 原位切换。历史整曲对照在音频归档。':
 '模型盲听对比 E 和最初的网络版 TogetsuDo 经典。人声与 J 伴奏均升 7 半音，干声与 K 混音分别等响。按 X 原位切换。E / F 整曲对照已移入音频归档。'),
 '音频归档可搜索旧实验、作品与分轨。需要沿用参数时，请到「翻唱作品」选「历史版本」。',
 '素材库可导入、试听和筛选歌声。模型训练支持自动重复多轮、保存每次权重并对照《茜》。',
 '歌曲在本机处理。成品和分轨位于项目的「输出」目录。关闭标签不会停止训练，右上角电源键可关闭本地服务。'
].join('\n\n'));
$('quit').onclick=()=>dialog('关闭本地工作室','浏览器标签页关闭后，服务仍可在后台运行。要立即停止服务吗？',async()=>{await api('quit',{});stopped=true;audio.pause();$('materialAudio').pause();$('device').textContent='已关闭';dialog('服务已关闭','重新双击「tomorin_sing.bat」即可启动。')},'关闭服务');
setPitch(defaultPitch);listenHome();loadLibrary().then(poll);
