"use strict";
// The archive is a read-only snapshot. A single player survives search and paging.
const archiveView={items:null,rows:[],current:null,loading:false,page:0};
const archiveSize=18, archivePlayer=$('archiveAudio');

// Adapt the labels in an existing archive without changing source paths, IDs or old search terms.
const archiveLabels=new Map([
 ['D版毛刺对照','平滑高音 · 毛刺对照'],['D＋3 基准','平滑高音＋谐波间降噪'],
 ['A D＋3 基准','平滑高音＋谐波间降噪'],['A D 原版','平滑高音'],['A 原自然版','自然'],
 ['D 五项联合','平滑高音'],['E 阶段版','咬字与共鸣'],['C 基准混音','基础插件混音'],
 ['H 保留鼓点','鼓点保护'],['J 分声部升调','分声部移调'],['K 整曲混音','整曲混音'],
 ['H 融合混音','人声融合'],['H 整曲混音','人声融合'],['H','人声融合'],
 ['C','仅重训'],['D','重训＋字头保护'],['成品_高松灯_E 咬字与共鸣','高松灯 · 咬字与共鸣'],
 ['搁浅三个字头D与E','搁浅 · 三个字头对照'],['阶段版E与D八首速听','咬字与共鸣和字头保护 · 八首速听']
]);
function archiveLabel(text){
 return text.split(' · ').map((part,i)=>archiveLabels.get(part)||
   (i?part.replace(/^[A-D] (?=[\u4e00-\u9fff])/,''):part)).join(' · ')
}
async function loadArchive(){
 const view=archiveView;
 if(view.loading||view.items)return;
 view.loading=true;
 $('archiveMatches').textContent='正在打开本地索引…';
 try{
  const data=await api('archive');
  options('archiveGroup',[['','全部分组'],...data.groups.map(g=>[g.id,archiveLabel(g.title)+' · '+g.tracks.length])]);
  view.items=data.groups.flatMap(g=>g.tracks.map(t=>{
    const title=archiveLabel(t.title),album=archiveLabel(g.title);
    const search=[title,album,t.title,g.title,t.source].join(' ').normalize('NFKC').toLowerCase();
    return {...t,title,album,group:g.id,search}
  }));
  $('archiveCount').textContent=data.total.toLocaleString()+' 条记录';
  $('archiveCount').title=data.unique.toLocaleString()+' 份独立音频，共用存储的记录在各自分组中保留';
  archiveSearch();
  if(!view.items.length)view.items=null;
 }catch(err){
  $('archiveMatches').textContent='索引读取失败，请重新打开归档。';toast(err.message)
 }finally{view.loading=false}
}
function archiveSearch(){
 const view=archiveView, group=val('archiveGroup');
 const terms=val('archiveSearch').trim().normalize('NFKC').toLowerCase().split(/\s+/);
 view.rows=(view.items||[]).filter(x=>(!group||x.group===group)&&terms.every(t=>x.search.includes(t)));
 archivePage(0)
}
function archivePage(number){
 const v=archiveView,pages=Math.max(1,Math.ceil(v.rows.length/archiveSize));
 v.page=Math.max(0,Math.min(pages-1,number));
 const start=v.page*archiveSize;
 const list=$('archiveList');list.replaceChildren();
 $('prevPage').disabled=v.page===0;$('nextPage').disabled=v.page>=pages-1;
 $('archivePage').textContent=(v.page+1)+' / '+pages;
 $('archiveMatches').textContent=v.rows.length.toLocaleString()+' 条匹配';
 if(!v.rows.length)list.append(make('div','empty',v.items?.length?'没有匹配的录音，请尝试其他关键词或分组。':'当前没有历史音频'));
 for(const x of v.rows.slice(start,start+archiveSize)){
   const row=make('button','item archiveItem'),listen=make('span','listen'),label=make('span','itemname');
   row.type='button';row.dataset.id=x.id;row.title=x.title+' · '+x.album;
   label.append(make('b','',x.title),make('small','',x.album));
   row.append(listen,label,make('span','itemtime',fmt(x.seconds)));
   row.onclick=()=>selectArchived(x);list.append(row)
 }
 list.scrollTop=0;
 updateArchive()
}
function archiveChapters(x){
 const host=$('archiveChapters'),name=x.source.split('/').pop();
 host.replaceChildren();
 archivePlayer.ontimeupdate=null;
 const medley=name==='新声联合 五曲试听.wav';
 if(!medley&&!['搁浅 经典与精训对照.wav','安静 经典与精训对照.wav'].includes(name))return;
 const labels=medley?['晴天','江南','遇见','后来','寂寞先生']:['主歌 经典','主歌 精训','副歌 经典','副歌 精训','高音 经典','高音 精训'];
 const step=medley?17:11;
 labels.forEach((label,i)=>{
   const b=make('button','',label);b.title=fmt(i*step)+' 开始';
   b.onclick=()=>{archivePlayer.currentTime=i*step;playArchived()};
   host.append(b)
 });
 archivePlayer.ontimeupdate=()=>Array.from(host.children).forEach((b,i)=>
   b.setAttribute('aria-pressed',i===Math.floor(archivePlayer.currentTime/step)));
 archivePlayer.ontimeupdate()
}
function selectArchived(x){
 if(!x)return;
 if(archiveView.current?.id===x.id){
   if(!archivePlayer.paused){archivePlayer.pause();return}
 }else{
   archiveView.current=x;
   $('archiveName').textContent=x.title;
   $('archiveDetail').textContent=x.album+' · '+fmt(x.seconds)+' · '+(x.bytes/1048576).toFixed(1)+' MB';
   $('archiveOrigin').hidden=false;
   $('archiveOrigin').open=false;
   $('archivePath').textContent=x.source;
   $('archiveArt').src=x.title.includes('浪漫血液')?'/romance.svg':'/nocturne.svg';
   $('archiveDownload').hidden=false;
   $('archiveDownload').href='/archive/download/'+x.id;
   archivePlayer.src='/archive/play/'+x.id;
   archiveChapters(x);
   updateArchive()
 }
 playArchived()
}
function playArchived(){
 archivePlayer.play().catch(err=>{if(err.name!=='AbortError')toast('这份历史音频暂时无法播放')})
}
function updateArchive(){
 const v=archiveView,index=v.current?v.rows.indexOf(v.current):-1;
 $('archivePrev').disabled=index<=0;$('archiveNext').disabled=!v.rows.length||index>=v.rows.length-1;
 for(const button of all('.archiveItem')){
   const active=button.dataset.id===v.current?.id;
   button.classList.toggle('on',active);
   button.setAttribute('aria-pressed',active);
   icon(button.querySelector('.listen'),active&&!archivePlayer.paused?'pause':'play')
 }
}
function stepArchive(by){
 const v=archiveView,i=v.rows.indexOf(v.current)+by;
 if(i<0||i>=v.rows.length)return;
 const next=Math.floor(i/archiveSize);
 if(next!==v.page)archivePage(next);
 selectArchived(v.rows[i]);
 document.querySelector('.archiveItem.on')?.scrollIntoView({block:'nearest'})
}
archivePlayer.onpause=archivePlayer.onplay=updateArchive;
$('archiveSearch').oninput=$('archiveGroup').onchange=archiveSearch;
$('archiveReset').onclick=()=>{$('archiveSearch').value='';$('archiveGroup').value='';archiveSearch()};
$('prevPage').onclick=()=>archivePage(archiveView.page-1);
$('nextPage').onclick=()=>archivePage(archiveView.page+1);
$('archivePrev').onclick=()=>stepArchive(-1);
$('archiveNext').onclick=()=>stepArchive(1);
$('archivePrev').disabled=$('archiveNext').disabled=true;
if(location.hash)page(location.hash.slice(1),true);
