"""tomorin_sing – loopback-only browser workspace, no remote dependencies."""
from __future__ import annotations

import argparse
import functools
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, unquote, quote
import webbrowser
from datetime import datetime

from assets import ROOT, local_voice, digest
from cover import pitch_choices
from sing import CURRENT_VOICES, STUDIO_VOICES, STUDIO_VERSION, V1_LABELS, VOICE_LABELS, body_profile_available
from gui import (command, separation_issue, experiment_available, classic_pair, CLASSIC_LABEL, HISTORY_LABELS, saved_preset, FORMATS, PROGRESS,
                 PYTHON)
from training.bilibili import parse_video, ImportFailure
from training.rounds import parent_path
from training.seven_listen import PAGES as LISTEN_PAGES, StudioPairs
from training.listen11 import StudioDuels, FAILURES as LISTEN_ERRORS

WEB = ROOT/'studio'
INPUT = ROOT/'输入'
OUTPUT = ROOT/'输出'
TRAIN = ROOT/'训练记录'
CAND = ROOT/'训练素材'/'候选'
HOST = '127.0.0.1'
PORT = 17862
HIDE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
MEDIA_LIMIT = 600 * 1024**2
STATIC = {'/':'index.html','/app.js':'app.js','/studio.css':'studio.css','/cover.svg':'cover.svg'}
STATIC.update({'/compare':'compare.html','/compare.js':'compare.js','/compare.css':'compare.css'})
STATIC.update({"/"+name:name for name in ("sunset.svg","romance.svg","nocturne.svg","archive.js","lamp.svg")})
STATIC.update({prefix+route:name for prefix in ('/listen', '/listen07', '/listen11') for route,name in LISTEN_PAGES.items()})
STATIC.update({"/"+name:name for name in ("shore.svg","friends.svg")})
PARENTS = ('精训20',)
# Keep historical training folders intact. Future custom runs remain selectable.
ARCHIVED_RUNS = frozenset()
PREVIEWS = {"高音真人/精选","高音AI/入选","新声真人/精选","新声AI/入选","真人新候选/入选"}
PREVIEW_DATASETS = {"高音增补","新声联合","纯净微调","独唱增补"}


def check(test, message="无效的请求"):
    if not test:
        raise ValueError(message)


def read(path, default=None):
    try:
        return json.loads(path.read_text('utf8'))
    except (ValueError, OSError):
        return default


def plain(path: Path, root: Path=ROOT):
    return path.resolve().is_relative_to(root.resolve()) and not path.is_symlink() and not path.is_junction()


def unique_name(name):
    check(isinstance(name,str) and 1 <= len(name) <= 128 and
          not re.search(r'[\x00-\x1f<>:"/\\|?*]', name) and not name.startswith('.') and
          name == name.strip(' .') and not Path(name).is_reserved(), '请使用普通文件名')
    check(Path(name).suffix.lower() in FORMATS, '请选择 WAV、FLAC、MP3、M4A 等音频文件')
    return name


def audio_files(folder):
    if not folder.is_dir() or not plain(folder):
        return []
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in FORMATS and
                   p.is_file() and plain(p, folder)],key=lambda p:p.stat().st_mtime_ns,reverse=True)


def probe(path):
    proc = subprocess.run(['ffprobe','-v','error','-protocol_whitelist','file',
                           '-format_whitelist','wav,flac,mp3,mov,mp4,m4a,3gp,3g2,mj2,ogg,aiff,asf,aac',
                           '-select_streams','a:0','-show_entries','stream=sample_rate:format=duration',
                           '-of','json',str(path)], capture_output=True, timeout=20,creationflags=HIDE)
    data = json.loads(proc.stdout or b'{}')
    length = float(data.get('format',{}).get('duration',0))
    check(proc.returncode == 0 and data.get('streams') and 1 <= length <= 14400, '音频无效或时长超出 1 秒至 4 小时')
    return length


def upload(stream, length, name, folder):
    unique_name(name)
    check(0 < length <= MEDIA_LIMIT, '文件大小须在 600 MiB 以内')
    check(plain(folder), '无效的输入目录')
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/name
    check(not dest.exists(),'同名文件已存在，请从列表选择或更名导入')
    import tempfile
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp)/name
        with p.open('xb') as f:
            while length:
                b = stream.read(min(length,1024**2))
                check(b,'文件未传完')
                f.write(b)
                length -= len(b)
        probe(p)
        with dest.open('xb') as out, p.open('rb') as src:
            try:
                shutil.copyfileobj(src,out)
            except OSError:
                out.close()
                dest.unlink(missing_ok=True)
                raise
    return name


def mkid(p):
    return hashlib.sha256(str(p.relative_to(ROOT)).encode()).hexdigest()[:24]


def variants():
    result = {}
    for key in ("harmonic", "silk"):
        if experiment_available(key):
            result[key] = dict(label=VOICE_LABELS[key], fixed_rate=True)
    from assets import architecture_preset
    def checksum(p):
        s=p.stat()
        return audio_hash(p,s.st_size,s.st_mtime_ns)
    import ddsp_pack
    try:
        ddsp_paths = ddsp_pack.resolve(checksum=False)
        if all(checksum(path) == ddsp_pack.FILES[name][3] for name, path in ddsp_paths.items()):
            result["ddsp"] = dict(label=VOICE_LABELS["ddsp"], retrieval=False, step=22000)
    except (ValueError, OSError):
        pass
    for key, label in V1_LABELS.items():
        try:
            from cover import v1_infer
            v1_infer.resolve(key, checksum=checksum)
        except (ImportError, ValueError, OSError):
            continue
        result[key] = dict(label=label, fixed_rate=True)
    try:
        architecture_preset("archPitch", checksum)
    except (ValueError, OSError):
        pass
    else:
        result["archPitch"] = dict(label="连续音高与清浊", fixed_rate=True)
    try:
        weights, _ = local_voice("selected")
        status = read(TRAIN/"精训"/"状态.json", {})
        if status.get("best") == 20 and checksum(weights) == status.get("best_sha"):
            result["selected"] = dict(label="联合精训 · 20 轮")
    except (ValueError, OSError):
        pass
    try:
        from assets import stage06_preset
        stage06_preset(checksum=checksum)
    except (ImportError, ValueError, OSError):
        pass
    else:
        result["stage06"] = dict(label=VOICE_LABELS["stage06"], fixed_rate=True)
    try:
        classic_pair(checksum)
    except (ValueError, OSError):
        pass
    else:
        result["classic"] = dict(label=CLASSIC_LABEL)
    for folder in sorted(TRAIN.glob('浏览器-*'),reverse=True):
        if folder.name in ARCHIVED_RUNS or not plain(folder) or not folder.is_dir():
            continue
        cfg=read(folder/'配置.json',{})
        idx=folder/'模型'/'voice.index'
        for report in sorted(folder.glob('评估-*.json'),reverse=True):
            report_data = read(report,{})
            weights = folder/'模型'/(report.stem.replace('评估-','voice-')+'.pth')
            if not all(p.is_file() and plain(p,folder) for p in (idx,weights)):
                continue
            label=cfg.get('title',folder.name)+' · '+report.stem.split('-')[-1]+'轮'
            if cfg.get("dataset")=="新声联合" and cfg.get("parent")=="精训":
                label="新声联合 · 60+"+report.stem.split("-")[-1]+"轮 · "+folder.name.split("-")[-2][:4]
            result['run'+mkid(weights)]=dict(label=label,
                                            paths=(weights,idx),summary=report_data.get('high_notes'))
    return result


def training_status(group="精训"):
    s=read(TRAIN/group/"状态.json",{})
    if s.get("status")=="busy" and time.time()-s.get("updated",0)>300:
        s.update(status="stale",message="已超过 5 分钟未更新，请核对精训日志")
    return {k:s[k] for k in ("status","message","pct","clips","real","ai","total","epoch","best","best_high","completed") if k in s}


def transfer(d):
    """Only export a known take. Never launch a path supplied by the browser."""
    key=d.get("take")
    folder=next((p for p in OUTPUT.iterdir() if p.name==key and p.is_dir() and plain(p,OUTPUT)),None)
    check(folder and (folder/"处理记录.json").is_file() and plain(folder/"处理记录.json",folder),"请先选择一个已有版本")
    if d.get("app")=="fl":
        from cover.fl_stems import export_mix
        dest = export_mix(folder)
        return dict(folder=str(dest), tracks=len(read(dest / "分轨.json", {}).get("tracks", {})))
    check(d.get("app")=="melodyne" and isinstance(d.get("launch",False),bool))
    from cover.melodyne import melodyne_exe,export_pair
    guide,back=export_pair(folder,INPUT)
    exe=melodyne_exe()
    if d.get("launch"):
        check(exe,"没有找到 Melodyne 5 独立程序")
        subprocess.Popen([str(exe),str(guide)],cwd=exe.parent,stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return dict(guide=guide.name,backing=back.name,folder=str(guide.parent),available=bool(exe))


def dataset_list(media=None):
    datasets=[]
    for folder in sorted(TRAIN.glob('*'),key=lambda p:p.stat().st_mtime, reverse=True):
        if not folder.is_dir() or not plain(folder):
            continue
        data = folder/'特征'
        if folder.name in ('首轮','联合','扩充','进阶','净选') and (TRAIN/'精训/特征/READY').exists():
            continue
        if not (data/'READY').is_file():
            continue
        audit=read(data/'audit.json',[])
        plan=read(data/'plan.json',[])
        rows=[]
        for n,a in enumerate(audit):
            if a.get('split')!='train' or not a.get('clips'):
                continue
            src=plan[n] if n<len(plan) else {}
            origin=src.get('origin') or ('AI 翻唱' if folder.name=='扩充' else '真人分轨')
            row=dict(name=src.get('title',a['name']),origin=origin,
                     **{k:a.get(k,0) for k in ('seconds','clips','g4_s','c5_s')})
            if media and folder.name in PREVIEW_DATASETS:
                part=Path(src.get("file",""))
                if (part.parent.as_posix() in PREVIEWS
                        and part.suffix==".wav" and not part.is_absolute()):
                    path=ROOT/"训练素材"/part
                    if path.resolve()==path and path.is_file() and path.name==a["name"]:
                        row.update(preview=media(path)["id"],offset=src.get("offset_s",0))
                        if part.parent.as_posix()=="真人新候选/入选":
                            row["solo"]=True
                            row["e5_s"]=src.get("metadata",{}).get("double_e5_s",0)
            rows.append(row)
        if folder.name in PREVIEW_DATASETS:
            rows.sort(key=lambda r:(not r.get("solo"),"preview" not in r,-r.get("e5_s",0),-r["c5_s"]))
        if rows:
            reserved=[]
            if folder.name in ("高音增补","新声联合") and media:
                for r in read(folder/"备用.json",[]):
                    part=Path(r.get("file",""))
                    path=ROOT/"训练素材"/part
                    if (part.parent.as_posix() in PREVIEWS
                            and part.suffix==".wav" and not part.is_absolute()
                            and path.resolve()==path and path.is_file()):
                        reserved.append(dict(name=r["title"],offset=r["offset_s"],
                            reason="、".join(r["reason"]),preview=media(path)["id"]))
            datasets.append(dict(name=folder.name,rows=rows,reserved=reserved,**{k:round(sum(row[k] for row in rows),2)
                for k in ('seconds','clips','g4_s','c5_s')}))
    return datasets


def song_files():
    return (audio_files(INPUT) + sorted(audio_files(INPUT/"整曲对照"))
            + sorted(audio_files(INPUT/"慢情歌对照")) + sorted(audio_files(INPUT/"华语对照")))


# Four 43-song quartets plus the main library must fit across playlist polls.
@functools.lru_cache(maxsize=1536)
def audio_hash(path, size, stamp):
    return digest(path)


ARCH_GROUPS = {"arch1": "架构01-音高与能量", "arch2": "架构02-分层检索与声源"}
SHA256 = re.compile(r"[a-f0-9]{64}")


def _arch_receipt(info, folder, keys):
    """Only admit a published source directory, never the renderer's staging area."""
    if not (SHA256.fullmatch(info["source"]) and info["source"][:16] == folder.name
            and info["duration"] == 16 and math.isfinite(info["start"]) and info["start"] >= 0
            and all(isinstance(info[k], str) and info[k] for k in ("title", "artist", "focus"))
            and math.isfinite(info["checks"]["peak_dbtp"]) and math.isfinite(info["checks"]["spread_lu"])):
        return False
    for key in keys:
        meta = info["models"][key]
        if not (isinstance(meta["label"], str) and meta["label"].strip()
                and all(SHA256.fullmatch(v) for v in (info["hashes"][key], meta["model"], meta["index"]))):
            return False
    return len({info["hashes"][key][:16] for key in keys}) == 4


def _playlist(folder, keys, files, *, versioned=False, direct_five=False, hashed_names=False):
    rows=[]
    for path in sorted(folder.glob("*/对照.json")):
        try:
            if hashed_names and not re.fullmatch(r"[0-9a-f]{16}", path.parent.name):
                continue
            root = folder if hashed_names else OUTPUT
            if not plain(path.parent,root) or not plain(path,path.parent):
                continue
            info=read(path)
            if hashed_names and not _arch_receipt(info, path.parent, keys):
                continue
            if direct_five and (info["pitch"] != 5 or info["guide"]["pitch_plan"] != dict(
                    voice_semitones=5, rvc_semitones=5, backing_semitones=5, vocal_post_semitones=0)):
                continue
            tracks=[]
            batch={}
            for key in keys:
                stem=info["hashes"][key][:16] if hashed_names else key
                wav=path.with_name(stem+".wav")
                if not plain(wav,path.parent) or not wav.is_file():
                    break
                token=mkid(wav)
                if versioned:
                    stat=wav.stat()
                    checksum=audio_hash(wav,stat.st_size,stat.st_mtime_ns)
                    if checksum!=info["hashes"][key]:
                        break
                    meta=info["models"][key]
                    token=hashlib.sha256((token+checksum+meta["model"]+meta["index"]).encode()).hexdigest()[:24]
                track=dict(id=token,label=info["models"][key]["label"])
                if key in info.get("plans",{}):
                    plan=info["plans"][key]
                    track["detail"]=f"模型 +{plan['rvc_semitones']}，后处理 +{plan['vocal_post_semitones']} 半音"
                tracks.append(track)
                batch[token]=wav
            if len(tracks)==4:
                rows.append(dict(tracks=tracks,**{k:info[k] for k in ("artist","title","focus","start","pitch")}))
                files.update(batch)
        except (TypeError,KeyError,OSError,ValueError,OverflowError,RuntimeError,AttributeError):
            continue
    return rows


def retrieval_rows(files):
    return _playlist(OUTPUT/"检索优化对照", ("base","pitch","adaptive","smooth"), files, versioned=True)


def models5_rows(files):
    return _playlist(OUTPUT/"模型对照升5", ("classic","selected","pure20","solo"), files,
                     versioned=True, direct_five=True)


def retrain5_rows(files):
    return _playlist(OUTPUT/"重训对照升5", ("solo","tune","fresh","full"), files,
                     versioned=True,direct_five=True)


def arch_rows(group, files):
    root = TRAIN / ARCH_GROUPS[group]
    folder = root / "audio"
    if not (plain(TRAIN, ROOT) and plain(root, TRAIN) and plain(folder, root)):
        return []
    rows = _playlist(folder, "ABCD", files, versioned=True, direct_five=True, hashed_names=True)
    first = {"安静": 0, "搁浅": 1, "可惜没如果": 2, "茜": 3}
    return sorted(rows, key=lambda r: (first.get(r["title"], 4), r["artist"], r["title"]))


def reveal_quartets(ids, playlist):
    """Return labels only for the complete quartets the listener chose to reveal."""
    check(isinstance(ids,list) and 0 < len(ids) <= 512 and len(ids)%4 == 0)
    check(all(isinstance(i,str) for i in ids) and len(set(ids)) == len(ids))
    wanted = set(ids)
    labels = {}
    for row in playlist({}):
        tracks = row["tracks"]
        if all(t["id"] in wanted for t in tracks):
            labels.update({t["id"]:t["label"] for t in tracks})
    check(labels.keys() == wanted, "试听版本有变化，请刷新曲目后重试")
    return labels


def blinded(rows):
    for row in rows:
        # Hide both the on-disk order and version names.
        row["tracks"] = [{"id":i} for i in sorted(t["id"] for t in row["tracks"])]
    return rows


def duels():
    files={}
    extra = {name: blinded(arch_rows(name, files)) for name, directory in ARCH_GROUPS.items()
             if (TRAIN / directory).is_dir()}
    if (OUTPUT/"重训对照升5").is_dir():
        return dict(retrain5=blinded(retrain5_rows(files)),models5=blinded(models5_rows(files)),**extra),files
    if (OUTPUT/"模型对照升5").is_dir():
        return dict(models5=blinded(models5_rows(files)),**extra),files
    result=dict(duels=_playlist(OUTPUT/"华语对照",("classic","selected","epoch60","high"),files),**extra)
    if (INPUT/"慢情歌对照").is_dir() or (OUTPUT/"慢情歌对照").is_dir():
        result["ballads"]=_playlist(OUTPUT/"慢情歌对照",("selected","control","tuned","pure20"),files,versioned=True)
        result["octaves"]=_playlist(OUTPUT/"升八度对照",("direct20","directNew","split20","splitNew"),files,versioned=True)
    if (OUTPUT/"后移调对照").is_dir():
        result["post"]=_playlist(OUTPUT/"后移调对照",("direct","split","fixed","post"),files,versioned=True)
    if (OUTPUT/"检索优化对照").is_dir():
        result["retrieval"] = blinded(retrieval_rows(files))
    return result,files


def catalog():
    tracks={}
    archived=set()
    if (ROOT/"音频归档"/"索引.json").is_file():
        from training.archive08 import read_index
        try:
            archived={entry["source"] for group in read_index()["groups"] for entry in group["tracks"]}
        except (ValueError,KeyError,OSError):
            pass  # A damaged archive must not make current renders inaccessible.
    def media(p):
        key=mkid(p)
        tracks[key]=p
        return dict(id=key,name=p.name,bytes=p.stat().st_size)
    songs=[media(p) for p in song_files()]
    songs.sort(key=lambda x:"_Melodyne_" in x["name"])
    clips=[media(p) for p in audio_files(OUTPUT)]
    candidates=[]
    for p in audio_files(CAND):
        meta=read(p.with_suffix('.json'),{})
        candidates.append(dict(**media(p),title=meta.get('title',p.name),part=meta.get('part',''),
                               duration=meta.get('stream',{}).get('duration')))
    history=[]
    for p in sorted(OUTPUT.glob('*/处理记录.json'),key=lambda a:a.stat().st_mtime,reverse=True):
        if not plain(p,OUTPUT) or not plain(p.parent,OUTPUT):
            continue
        info=read(p)
        if not isinstance(info,dict) or not info.get('input'):
            continue
        files={}
        for f in audio_files(p.parent):
            tag=f.name[:2]
            if tag in ('01','02','03','04','05','06','07','08','成品') or f.name in ('09_AI和声.wav', '10_纯乐器.wav'):
                files[tag]=media(f)
        if '成品' in files:
            if saved_preset(info) == "classic":
                info["voice_preset"] = "classic"
            # Present historical takes using today's labels, even when the voice is no longer installed.
            preset = info.get("voice_preset")
            label = HISTORY_LABELS.get(preset) if isinstance(preset, str) else None
            relative=(p.parent / files['成品']['name']).relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else None
            history.append(dict(name=p.parent.name,files=files,info=info,voice_label=label,
                                archived=relative in archived,
                                date=datetime.fromtimestamp(p.stat().st_mtime).strftime('%m/%d %H:%M')))
    models={k:{f:r for f,r in v.items() if f!='paths'} for k,v in variants().items()}
    if any(k in models for k in CURRENT_VOICES):
        models={k:models[k] for k in CURRENT_VOICES if k in models}
    separation = dict(seven=separation_issue("seven"), full=separation_issue("full"),
                      lead=separation_issue("seven", lead=True),
                      dereverb=separation_issue("seven", dereverb=True))
    return dict(songs=songs,clips=clips,candidates=candidates,history=history,
                voices=models,separation=separation,datasets=dataset_list(media)),tracks


@functools.lru_cache(maxsize=100)
def waveform(path,stamp):
    import numpy as np
    dur=probe(path)
    data=subprocess.run(['ffmpeg','-v','error','-nostdin','-protocol_whitelist','file','-i',str(path),
                         '-map','0:a:0','-ac','1','-ar','4000','-f','s16le','-'],
                         capture_output=True,timeout=50,creationflags=HIDE)
    check(data.returncode==0 and data.stdout,'无法读取波形')
    x=np.abs(np.frombuffer(data.stdout,'<i2').astype('f'))
    idx=np.linspace(0,len(x),1401,dtype=int)
    env=np.maximum.reduceat(x,idx[:-1])
    return dict(duration=dur,peaks=np.clip((env/max(1,np.percentile(env,99.7)))**.72*100,0,100).astype(int).tolist())


def bounds(header,size):
    if header is None:
        return 0,size-1
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
    check(match and any(match.groups()))
    a,b=match.groups()
    lo=int(a) if a else max(0,size-int(b))
    hi=min(int(b),size-1) if a and b else size-1
    check(0<=lo<=hi<size)
    return lo,hi


def number(d,key,low,high,integer=False):
    check(not isinstance(d[key],bool),'请填写数字')
    value=float(d[key])
    check(math.isfinite(value) and low<=value<=high and (not integer or value.is_integer()),'参数超出范围 '+key)
    return int(value) if integer else value


def pitch_engines():
    return [dict(key=key, letter=pitch_choices.LETTERS[key], label=pitch_choices.LABELS[key],
                 note=pitch_choices.NOTES[key]) for key in pitch_choices.CHOICES]


def build_job(d):
    action=d.get('action')
    base=[str(PYTHON),'-B','-u']
    if action=='import':
        ids=d['videos'].split()
        check(0<len(ids)<=30,'一次导入 1 到 30 条链接')
        for video in ids:
            parse_video(video)
        return '导入公开音轨',base+['-m','training.bilibili',*ids]
    if action=='train':
        check(all(training_status(k).get("status")!="busy" for k in ("精训","高音增补","纯净微调","纯净微调/高音取段")),
              '后台正在使用显卡，请待训练结束再启动新训练')
        group=d['dataset']
        check(group in {g['name'] for g in dataset_list()},'请选择训练集')
        epochs=number(d,'epochs',1,20,True)
        rounds=number(d,'rounds',1,10,True)
        check(epochs*rounds<=60,'一次实验最多安排 60 轮')
        parent=d['parent']
        check(parent in (*PARENTS,'预训练'),'未找到初始断点')
        if parent!='预训练':
            cp=parent_path(TRAIN,parent)
            check(cp.is_file() and plain(cp,TRAIN),'选定模型未保存完整断点')
        rate=['--learning-rate',str(number(d,"learning_rate",1e-6,.001))] if "learning_rate" in d else []
        policy=d.get("segment_policy","uniform")
        check(policy in ("uniform","high"),"不支持的训练取段策略")
        if policy=="high":
            rate.extend(["--segment-policy",policy])
        return '循环训练 · '+group,base+['-m','training.rounds','--dataset',group,
            '--epochs',str(epochs),'--rounds',str(rounds),'--parent',parent]+rate
    if action=='prepare':
        ids=d['ids']
        check(isinstance(ids,list) and 1<=len(ids)<=50,'请选择 1 到 50 条素材')
        allowed={mkid(p) for p in audio_files(CAND)}
        check(all(v in allowed for v in ids) and len(set(ids))==len(ids),'素材不存在或重复')
        kind=d['kind']
        check(kind in ['真人','AI'],'请选择素材类型')
        check(isinstance(d.get('separate'),bool))
        return '筛选人声素材',base+['-m','training.rounds','--kind',kind,
            *(['--separate'] if d['separate'] else []),'--ids',*ids]
    check(action=='sing','未知任务')
    check(all(isinstance(d.get(k,False),bool) for k in ('lead','dereverb','clip','lift','compress','auto_guide','ai_harmony','body_dynamics','ddsp_protect','ddsp_support')))
    ai_harmony = d.get('ai_harmony', False)
    check(ai_harmony or 'harmony_gain_db' not in d, "开启 AI 和声后才能设置和声音量")
    harmony_gain = number(d,'harmony_gain_db',-12,6) if 'harmony_gain_db' in d else 0.
    sources={mkid(p):p for p in song_files()}
    song=sources[d['song']]
    backing=sources[d['backing']] if d.get('backing') else None
    quality = d.get('quality', 'full')
    check(quality in ('full','seven') or (quality == 'guide' and backing),
          "请选择完整流程、七模型或配套伴奏")
    if backing:
        quality = 'guide'
    choice=variants()
    preset=d.get('voice',next((key for key in STUDIO_VOICES if key in choice), 'harmonic'))
    check(isinstance(preset,str) and preset in choice,"音色已更新，请刷新并重新选择")
    check(preset not in STUDIO_VOICES or d.get("phrasing", False) is False, "该音色已内置乐句规划")
    option=choice[preset]
    if preset == "ddsp":
        check(not ai_harmony or "stage21" in choice, "AI 和声需要安装全音域增强版，可先关闭和声")
    else:
        check("ddsp_protect" not in d and "ddsp_support" not in d, "高音保护选项仅适用于 DDSP")
    clip=(number(d,'start',0,14400),number(d,'duration',1,14400)) if d.get('clip') else None
    check(isinstance(d.get('sections',''),str) and len(d.get('sections',''))<=600)
    rate=number(d,'rate',0,1)
    if preset=="ddsp":
        check(rate==0, "DDSP 不使用检索索引")
    check(not option.get("fixed_rate") or rate==.52, "该音色的检索率固定为 52%")
    check(d.get("retrieval","base") == "base", "请使用当前音色的默认检索")
    check(isinstance(d.get("fullness",""),str), "请选择有效的声音方案")
    check('pitch_engine' not in d or isinstance(d['pitch_engine'], str), "请选择有效的伴奏移调算法")
    args=command(str(song),quality,str(d['pitch']),number(d,'gain',-12,12),rate,
                 d.get('lead') is True and not backing,clip,backing=str(backing) if backing else None,
                 room=number(d,'room',0,.3),sections=d.get('sections',''),voice=preset,
                 formant=number(d,'formant',-3,3),dereverb=d.get('dereverb',False),
                 fullness=d.get('fullness'), backing_mode=d.get('backing_mode', 'parts'),
                 pitch_engine=d.get('pitch_engine'),
                 mix_mode=d.get('mix_mode', 'ensemble'), compress=d.get('compress', False),
                 ai_harmony=ai_harmony, harmony_gain_db=harmony_gain,
                 lift=d.get('lift',False), auto_guide=d.get('auto_guide',False),
                 body_dynamics=d.get('body_dynamics',False),
                 ddsp_protect=d.get('ddsp_protect'), ddsp_support=d.get('ddsp_support'))
    problem = separation_issue(quality, d.get('lead',False), d.get('dereverb',False))
    check(not problem, problem)
    if 'paths' in option:
        model,index=option['paths']
        n=args.index('--voice')
        args[n:n+2]=['--model',str(model),'--index',str(index)]
    from sing import args_for
    args_for(args[3:])
    return ('片段试听' if clip else '生成翻唱')+' · '+song.stem,base+args[2:]


class Worker:
    def __init__(self):
        self.lock=threading.Lock()
        self.proc=None
        self.data={'status':'idle'}

    def status(self):
        with self.lock:
            return dict(self.data)

    def submit(self,title,args):
        with self.lock:
            check(self.proc is None,'已有任务运行中，请等待或取消')
            env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
            proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,creationflags=HIDE,text=True,encoding='utf-8',errors='replace')
            self.proc=proc
            self.data=dict(id=time.time_ns()//1000,title=title,status='busy',log=[],progress=0,
                           message='正在启动',started=time.time())
            threading.Thread(target=self._watch,args=(proc,),daemon=True).start()
            return dict(self.data)

    def _watch(self,proc):
        try:
            for s in proc.stdout:
                line=s.strip()
                if not line:continue
                with self.lock:
                    self.data['log']=(self.data['log']+[line])[-100:]
                    match=PROGRESS.match(line)
                    if match:
                        self.data.update(progress=float(match[1]),message=match[2])
                    elif line.startswith('RESULT='):
                        self.data['result']=Path(line[7:]).parent.name
                    elif 'Warning' not in line:
                        self.data['message']=line[:220]
        finally:
            proc.stdout.close()
            code=proc.wait()
            with self.lock:
                self.proc=None
                if self.data['status']=='stopping':
                    self.data.update(status='cancelled',message='任务已停止')
                elif code==0:
                    self.data.update(status='done',progress=100,message='任务完成')
                else:
                    self.data.update(status='error')

    def cancel(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.data['status']='stopping'
                self.proc.terminate()
        return self.status()


class Studio(ThreadingHTTPServer):
    daemon_threads=True
    # Windows otherwise allows a legacy listener and the new process to
    # report success on the same address and route requests unpredictably.
    allow_reuse_address=os.name!="nt"

    def server_bind(self):
        if os.name=="nt":
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()

    def __init__(self,port=PORT):
        super().__init__((HOST,port),Handler)
        self.authority=f'{HOST}:{self.server_port}'
        self.url='http://'+self.authority
        self.worker=Worker()
        self.players={'/listen':StudioPairs(TRAIN/"经典对照09","EC"), '/listen07':StudioPairs(TRAIN/"架构07")}
        self.players['/listen11']=StudioDuels(TRAIN/"架构11")
        self.files={}
        self.gpu='本机音频引擎'
        self.initial=''
        threading.Thread(target=self.device,daemon=True).start()

    def device(self):
        try:
            name=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                encoding='utf8',timeout=6,creationflags=HIDE).strip().splitlines()[0]
            self.gpu=name.replace('NVIDIA GeForce ','').replace(' Laptop GPU','')
        except (OSError,IndexError,subprocess.SubprocessError):
            pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def begin(self,status,ctype,size,headers=None,*,policy=None):
        self.send_response(status)
        self.send_header('Content-Type',ctype)
        self.send_header('Content-Length',str(size))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',policy or "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        for k,v in (headers or {}).items():
            self.send_header(k,v)
        self.end_headers()

    def send(self,payload,status=200):
        body=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        self.begin(status,'application/json; charset=utf-8',len(body))
        if self.command!='HEAD':
            self.wfile.write(body)

    def stream(self,p,download,*,revision=None):
        size=p.stat().st_size
        r=self.headers.get('Range')
        try:
            a,b=bounds(r,size)
        except ValueError:
            self.begin(416,'text/plain',0,{'Content-Range':f'bytes */{size}'})
            return
        headers={'Accept-Ranges':'bytes'}
        if revision is not None:
            headers['X-Audio-Revision']=revision
        if r:
            headers['Content-Range']=f'bytes {a}-{b}/{size}'
        if download:
            blind = any(p.is_relative_to(OUTPUT/d) for d in ("检索优化对照","模型对照升5","重训对照升5"))
            blind = blind or any(p.is_relative_to(TRAIN / d / "audio") for d in ARCH_GROUPS.values())
            name = "试听.wav" if blind else p.name
            headers['Content-Disposition']="attachment; filename*=UTF-8''"+quote(name)
        ctype={'.m4a':'audio/mp4','.wav':'audio/wav','.mp3':'audio/mpeg'}.get(p.suffix.lower())
        count=b-a+1
        with p.open('rb') as f:
            f.seek(a)
            self.begin(206 if r else 200,ctype or mimetypes.guess_type(p.name)[0] or 'application/octet-stream',count,headers)
            if self.command=='HEAD':return
            while count:
                chunk=f.read(min(128*1024,count))
                if not chunk:return
                self.wfile.write(chunk)
                count-=len(chunk)

    def handle_req(self):
        s=self.server
        if self.headers.get('Host')!=s.authority or self.headers.get('Sec-Fetch-Site')=='cross-site':
            return self.send({'error':'仅允许本机工作室'},403)
        path=urlsplit(self.path).path
        if self.command=='POST':
            if (self.headers.get('Origin')!=s.url or self.headers.get('X-Studio')!='1'):
                return self.send({'error':'请从工作室页面发起操作'},403)
            size=int(self.headers.get('Content-Length','0'))
            if path in ('/api/song','/api/candidate'):
                name=unquote(self.headers.get('X-Filename',''))
                return self.send(dict(name=upload(self.rfile,size,name,INPUT if path.endswith('song') else CAND)))
            check(0<size<=65536)
            data=json.loads(self.rfile.read(size))
            check(isinstance(data,dict))
            trial=re.fullmatch(r'/api(/listen(?:07|11)?)/(start|reveal)',path)
            if trial:
                player=s.players[trial[1]]
                try:
                    if trial[2]=='reveal':
                        result=player.reveal(data.get("token"))
                    elif trial[1]=='/listen11':
                        result=player.start(data.get("song"),data.get("mode","final"))
                    else:
                        result=player.start(data.get("song"))
                except LISTEN_ERRORS:
                    if trial[2]=='reveal':
                        return self.send({'error':'本轮盲听已过期，请刷新页面'},400)
                    return self.send({'error':'无法核对整曲音轨和验收记录'},409)
                return self.send(result)
            if path=='/api/run':
                return self.send(s.worker.submit(*build_job(data)))
            if path=='/api/transfer':
                return self.send(transfer(data))
            if path=='/api/reveal-retrieval':
                return self.send(reveal_quartets(data.get("ids"),retrieval_rows))
            if path=='/api/reveal-models5':
                return self.send(reveal_quartets(data.get("ids"),models5_rows))
            if path=='/api/reveal-retrain5':
                return self.send(reveal_quartets(data.get("ids"),retrain5_rows))
            if path.startswith("/api/reveal-") and (group := path.removeprefix("/api/reveal-")) in ARCH_GROUPS:
                return self.send(reveal_quartets(data.get("ids"),functools.partial(arch_rows,group)))
            if path=='/api/cancel':
                return self.send(s.worker.cancel())
            if path=='/api/quit':
                check(s.worker.proc is None,'请先等任务结束')
                self.send({'done':True})
                threading.Thread(target=s.shutdown,daemon=True).start()
                return
            return self.send({'error':'请求不存在'},404)
        if path=='/api/archive':
            from training.archive08 import read_index
            try:
                archive=read_index()
            except FileNotFoundError:
                return self.send(dict(total=0,unique=0,groups=[]))
            # Share only the presentation fields. Resource URLs use opaque IDs.
            groups=[]
            for group in archive["groups"]:
                tracks=[{k:entry[k] for k in ("id","title","seconds","bytes","source")}
                        for entry in group["tracks"]]
                groups.append(dict(id=group["id"],title=group["title"],tracks=tracks))
            return self.send(dict(total=archive["total"],unique=archive["unique"],groups=groups))
        match=re.fullmatch('/archive/(play|download)/([a-f0-9]{24})',path)
        if match:
            from training.archive08 import resolve_track
            try:
                file=resolve_track(match[2])
            except FileNotFoundError:
                return self.send({'error':'未找到历史音频'},404)
            return self.stream(file, match[1]=='download')
        if path in STATIC:
            return self.stream(WEB/STATIC[path],False)
        if path in s.players:
            query=urlsplit(self.path).query
            location=path+'/'+('?'+query if query else '')
            return self.begin(308,'text/plain',0,{'Location':location})
        if path=='/api/listen11/available':
            return self.send({'ready':s.players['/listen11'].available()})
        if path=='/api/listen11/extra':
            return self.send({'ready':s.players['/listen11'].available(extra=True)})
        listen=re.fullmatch(r'(/listen(?:07|11)?)(/.*)',path)
        if listen:
            try:
                resource=s.players[listen[1]].audio(listen[2])
            except LISTEN_ERRORS:
                return self.send({'error':'整曲音轨已变化，请核对文件并重启工作室'},409)
            if resource is None:
                return self.send({'error':'未找到试听内容'},404)
            return self.stream(resource[0],False,revision=resource[1])
        if path=='/api/about':
            return self.send({'app':'tomori-local-v1','gpu':s.gpu,'retrain5':True,'arch1':True,'arch2':True,
                              'fullSeparation':True,'pitchStudio':True,'harmonicStudio':True,'silkStudio':True,
                              'stage06Studio':True,'partsMode':True,'ensembleOnly':True,'studio08':True,'studio09':True,
                              'studio11':True,'studio11extra':True,'studio15':True,'displayName':'tomorin_sing','namedPresets':True,
                              'ensembleMix':True,'aiHarmony':True,'directPitch':True,
                              'studio21':True,
                              'range21Stable':True,
                              'studio22':True,
                              'version':STUDIO_VERSION, 'bodyDynamics':body_profile_available(ROOT),
                              'highVoice':True,
                              'pitchEngines':pitch_engines(),'pitchDefault':pitch_choices.DEFAULT})
        if path=='/api/duels':
            obj,s.duel_files=duels()
            return self.send(obj)
        if path=='/api/library':
            obj,s.files=catalog()
            return self.send(dict(**obj,device=s.gpu,initial=s.initial,
                parents=[key for key in PARENTS if parent_path(TRAIN,key).is_file()]))
        if path=='/api/job':
            return self.send(dict(**s.worker.status(),background=training_status(),high=training_status("高音增补"),
                                  pure=training_status("纯净微调"),focus=training_status("纯净微调/高音取段")))
        m=re.fullmatch('/(audio|download|wave)/([a-f0-9]{24})',path)
        if m:
            p=s.files.get(m[2]) or getattr(s,"duel_files",{}).get(m[2])
            check(p and plain(p) and p.is_file(),'文件已更改，请刷新列表')
            if m[1]=='wave':
                return self.send(waveform(p,p.stat().st_mtime_ns))
            return self.stream(p,m[1]=='download')
        self.send({'error':'未找到内容'},404)

    def do_GET(self):
        try:
            self.handle_req()
        except (ConnectionError, TimeoutError):
            pass
        except (ValueError,ImportFailure,KeyError,TypeError,SystemExit,AttributeError,OverflowError) as e:
            self.send({'error':str(e) if isinstance(e,(ValueError,ImportFailure)) else '请检查输入、曲目和参数'},400)
        except (OSError,subprocess.SubprocessError) as e:
            self.send({'error':str(e)[:220]},500)
    do_POST=do_HEAD=do_GET


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('song',nargs='?',default='')
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--port',type=int,default=PORT)
    args=parser.parse_args()
    ports=list(range(args.port,min(args.port+8,65536)))
    if args.port==PORT:
        # The intervening addresses host separately opened historical players.
        ports.extend(range(17882,17890))
    for port in ports:
        try:
            server=Studio(port)
            break
        except OSError:
            try:
                con=http.client.HTTPConnection(HOST,port,timeout=1)
                con.request('GET','/api/about')
                info=json.loads(con.getresponse().read(16384))
                known=(info.get('app')=='tomori-local-v1' and info.get("ensembleOnly") is True
                       and info.get("partsMode") is True and info.get("studio09") is True
                       and info.get("studio11") is True and info.get("studio11extra") is True
                       and info.get("studio15") is True and info.get("displayName") == "tomorin_sing"
                       and info.get("namedPresets") is True and info.get("ensembleMix") is True
                       and info.get("aiHarmony") is True
                       and info.get("directPitch") is True
                       and info.get("version")==STUDIO_VERSION and "bodyDynamics" in info
                       and info.get("pitchEngines") == pitch_engines()
                       and info.get("pitchDefault") == pitch_choices.DEFAULT)
                con.close()
                if known:
                    if not args.no_browser:webbrowser.open(f'http://{HOST}:{port}/')
                    return
            except Exception:
                continue
    else:
        raise RuntimeError('工作室端口均被占用')
    if args.song:
        p=Path(args.song)
        if p.is_file() and p.suffix.lower() in FORMATS:
            target=INPUT/p.name
            if not target.exists():
                with p.open('rb') as f:
                    upload(f,p.stat().st_size,p.name,INPUT)
            server.initial=mkid(target)
    if sys.stdout:print(server.url,flush=True)
    if not args.no_browser:webbrowser.open(server.url+'/')
    with server:
        server.serve_forever()


if __name__=='__main__':
    main()
