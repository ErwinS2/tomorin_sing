"""Pick non-overlapping candidate windows in Mandarin recordings without training on them."""
from pathlib import Path
from scipy import signal
import numpy as np
import json
import time
import argparse
from assets import ROOT,digest
from cover import audio
from training.longrun import atomic

MUSIC=ROOT/"输入"/"华语对照"
WORK=ROOT/"训练记录"/"华语对照"
MANIFEST=MUSIC/"曲目.json"
WINDOW=24
LENGTH=16


def read(p):
    return json.loads(p.read_text("utf8"))


def path_for(song, music=MUSIC):
    file=music/song["file"]
    if file.parent!=music or file.resolve()!=file or file.suffix.lower() not in (".m4a",".mp3",".flac",".wav"):
        raise ValueError("不合法的曲目文件名")
    if digest(file)!=song["sha256"]:raise ValueError("原曲校验失败 "+file.name)
    return file


def windows(d, music=MUSIC):
    import parselmouth as pm
    song=audio.decode(path_for(d,music),0,None)
    y=audio.resample(song.mean(axis=1),audio.SR,12000)
    # Attenuate low bass and drums for the mix-only preliminary search.
    f=signal.butter(4,(145,3500),fs=12000,btype="bandpass",output="sos")
    y=signal.sosfiltfilt(f,y).astype('f')
    pitch=pm.Sound(y,sampling_frequency=12000).to_pitch_ac(time_step=.02,
                     pitch_floor=105.,pitch_ceiling=780.,silence_threshold=.04)
    hz=pitch.selected_array['frequency']
    strength=pitch.selected_array['strength']
    ix=np.clip(np.rint(pitch.xs()*100).astype(int),0,len(y)//120-1)
    mid=audio.rms10(y,12000)[ix]
    side=audio.resample(song[:,0]*.5-song[:,1]*.5,44100,12000)
    side=audio.rms10(signal.sosfiltfilt(f,side).astype("f"),12000)[ix]
    amplitude=np.clip(mid/np.percentile(mid,90),0,1)
    centered=np.clip((mid-1.2*side)/np.maximum(mid,1e-7),0,1)
    voiced=(hz>=150)&(hz<=680)&(strength>.4)&(amplitude>.14)
    height=np.clip((hz-170)/290,0,1)
    frame=voiced*(.4+.35*strength+.25*height)*(.28+.72*amplitude)*(.45+.55*centered)
    n=len(frame)//50
    if n<WINDOW+8:raise ValueError("录音太短")
    candidates=[]
    for i in range(max(4,int(n*.09)),n-WINDOW-4):
        start=(i+4)*50
        sl=slice(start,start+LENGTH*50)
        score=frame[sl].mean()
        v=hz[sl][voiced[sl]]
        if len(v)<120:continue
        # Reject a flat instrumental pad and excessive accompaniment.
        spread=np.percentile(v,85)/max(1,np.percentile(v,15))
        coverage=voiced[sl].reshape(-1,100).mean(1)
        score*=1-.25*np.mean(coverage<.25)
        score*=min(1.,.65+.9*(spread-1))
        score*=1.035 if i/n>.23 else .95
        candidates.append(dict(start=i,score=round(float(score),5),
                               pitch90=round(float(np.percentile(v,90)),1)))
    chosen=[]
    for c in sorted(candidates,key=lambda r:r['score'],reverse=True):
        if all(abs(c["start"]-e["start"])>=25 for e in chosen):
            chosen.append(c)
        if len(chosen)==4:break
    if not chosen:raise ValueError("没有明显的独唱位置 "+d['file'])
    return chosen


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=20)
    p.add_argument('--minutes',type=int,default=12)
    p.add_argument('--ballads',action="store_true")
    args=p.parse_args()
    if args.ballads:
        MUSIC=ROOT/"输入"/"慢情歌对照"
        MANIFEST=MUSIC/"曲目.json"
        WORK=ROOT/"训练记录"/"慢情歌对照"
    WORK.mkdir(exist_ok=True)
    path=WORK/'选段.json'
    data=read(path) if path.is_file() else {}
    limit=time.monotonic()+60*args.minutes
    while time.monotonic()<limit:
        items=[x for x in read(MANIFEST) if args.ballads or x["title"]!="消愁"]
        for song in items:
            key=song['sha256']
            if key in data:continue
            data[key]=windows(song,MUSIC)
            atomic(path,data)
            print(len(data),song['file'],data[key][0],flush=True)
        if len(items)>=args.count:
            atomic(path,{song["sha256"]:data[song["sha256"]] for song in items})
            break
        time.sleep(6)
