"""Classify voice candidates for listening. Never modifies any training manifests."""
from collections import Counter
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d as avg, median_filter
from assets import ROOT,digest
from training.vocal_features import HOME,RAW,read,save,extract,read_audio

BREATH="带音高气声"
CHANGE="气实转换"
LOW="中低音浊音"
SOFT="轻声转强"
TAIL="实声转轻"
INHALE="换气"
LO="低于 C4"
FIRM="稳定浊音"
AIR="气声线索"
TRANS="轻重变化线索"


def spans(mask,n):
    pairs=np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)
    return [(int(i),int(j)) for i,j in pairs if j-i>=n]


def regions(d):
    pitch,alt,conf,corr,level,noise,share=(d[k] for k in ("f0","alt","conf","corr","db","noise","share"))
    voiced=(pitch>=85)&(pitch<=1000)&(level>-23)
    pair=voiced&(abs(alt-pitch)<.04*pitch)&(conf>=.7)
    stable=pair&(corr>=.82)
    low=stable&(pitch<=330)&(alt<=330)
    deep=low&(pitch<261.63)&(alt<261.63)
    # Mid/high frequency aperiodicity is one listening cue, not a breath label.
    gap=noise-share
    air=pair&(level<=-3)&(noise>-34)&(gap>-2.4)&(share<-9)&(corr<.972)
    def cluster(mask,size,n):
        return spans((avg(mask.astype(float),size,mode="constant")>.54)&voiced,n)
    hits={LOW:cluster(low,9,16),LO:cluster(deep,7,10),FIRM:cluster(stable,9,30),
          AIR:cluster(air,7,7)}
    # Two consecutive 100 ms windows of continuous phonation. Intensity is not breathiness.
    z=median_filter(level,5)
    v=avg(pair.astype(float),10,mode="constant")
    rms=avg(z,10,mode="nearest")
    changes=[]
    for i in range(5,len(v)-25):
        j=i+17
        if v[i]>.74 and v[j]>.74 and np.all(voiced[i:j]) and abs(rms[j]-rms[i])>7:
            changes.append((i-5,j+5))
    hits[TRANS]=changes
    tags,spots=[],[]
    for label,ranges in hits.items():
        if not ranges:continue
        i,j=max(ranges,key=lambda q:q[1]-q[0])
        spots.append(dict(label=label,start=i/100,end=j/100))
        tags.append(label)
    if any(b-a>=18 for a,b in spans(stable&(pitch>=523.25),18)):
        tags.append("高音")
    if not tags:tags.append("短句或换字")
    data=dict(voiced_s=round(float(voiced.sum())/100,2),low_s=round(float(low.sum())/100,2),
              below_c4_s=round(float(deep.sum())/100,2),confirmed_f0_s=round(float(pair.sum())/100,2),
              air_hint_s=round(float(air.sum())/100,2))
    hz=round(float(np.median(pitch[pair])),1) if pair.any() else None
    return tags,spots,data,hz


def classify(row,notes,preview=True):
    r=row.copy()
    path=ROOT/r["path"]
    if digest(path)!=r["sha256"]:
        raise ValueError("输入已变更 "+str(path))
    p=RAW/(r["sha256"]+".npz")
    if not p.exists():p=extract(path)
    with np.load(p) as d:
        tags,spots,stats,hz=regions(d)
        duration=round(float(d["duration"]),3)
    rid=r["id"]
    if path.suffix==".npz":
        wav=HOME/"训练片段试听"/(rid+".wav")
        if preview:
            y,sr,_=read_audio(path)
            wav.parent.mkdir(parents=True,exist_ok=True)
            if not wav.exists() or not np.array_equal(sf.read(wav,dtype="float32")[0],y):
                sf.write(wav,y,sr,subtype="FLOAT")
        listen=wav.relative_to(ROOT).as_posix()
    else:listen=r["path"]
    status={"train":"已入训","selected":"备选","pending":"隔离待核","web":"网上候选"}[r["group"]]
    reason="声学预筛，待逐段复听"
    manual=notes.get(rid)
    if manual:
        reason=manual["comment"]
        if r["group"] in ("selected","web"):
            status=manual["status"]
        tags=[t for t in tags if t not in (AIR,TRANS)]
        spots=[s for s in spots if s["label"] not in (AIR,TRANS)]
        for name,start,end in reversed(manual["marks"]):
            if not (0<=start<end<=duration+.005):raise ValueError((rid,name,start,end,duration))
            if name not in tags:tags.insert(0,name)
            spots.insert(0,dict(label=name,start=start,end=min(end,duration)))
    if r["group"]=="web" and r.get("measurements",{}).get("reject"):
        status="网络待核"
    if r["duplicate_of"]:
        status="已有同段"
        reason="已计入 "+r["duplicate_of"]+"，排除重复。"+reason
    elif r["group"]=="pending":
        reason="单列复核，不入训。"+reason
    r.update(listen=listen,duration=duration,hz=hz,tags=tags,spots=spots,stats=stats,
             status=status,reason=reason,reviewed=bool(manual))
    return r


def run():
    import torch
    torch.set_num_threads(2)
    rows=[]
    for name in ("本地清单","历史清单","旧源清单","窗口清单","网上清单"):
        f=HOME/(name+".json")
        if f.is_file():rows+=read(f)
    notes=read(HOME/"听评标注.json") if (HOME/"听评标注.json").is_file() else {}
    for extra in ("窗口听评","训练听评1","训练听评2","隔离听评","网上听评"):
        p=HOME/(extra+".json")
        if p.exists():
            extra_notes=read(p)
            if notes.keys() & extra_notes.keys(): raise ValueError("重复标注 "+str(p))
            notes.update(extra_notes)
    if len({r["id"] for r in rows})!=len(rows):raise ValueError("编号重复")
    output=[classify(r,notes) for r in rows]
    unique=[r for r in output if not r["duplicate_of"]]
    if not set(notes).issubset({r["id"] for r in output}):raise ValueError("孤立的听评记录")
    save(HOME/"分类结果.json",output)
    for typ in ("train","selected","pending","web"):
        subset=[r for r in unique if r["group"]==typ]
        print(typ,len(subset),round(sum(r["duration"] for r in subset),2),
              Counter(t for r in subset for t in r["tags"]),flush=True)
    print("status",Counter(r["status"] for r in output))
    return output


if __name__=="__main__":
    run()
