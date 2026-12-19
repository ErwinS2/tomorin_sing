"""Offline screening for new excerpts. Every cut goes to a candidate-only folder."""
import argparse
import io
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from assets import ROOT, digest
from training.solo_audit import measure
from training.expand_high import _near_copy
from training.vocal_features import HOME, save, read, read_audio
from training.vocal_windows import SOURCES, STEMS

NAMES={"BV1LmCsBzEis":"春日影 · 2025 现场", "BV18YyzBuEmF":"迷路日々 · 6th LIVE",
       "BV1kPpeemEXz":"人間になりたいうた · 钢琴现场"}
CACHE=HOME/"网上初筛"


def stem(path):
    meta=read(path.with_suffix(".json"))
    raw=SOURCES/(path.stem.split("_")[0]+".m4a")
    sidecar=read(raw.with_suffix(".json"))
    if (meta["sha256"]!=digest(path) or meta["source"]!=digest(raw)
            or sidecar["sha256"]!=meta["source"] or sidecar["url"]!=meta["url"]):
        raise ValueError(path)
    y,sr=sf.read(path,dtype="float32")
    assert sr==44100 and y.shape==((meta["end"]-meta["start"])*sr,2)
    return y,meta


def scan(path):
    y,meta=stem(path)
    sid=path.name.split("_")[0]
    out=CACHE/path.with_suffix(".json").name
    if out.exists() and read(out)["sha256"]==meta["sha256"]:return
    fun,level=measure(y,sid)
    options=[]
    for width in [230,320,400]:
        for i in range(60,len(level)-width-60,25):
            j=i+width
            p=fun(i,j,full=False)
            if p["voiced_s"]<width*.0047 or p["periodicity"]<.75 or p["side_db"]>-8 or p["jumps"]>1:continue
            edge=(level[i:i+3].mean()+level[j-3:j].mean())/np.percentile(level[i:j],95)
            score=1.5*p["voiced_s"]/(width*.01)+p["periodicity"]+.00055*width-.42*edge-.12*len(p["flags"])
            options.append((score,i,j))
    picks=[]
    for _,i,j in sorted(options,reverse=True):
        if any(abs(i+j-a-b)<165 for a,b in picks):continue
        picks.append((i,j))
    rows=[]
    for i,j in sorted(picks):
        stats=fun(i,j)
        stats.update(start=i/100+meta["start"],end=j/100+meta["start"])
        rows.append(stats)
    save(out,dict(**meta,options=rows))
    print(path.stem,len(rows),sum(not r["reject"] for r in rows),flush=True)


def norm(y,sr):
    x=soxr.resample(y,sr,8000)
    return x/max(np.linalg.norm(x),1e-9)


def publish(recipe):
    bank={}
    urls=set()
    for group in ("本地清单","历史清单","窗口清单","旧源清单"):
        for old in read(HOME/(group+".json")):
            if old["duplicate_of"]: continue
            x,sr,_=read_audio(ROOT/old["path"])
            bank[old["id"]]=norm(x,sr)
            urls.add(old["song_source"])
    result=[]
    for name,slices in recipe.items():
        file=STEMS/(name+".wav")
        track,meta=stem(file)
        sid=name.split("_")[0]
        if meta["url"] in urls:raise ValueError("来源与本地重叠")
        for a,b in slices:
            if not(meta["start"]+.35<=a<b<=meta["end"]-.35 and 1.3<=b-a<=4.35):
                raise ValueError((a,b))
            if any(r["source_sha256"]==meta["source"] and a<r["end"] and b>r["start"] for r in result):
                raise ValueError("重叠切点")
            start=round((a-meta["start"])*100)
            y=track[start*441:(start+round((b-a)*100))*441].copy()
            taper=np.linspace(0,1,220)[:,None]
            y[:220]*=taper
            y[-220:]*=taper[::-1]
            peak=float(abs(y).max())
            if not 0.0001<peak<1:raise ValueError("电平异常")
            buf=io.BytesIO()
            sf.write(buf,y,44100,format="WAV",subtype="PCM_24")
            buf.seek(0)
            y=sf.read(buf,dtype="float32")[0]
            score,_=measure(y,sid)
            measurements=score(0,len(y)//441)
            rid="W%03d"%(len(result)+1)
            normed=norm(y.mean(1),44100)
            similarity,nearest=_near_copy(normed,bank)
            if similarity>=.95:raise ValueError("跨来源相似",nearest)
            bank[rid]=normed
            path=HOME/"网上切片"/f"{sid}_{round(a*100):05}_{round(b*100):05}.wav"
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(buf.getvalue())
            risk=measurements["reject"]
            info="、".join(risk) if risk else "未触发旧筛选阈值"
            result.append(dict(id=rid,group="web",title=NAMES[sid],path=path.relative_to(ROOT).as_posix(),
                song_source=meta["url"],start=a,end=b,note="第三方现场录音，Ugamii 七模型提取"+("，再提主唱并去混响" if "seven_sha256" in meta else "")+"。"+info+"。仅供本机复核。",
                duplicate_of="",sha256=digest(path),source_sha256=meta["source"],stem_sha256=meta["sha256"],
                nearest=nearest,correlation=round(similarity,5),measurements=measurements))
            print(rid,name,a,b,"声纹",round(measurements["speaker"],3),"相似峰",round(similarity,3),info,flush=True)
    save(HOME/"网上清单.json",result)


if __name__=="__main__":
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument("--publish-candidates",action="store_true")
    if p.parse_args().publish_candidates:
        publish(read(HOME/"网上切点.json"))
    else:
        for item in sorted(STEMS.glob("*.wav")):
            scan(item)
