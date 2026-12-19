"""Historical exercise on E/F dry renders before training. No tuning on new songs."""
from types import SimpleNamespace
import numpy as np
from assets import digest, ROOT
from cover.infer11 import support
from training import scores07 as score
from training.sources07 import BASE as LEGACY, read,write
from training.sources11 import BASE

def check(i,arm):
    folder=LEGACY/str(i)
    source=read(folder/"source.json")
    meta=read(folder/"dry"/(arm+".json"))
    def load(k,expected):
        path=folder/(k+".npy")
        if digest(path)!=expected: raise ValueError(k)
        return np.load(path,mmap_mode="r")
    guide,hz=[load(k,source["files"][k]) for k in ("guide","hz")]
    raw=load("dry/"+arm,meta["sha256"])
    if digest(folder/"source.json")!=meta["input"]: raise ValueError(arm)
    p=score.p0
    ref=p._features(p._mono(guide))
    valid=(ref["hz"]>75.) & (ref["rms"]>.07*np.percentile(ref["rms"],97))
    info=SimpleNamespace(valid=valid,feature=ref,points=p._anchors(ref,valid))
    def measure(y):
        feat=p._features(y)
        score0=score._consonants(info,feat)[0]
        scale=float(np.median(feat["rms"][valid])/np.median(ref["rms"][valid]))
        items=[p._event(j,ref,valid,{"voice":feat},{"voice":scale}) for j in info.points]
        return score0,{r["time_s"]:r for r in items if r["eligible"]}
    altered,settings=support(raw,guide,hz)
    x,first=measure(raw)
    y,last=measure(altered)
    flagged={str(t):dict(vowel=event["anchor_s"],was=event["voice"],now=last[t]["voice"])
             for t,event in first.items() if event["voice"]["anchor_lost"]}
    return dict(before=x,after=y,flagged=flagged,params=settings,source=meta["input"],voice=meta["sha256"])


if __name__=="__main__":
    rows={}
    for i,title in enumerate(("浪漫血液","黑色幽默")):
        for arm in ("E","F"):
            row=check(i,arm)
            print(title,arm,*(tuple(row[s][k] for k in ("weak","strong","lost")) for s in ("before","after")))
            rows[title+arm]=row
    write(BASE/"旧曲弱发音消融.json",dict(rows=rows,code=digest(ROOT/"cover/infer11.py")))
