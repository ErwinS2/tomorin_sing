"""Reuse G's existing attack, short-vowel and missing-phoneme tests without editing them."""
import sys
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from assets import digest
from cover import voc13
from training import guard11_metrics as legacy,guard11,voc13_render
from training.voc13_cache import BASE,read,write,require,inputs
from training.voc13_probe import points,from_wave,stats

KEYS=("G","U","V")


def paths(i):
    _,src,x,row,identity=inputs(i)
    root=BASE/str(i)
    proof=read(root/"整曲.json")
    require(proof["identity"]==identity and proof["engine"]==digest(Path(voc13.__file__))
            and proof["render"]==digest(Path(voc13_render.__file__)),"渲染条件发生改变")
    # Listen against the actual archived G. The replay is just a numerical control.
    files={k:(src/"dry/G.npy" if k=="G" else root/(k+".npy")) for k in KEYS}
    require(all(digest(files[k])==proof["versions"][k] for k in ("U","V")),"整曲文件已变化")
    return proof,files,x


def evaluate(i):
    folder=BASE/str(i)
    proof,files,x=paths(i)
    with TemporaryDirectory(prefix="scores-",dir=BASE) as tmp:
        local=Path(tmp)/str(i)
        local.mkdir()
        for k,file in files.items():
            shutil.copyfile(file,local/(k+".npy"))
        write(local/"对齐.json",dict(identity=proof["identity"],shift=7,
                              files={k:digest(file) for k,file in files.items()}))
        with patch.object(legacy,"ARMS",KEYS),patch.object(legacy,"BASE",Path(tmp)):
            r=legacy.analyze(i)
    frames,hot=points(i)
    require(np.array_equal(frames,[e["G"]["peak_frame"] for e in r["events"] if "flag" in e["G"]]),
            "字头时刻不匹配")
    r["phase"]={}
    for k in (*KEYS,"guide"):
        wave=x["guide"] if k=="guide" else np.load(files[k],mmap_mode="r")
        z=from_wave(wave,frames)
        r["phase"][k]=dict(all=stats(z,np.ones_like(hot)),flagged=stats(z,hot),other=stats(z,~hot))
        print(i,k,"ppc",*[round(v,5) for v in r["phase"][k]["all"].values()])
    old=read(guard11.BASE/str(i)/"复核.json")
    require(old["stats"]["G"]==r["stats"]["G"],"未还原上轮 G 评分")
    r["source"]=digest(folder/"整曲.json")
    write(folder/"字头.json",r)


def aggregate():
    rows=[read(BASE/str(i)/"字头.json") for i in range(4)]
    all_events=[e for r in rows for e in r["events"]]
    hot=np.concatenate([points(i)[1] for i in range(4)])
    sums={}
    signals={k:[] for k in (*KEYS,"guide")}
    for i,r in enumerate(rows):
        proof,files,x=paths(i)
        require(r["source"]==digest(BASE/str(i)/"整曲.json"),"数据来源已变")
        for k in signals:
            y=x["guide"] if k=="guide" else np.load(files[k],mmap_mode="r")
            signals[k].append(from_wave(y,points(i)[0]))
    for k,items in signals.items():
        z=np.concatenate(items)
        s=sums[k]=dict(all=stats(z,np.ones_like(hot)),flagged=stats(z,hot),other=stats(z,~hot))
        if k=="guide":
            continue
        refs=[e for e in all_events if e["G"].get("flag")]
        d=np.array([e[k]["fixed_db"]-e["G"]["fixed_db"] for e in refs])
        s.update(anchors=len(all_events),measured=len(z),baseline_hot=len(d),mean_db=float(d.mean()),
                 below=int((d<=-1.).sum()),above=int((d>=1.).sum()),
                 marks=sum(e[k].get("flag",False) for e in all_events),
                 weak=sum(e[k]["weak_risk"] for e in all_events),lost=sum(e[k]["anchor_lost"] for e in all_events),
                 new_weak=sum(len(r["stats"][k]["weak_new"]) for r in rows),
                 new_lost=sum(len(r["stats"][k]["lost_new"]) for r in rows),
                 early=sum(r["stats"][k]["unvoiced"] for r in rows))
        print(k,s)
    write(BASE/"四曲汇总.json",sums)


if __name__=="__main__":
    for a in sys.argv[1:]:
        aggregate() if a=="all" else evaluate(int(a))
