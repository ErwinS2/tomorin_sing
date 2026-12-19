"""Independent pitched-voice, W breath, G attack and pitch checks."""
import sys,shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from training import blend15_metrics as metrics,air14_metrics as breaths,guard11_metrics as attack,guard11
from training.blend15_render import BASE,W,paths,read,write,digest,require


def score(key):
    folder=BASE/key
    proof,files,x=paths(key)
    waves={k:np.load(v,mmap_mode="r") for k,v in files.items()}
    report=metrics.analyze(x["guide"],x["hz"],waves)
    report.update(input=digest(folder/"整曲.json"),analysis=digest(Path(metrics.__file__)))
    write(folder/"发声.json",report)
    print(key,report["counts"],flush=True)
    if key.startswith("raw"):return
    old=guard11.source(int(key))[0]/"dry/G.npy"
    allfiles={"G":old,**files}
    air=breaths.analyze(x["guide"],x["hz"],dict(G=np.load(old,mmap_mode="r"),**waves))
    require(air["stats"]["W"]==read(W/key/"气流.json")["stats"]["W"],"W 气流基准不一致")
    air["input"]=report["input"]
    write(folder/"气流.json",air)
    with TemporaryDirectory(dir=BASE,prefix="scores-") as tmp:
        root=Path(tmp)/key
        root.mkdir()
        for k,f in allfiles.items():shutil.copyfile(f,root/(k+".npy"))
        write(root/"对齐.json",dict(identity=proof["identity"],shift=7,
                  files={k:digest(f) for k,f in allfiles.items()}))
        with patch.object(attack,"BASE",Path(tmp)),patch.object(attack,"ARMS",tuple(allfiles)):
            oldscore=attack.analyze(int(key))
    require(oldscore["stats"]["W"]==read(W/key/"字头.json")["stats"]["W"],"W 字头基准不一致")
    oldscore["input"]=report["input"]
    write(folder/"字头.json",oldscore)


def finish():
    groups=[]
    airy=[]
    attacks=[]
    for i in range(4):
        root=BASE/str(i)
        s,b,t=[read(root/(n+".json")) for n in ("发声","气流","字头")]
        require(s["input"]==b["input"]==t["input"]==digest(root/"整曲.json") and
          s["analysis"]==digest(Path(metrics.__file__)),"分数过期")
        groups.append(s)
        airy+=b["events"]
        attacks+=t["events"]
    report=metrics.aggregate(groups)
    for k,s in report["stats"].items():
        v=[e["arms"][k] for e in airy]
        s.update(weak=sum(e[k]["weak_risk"] for e in attacks),
                 new_weak=sum(e[k]["weak_risk"] and not e["W"]["weak_risk"] for e in attacks),
                 lost=sum(e[k]["anchor_lost"] for e in attacks),
                 spikes=sum(e[k].get("flag",False) for e in attacks),
                 air_risks=sum(e["risk"] for e in v),air_weak=sum(e["weak"] for e in v))
        inh=[e["arms"][k] for e in airy if e["kind"]=="inhale"]
        s.update(inhale=len(inh),inhale_line=float(np.median([e["peak_line_db"] for e in inh])),
                 inhale_corr=float(np.median([e["peak_repeat"] for e in inh])))
        print(k,s,flush=True)
    write(BASE/"四曲汇总.json",report)


if __name__=="__main__":
    for key in sys.argv[1:]:
        finish() if key=="all" else score(key)
