"""Immutable receipt for the user-selected W voice. Never rewrite a baseline file."""
from pathlib import Path
from assets import ROOT,digest
from training import air14_train as w, selected11
from training.sources07 import read,write
from training.guard11 import require
BASE=ROOT/"训练记录/架构15"
CACHE=ROOT/".cache/blend15"
W=w.BASE
SEAL=BASE/"W基准.json"


def freeze():
    model,index,info=selected11.resolve()
    meta=read(W/"训练.json")
    songlist=read(W/"试听/验收.json")["songs"]
    require(info==meta["base"] and meta["sha256"]==digest(W/"air.pt") and
            meta["model"]==digest(ROOT/"cover/air14.py") and len(songlist)==4,"W 未通过核验")
    documents=[ROOT/p for p in ("cover/air14.py","cover/air14_dual.py","training/air14_train.py",
        "training/air14_render.py","training/air14_convert.py","cover/infer11.py","cover/stage11.py")]
    documents.extend([model,index,W/"air.pt",W/"训练.json",W/"试听/验收.json",W/"素材.json"])
    for i,s in enumerate(songlist):
        d=W/str(i)
        f=read(d/"整曲.json")
        wave=s["versions"]["W"]
        original=W/"试听"/wave["file"]
        require(digest(d/"W.npy")==wave["input"]==f["versions"]["W"] and
                digest(original)==wave["sha256"] and f["shift"]==7 and
                f["code"]==digest(ROOT/"cover/air14_dual.py") and f["decoder"]==meta["sha256"],
                "W 整曲版本不一致")
        documents.extend([d/"W.npy",d/"整曲.json",d/"W.json",original])
    row=dict(name="W",seed=1417,training=meta["selected"],base=info,
             files={p.relative_to(ROOT).as_posix():digest(p) for p in documents})
    BASE.mkdir(exist_ok=True)
    if SEAL.exists():require(read(SEAL)==row,"冻结基准变化")
    else:write(SEAL,row)
    return row

if __name__=="__main__":print("W verified",len(freeze()["files"]),digest(SEAL))
