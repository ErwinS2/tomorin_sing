"""Issue 8 independently loudness-matched groups. Only unmodified 24-bit PCM is eligible."""
import sys
import numpy as np
from training import classic09, publish11, mix12, transient11
from training.tri12 import BASE, ARMS, TITLES, path, inputs, read_dry, check, source, read, write, digest

DEST=BASE/"试听"


def group(i,kind):
    check(kind in ("dry","mix"),"bad group")
    _,r,_,identity=inputs(i)
    read_dry(i,r,identity)
    n=r["n"]
    if kind=="mix":
        plugins={k:digest(v) for k,v in transient11.PLUGINS.items()}
        for arm in ARMS:
            mix12.verify(i,r,identity,arm,plugins)
    old=source(i).parent/"试听"
    prior=read(old/"验收.json")[f"{i%2}/{kind}"]
    check(prior["frames"]==n and prior["title"]==TITLES[i] and prior["pitch"]==7
          and prior["source"]==identity["input"] and prior["band"]==r["files"]["band"]
          and prior["status"]["technical_passed"],"old input mismatch")
    folder=DEST/str(i)
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/(kind+".json")
    previous=read(out) if out.exists() else None
    records={}
    for arm in ARMS:
        p=path(i,kind,arm)
        d=read(path(i,"dry",arm).with_suffix(".json"))
        m=dict(file=f"{i}/{arm}_{kind}.wav",input=read(p.with_suffix(".json"))["sha256"],
               manifest=digest(p.with_suffix(".json")),model=d["model_sha256"],index=d["index_sha256"],
               epoch=d["epoch"])
        if arm in prior["versions"]:
            ref=prior["versions"][arm]
            check(all(ref[k]==v for k,v in m.items() if k!="file"),"previous proof mismatch")
        m.update(publish11._measure(p,kind,n,m))
        records[arm]=m
    target=classic09.paired_target(prior["target_lufs"],records)
    for arm,m in records.items():
        p=path(i,kind,arm)
        dest=DEST/m["file"]
        if previous:
            m.update({k:previous["versions"][arm][k] for k in
                      ("sha256","gain_db","frames","output_lufs","output_peak")})
        else:
            reuse=None
            if arm in prior["versions"] and abs(prior["target_lufs"]-target)<1e-7:
                ref=prior["versions"][arm]
                check(ref["file"]==f"{i%2}/{arm}_{kind}.wav","prior track name")
                reuse=(old/ref["file"],ref)
            classic09.emit(p,dest,m,target,n,reuse)
        publish11._check_wave(dest,p,m,target,n,remeasure=bool(previous))
    levels=[m["output_lufs"] for m in records.values()]
    spread=max(levels)-min(levels)
    check(spread<=.01 and len({m["sha256"] for m in records.values()})==3,"levels or repeated arms")
    result=dict(title=TITLES[i],kind=kind,frames=n,seconds=n/44100,pitch=7,seed=2026,device=identity["device"],
                source=identity["input"],pitch_hash=identity["pitch"],guide=identity["guide"],band=r["files"]["band"],
                target_lufs=target,spread=spread,versions=records)
    if previous:
        check(previous==result,"proof changed")
    else:
        write(out,result)
    print(TITLES[i],kind,"OK",round(target,3),"LUFS, spread",round(spread,6),flush=True)


def finish():
    data={}
    for i,title in enumerate(TITLES):
        for kind in ("dry","mix"):
            row=read(DEST/str(i)/(kind+".json"))
            check(row["title"]==title and row["kind"]==kind and row["pitch"]==7 and row["spread"]<=.01
                  and set(row["versions"])==set(ARMS),"bad group")
            if kind=="mix":
                check(all(row[k]==data[f"{i}/dry"][k] for k in
                      ("frames","guide","pitch_hash","source","device","band","seed")),"timing mismatch")
            for a,m in row["versions"].items():
                check(m["file"]==f"{i}/{a}_{kind}.wav" and digest(DEST/m["file"])==m["sha256"]
                      and digest(path(i,kind,a))==m["input"],"changed file")
            data[f"{i}/{kind}"]=row
    write(DEST/"验收.json",data)
    print("Validated 24 tracks",flush=True)


if __name__=="__main__":
    kind=sys.argv[1]
    if kind=="finish":
        finish()
    else:
        for i in (list(map(int,sys.argv[2:])) or range(4)):
            group(i,kind)
