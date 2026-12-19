"""Matched, fixed +5 listening windows. Import verified full-chain stems or prepare new ones."""
import argparse
import os
import numpy as np
import soundfile as sf

from assets import ROOT, digest
from training import sep_experiment as exp
from training.sep_experiment import SR, WINDOW, MARGIN, CONTEXT, LENGTH, pcm, save, read, record, check

BASE = ROOT / "训练记录" / "饱满度实验"
WORK = BASE / "work"
TITLES = ("可惜没如果", "说好的幸福呢", "安静", "搁浅")


def source(i):
    row, = (r for r in read(BASE.parent / "模型对照升5" / "实测.json") if r["title"] == TITLES[i])
    if row.get("file"):
        path = ROOT / "输入" / row["collection"] / row["file"]
    else:
        path, = [p for p in (ROOT/"输入").glob("*"+row["title"]+"*") if p.suffix in {".m4a", ".mp3"}]
    if digest(path) != row["source"] or row["duration"] != LENGTH:
        raise ValueError("选段或音源变化")
    return row, path


def import_stems(i, folder):
    row, path = source(i)
    meta, seven, post = (read(folder/(k+".json")) for k in ("meta", "seven", "post"))
    if (not all(row[k]==meta[k] for k in ("title", "source", "artist", "start","duration"))
            or len(seven["models"])!=7 or seven["output"]!=post["input"]):
        raise ValueError("完整分离溯源失败")
    signals = {}
    for stem, field in [("song",None),("lead","lead"),("B","dry")]:
        x, sr = sf.read(folder/(stem+".wav"), dtype="float32")
        check(x, WINDOW)
        if sr != SR or (field and pcm(x)!=post[field]):
            raise ValueError("分轨已改变")
        signals[field or "song"] = x
    from cover import audio
    mix = audio.decode(path,0,None)
    lo = (row["start"]-MARGIN)*SR
    if not np.array_equal(mix[lo:lo+WINDOW*SR],signals["song"]):
        raise ValueError("原曲窗口未对齐")
    commit(i,row,signals,dict(origin=str(folder.relative_to(ROOT)),seven=seven["output"]))


def commit(i,row,signals,receipt):
    w = WORK / str(i)
    w.mkdir(parents=True,exist_ok=True)
    for name,x in signals.items():
        check(x, WINDOW)
        save(w/(name+".wav"),x)
    record(w/"input.json", title=row["title"],artist=row["artist"],start=row["start"],duration=LENGTH,
           margin=MARGIN,source=row["source"],stems={k:pcm(x) for k,x in signals.items()},chain=receipt)
    print(TITLES[i],"verified",flush=True)


def prepare(i):
    row,path = source(i)
    from cover import audio
    w = BASE/"extended"/str(i)
    w.mkdir(parents=True,exist_ok=True)
    a = (row["start"]-MARGIN-CONTEXT)*SR
    x = audio.decode(path,0,None)[a:a+(2*CONTEXT+WINDOW)*SR]
    check(x, WINDOW+2*CONTEXT)
    save(w/"input.wav", x)
    save(w/"song.wav",exp.core(x))
    record(w/"meta.json",title=row["title"],artist=row["artist"],start=row["start"],duration=LENGTH,
           input=pcm(x),source=row["source"])


def production(i):
    from cover.full_separation import extract
    row,path = source(i)
    mix,_,lead,dry,stats = extract(path,row["start"]-MARGIN,WINDOW,True,"cuda",
                                   lambda pct,msg:print(msg,flush=True),dereverb=True)
    if stats["source"] != row["source"]:
        raise ValueError("曲目不符")
    commit(i,row,dict(song=mix,lead=lead,dry=dry),stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase",choices=["import","prepare","seven","post","production"])
    ap.add_argument("indices", nargs="+",type=int,choices=range(4))
    args = ap.parse_args()
    os.environ["RVC_THERMAL_GUARD"] = "1"
    for i in args.indices:
        if args.phase=="import":
            import_stems(i,exp.WORK/str(i))
        elif args.phase=="prepare":
            prepare(i)
        elif args.phase=="production":
            production(i)
        else:
            fn = exp.seven if args.phase=="seven" else exp.post
            fn(i,work=BASE/"extended",titles=TITLES)
            if args.phase=="post":
                import_stems(i,BASE/"extended"/str(i))
