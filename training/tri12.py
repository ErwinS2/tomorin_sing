"""Four +7 trials on the frozen E/G guides. No training, stem extraction or re-pitching."""
from pathlib import Path
import sys
import time
import numpy as np
from assets import ROOT, digest, e435_paths
from training.sources07 import read, write

BASE = ROOT / "训练记录" / "三版盲听12"
OLD = ROOT / "训练记录" / "架构11"
TITLES = ("搁浅", "普通朋友", "浪漫血液", "黑色幽默")
ARMS = ("E", "G", "E435")


def check(ok, what):
    if not ok:
        raise ValueError(what)


def source(i):
    return (OLD if i < 2 else OLD/"加测") / str(i % 2)


def path(i, mode, arm):
    return ((BASE/str(i)) if arm=="E435" else source(i))/mode/(arm+".npy")


def inputs(i):
    from training import sources11, extra11, selected11
    from training.ablate07 import stamp
    module = sources11 if i < 2 else extra11
    frozen = module.freeze()
    x,r = module.load(i%2)
    p,b = r["plan"],r["back"]
    check(p["voice_semitones"]==p["rvc_semitones"]==p["backing_semitones"]==b["semitones"]==7
          and p["vocal_post_semitones"]==0 and not b["fallbacks"] and b["analysis_passes"]==1
          and frozen["rate"]==.52 and frozen["seed"]==2026, "incorrect shift or guide")
    ref=x.get("ref",x["guide"])
    identity=dict(seed=2026,guide=stamp(ref),pitch=stamp(x["hz"]),input=digest(source(i)/"source.json"),
                  device=read(path(i,"dry","E").with_suffix(".json"))["device"])
    check(identity["device"] in ("cpu","cuda"), "unexpected device")
    for arm,spec in (("E",frozen["voice"]),("G",selected11.resolve()[2])):
        f=path(i,"dry",arm)
        m=read(f.with_suffix(".json"))
        check(all(m[k]==v for k,v in identity.items()) and not m.get("disabled")
              and m["frames"]==r["n"] and m["sha256"]==digest(f) and m["epoch"]==spec["epoch"]
              and m["model_sha256"]==spec["weights"] and m["index_sha256"]==spec["index"]
              and m["plan"]["index_rate"]==.52 and m["plan"]["synthesis_seed"]==2026
              and all(m["plan"][k]==p[k] for k in ("voice_semitones","rvc_semitones","backing_semitones","vocal_post_semitones")),
              "different prior: "+arm)
    net,idx=e435_paths()
    identity.update(model_sha256=digest(net),index_sha256=digest(idx),epoch=435)
    return x,r,ref,identity


def read_dry(i,r,identity):
    from training.ablate07 import stamp
    file=path(i,"dry","E435")
    m=read(file.with_suffix(".json"))
    y=np.load(file,allow_pickle=False,mmap_mode="r")
    check(all(m[k]==v for k,v in identity.items()) and m["sha256"]==digest(file)
          and y.shape==(r["n"],) and m["frames"]==r["n"] and m["pcm"]==stamp(y)
          and m["plan"]["index_rate"]==.52 and m["plan"]["synthesis_seed"]==2026
          and all(m["plan"][k]==v for k,v in r["plan"].items())
          and m["lift"] and m["ride"] and np.isfinite(y).all() and np.any(y), "E435 dry mismatch")
    return y,m


def dry(i):
    import torch
    from cover import voice, audio
    from cover.voice_body import lift_voice
    from training.ablate07 import save
    from training import thermal
    torch.set_num_threads(5)
    x,r,ref,identity=inputs(i)
    file=path(i,"dry","E435")
    if file.with_suffix(".json").exists():
        read_dry(i,r,identity)
        return
    file.parent.mkdir(parents=True,exist_ok=True)
    device=identity["device"]
    start=time.monotonic()
    def progress(n,total):
        if device=="cuda":
            thermal.pause_if_hot(block=True)
        if n%4==0 or n==1 or n==total:
            print(TITLES[i],device,n,total,round(time.monotonic()-start,1),flush=True)
    plan=dict(r["plan"],synthesis_seed=2026)
    torch.manual_seed(2026)
    net,idx=e435_paths()
    raw=voice.convert(x["x"],x["hz"],r["cuts"],plan,device,.52,r["n"],progress,net,idx)
    y=lift_voice(audio.ride_voice(ref,raw),x["hz"],enabled=True)
    check(y.dtype==np.float32 and y.shape==(r["n"],) and plan["rvc_sample_rate"]==40000,"bad dry voice")
    save(file.parent,"E435",y,dict(**identity,plan=plan,ride=True,lift=True,seconds=time.monotonic()-start))
    read_dry(i,r,identity)
    print(TITLES[i],"E435 dry OK",flush=True)


if __name__=="__main__":
    for number in sys.argv[1:]:
        dry(int(number))
