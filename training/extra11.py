"""Return to the two historical +7 recordings with the already selected G. No training."""
import argparse
import sys
import shutil
from time import monotonic
import numpy as np
import torch
from assets import ROOT, digest
from training import sources07 as old, sources11 as main, selected11
from training.sources07 import read, write
from training.ablate07 import stamp,save
from training.p0_holdout import require
from cover.voice_body import lift_voice

BASE=main.BASE/"加测"
NAMES=("浪漫血液","黑色幽默")


def copy_verified(source,target):
    if not target.exists():
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp=target.with_suffix(target.suffix+".partial")
        shutil.copyfile(source,tmp)
        tmp.replace(target)
    require(digest(source)==digest(target),"历史音源与副本不一致 "+str(source))


def freeze():
    current=main.freeze()
    previous=old.freeze()
    require(current["voice"]==previous["voice"] and current["code"]==previous["code"],"E 或 K 版本已变")
    require(digest(BASE/"选轮.json")==digest(main.BASE/"选轮.json"),"所用 G 与新曲不一致")
    return previous


def load(i):
    x,row=old.load(i)
    require(digest(BASE/str(i)/"source.json")==digest(old.BASE/str(i)/"source.json"),"原整曲时间轴已改变")
    return x,row


def prepare():
    BASE.mkdir(parents=True,exist_ok=True)
    copy_verified(main.BASE/"选轮.json",BASE/"选轮.json")
    copy_verified(main.BASE/"选轮.md",BASE/"选轮.md")
    copy_verified(main.BASE/"评分标准.md",BASE/"评分标准.md")
    config=freeze()
    info=config["voice"]
    selected11.resolve()
    seal=read(BASE/"选轮.json")
    require(seal["E"]["sha256"]==info["weights"] and seal["E"]["index_sha256"]==info["index"],"旧 E 不符")
    for i in (0,1):
        a,b=old.BASE/str(i),BASE/str(i)
        copy_verified(a/"source.json",b/"source.json")
        x,row=load(i)
        prior=read(a/"dry/E.json")
        require(prior["input"]==digest(a/"source.json") and not prior["disabled"]
                and prior["sha256"]==digest(a/"dry/E.npy") and prior["seed"]==2026
                and prior["guide"]==stamp(x.get("ref",x["guide"])) and prior["pitch"]==stamp(x["hz"])
                and prior["device"] in ("cpu","cuda"),"旧 E 证据不符")
        copy_verified(a/"dry/E.npy",b/"dry/E.npy")
        prior.update(epoch=info["epoch"],steps=info["steps"],model_sha256=info["weights"],
                     index_sha256=info["index"],origin=digest(a/"dry/E.json"))
        write(b/"dry/E.json",prior)
        print(i,NAMES[i],row["seconds"],prior["device"],prior["sha256"][:10],flush=True)


def render(i):
    from training import train11
    torch.set_num_threads(4)
    freeze()
    version="G"
    source=BASE/str(i)
    folder=source/"dry"
    prior=read(folder/"E.json")
    device=prior["device"]
    x,row=load(i)
    guide=x.get("ref",x["guide"])
    plan=dict(row["plan"],synthesis_seed=2026)
    model,index,info=selected11.resolve()
    identity=dict(device=device,seed=2026,input=digest(source/"source.json"),
                  guide=stamp(guide),pitch=stamp(x["hz"]),disabled=None,
                  epoch=info["epoch"],steps=info["steps"],model_sha256=info["weights"],
                  index_sha256=info["index"],selection=info["selection"])
    require(all(identity[k]==prior[k] for k in ("guide","pitch","input","seed","device","disabled")),
            "与旧 E 输入不一致")
    file=folder/(version+".json")
    if file.exists():
        data=read(file)
        if (any(data.get(k)!=v for k,v in identity.items()) or data["frames"]!=row["n"]
              or data["sha256"]!=digest(file.with_suffix(".npy"))):
            raise ValueError("已有干声与配置不符")
        print(i,version,"复核通过",flush=True)
        return
    start=monotonic()
    torch.manual_seed(2026)
    loaded=train11.bundle(model,device)
    convert=train11.synthesize
    def progress(done,total):
        if device=="cuda":
            from training import thermal
            thermal.pause_if_hot(block=True)
        print(i,version,done,total,round(monotonic()-start,1),flush=True)
    raw=convert(x["x"],x["hz"],row["cuts"],plan,device,.52,guide,progress,loaded=loaded)
    dry=lift_voice(raw,x["hz"],enabled=True)
    if (dry.shape!=(row["n"],) or dry.dtype!=np.float32 or plan["index_rate"]!=.52
           or plan["rvc_semitones"]!=7 or plan["backing_semitones"]!=7
           or plan["voice_semitones"]!=7 or plan["vocal_post_semitones"]!=0):
        raise ValueError("时间轴或移调不符")
    save(folder,version,dry,dict(plan=plan,**identity,seconds=round(monotonic()-start,2)))
    print("整曲干声完成",i,version,stamp(dry)[:12],flush=True)



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["prepare","0","1"])
    task=p.parse_args().task
    if task=="prepare": prepare()
    else: render(int(task))
