"""Two full songs with exactly one frozen guide, J band and random seed per pair."""
import argparse
from time import monotonic
import numpy as np
import torch
from assets import ROOT,local_voice,digest
from cover import voiced_motion, stage06_infer as E
from cover.voice_body import lift_voice
from training.ablate07 import stamp,save
from training.sources11 import BASE,freeze,load,read


def render(i,version):
    torch.set_num_threads(4)
    device="cpu"
    epoch=20
    config=freeze()
    source=BASE/str(i)
    folder=source/"dry"
    x,row=load(i)
    guide=x.get("ref",x["guide"])
    plan=dict(row["plan"],synthesis_seed=2026)
    if version=="E":
        model,index=local_voice("stage06")
        info=config["voice"]
        tag=dict(epoch=epoch,steps=info["steps"],model_sha256=info["weights"],index_sha256=info["index"])
    else:
        from training import train11
        info=read(BASE/"选轮.json")["mixed"]
        model,index=ROOT/info["path"],train11.data11.INDEX
        tag=dict(epoch=info["epoch"],steps=info["steps"],model_sha256=info["sha256"],
                 index_sha256=info["index_sha256"],selection=digest(BASE/"选轮.json"))
    if tag["model_sha256"]!=digest(model) or tag["index_sha256"]!=digest(index):
        raise ValueError("模型或索引变化")
    identity=dict(device=device,seed=2026,input=digest(source/"source.json"),
                  guide=stamp(guide),pitch=stamp(x["hz"]),disabled=None,**tag)
    if version=="G":
        prior=read(folder/"E.json")
        if any(prior[k]!=identity[k] for k in ("device","input","seed","guide","pitch","disabled")):
            raise ValueError("与 E 基准不一致")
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
    if version=="E":
        loaded=voiced_motion.configure(E.bundle(model,index,device),plan,"legacy")
        convert=E.synthesize
    else:
        loaded=train11.bundle(model,device)
        convert=train11.synthesize
    def progress(done,total):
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
    p.add_argument("version",choices=["E","G"])
    p.add_argument("ids",type=int,choices=[0,1],nargs="+")
    args=p.parse_args()
    for i in args.ids: render(i,args.version)
