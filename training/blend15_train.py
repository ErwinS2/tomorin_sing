"""Supervised learning of breath and harmonic power ratios from aligned real singing only."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from cover import air14 as a,blend15 as x
from training import air14_train as old,thermal
from training.blend15_base import BASE,SEAL,freeze,read,write,digest,require
from training.blend15_data import PAIRS,KINDS
SEED=1516
PATH=BASE/"mixer.pt"
REPORT=BASE/"学习.json"
N=42


def pair(r):
    p=PAIRS/(r["id"]+"-real.npz")
    with np.load(p) as raw,np.load(PAIRS/(r["id"]+".npz")) as base:
        require(str(base["input"])==digest(p),"配对数据有变")
        return [torch.tensor(z,dtype=torch.float32)[None] for z in
                (raw["wave"],raw["hz"],raw["labels"],base["base"],base["pitch"])]


@torch.no_grad()
def prepare(rows,air,device):
    count=Counter(r["source"] for r in rows)
    tensors=[]
    for r in rows:
        wave,hz,labels,base,pitch=pair(r)
        base=base[:,None]
        wave=wave[:,None]
        c=x.context(wave,hz,air)
        source=x.ratios(a.spectrum(base),pitch)
        target=x.ratios(a.spectrum(wave),hz)
        features=x.features(c,source,pitch)
        # Do not learn room noise, rests, missing F0 or gross alignment errors.
        reliable=((pitch>135)&(pitch<880)&(hz>135)&((pitch-hz).abs()<hz*.07))[:,None]
        valid=(c[:,8:9]>-.72)&(c[:,2:3]>.25)&(c[:,6:7]<.74)&reliable
        valid[:,:,:4]=valid[:,:,-4:]=False
        # Reduce the leverage of many clips cut from a single performance.
        factor=min(1.,(8/count[r["source"]])**.5)
        if r["id"].startswith("Z") or r["added"]:factor*=.72
        entry=torch.cat((features,target,labels,valid.float(),torch.full_like(c[:,:1],factor)),1)
        require(torch.isfinite(entry).all(),"训练输入存在非有限值")
        tensors.append(entry[0])
    n=max(t.size(1) for t in tensors)
    return torch.stack([F.pad(t,(0,n-t.size(1))) for t in tensors]).to(device)


def unpack(data):
    return data.split((x.INPUTS,3,4,1,1),1)


def weighted(v,w):
    return (w*v).sum()/(w.expand_as(v).sum().clamp_min(1.))


def step(model,data,augment):
    features,truth,lab,mask,factor=unpack(data)
    src=features[:,-5:-2]*18.
    weight=mask*factor*(1+3.8*lab[:,:3].amax(1,keepdim=True)+lab[:,3:4])
    if augment:
        features=features.clone()
        # Simulate differences in singer range, spectral colour and microphone.
        def noise(n):return torch.randn(len(src),n,1,device=data.device)
        features[:,7:8]+=noise(1)*.44*features[:,:1]
        features[:,9:18]+=noise(9)*.058
        features[:,21:22]+=noise(1)*.16
        features[:,6:7]+=noise(1)*.09
        features[:,8:9]+=noise(1)*.08
    change,states=model(features)
    prediction=src+change*x.protected(features)
    error=prediction-truth
    def robust(e):return F.smooth_l1_loss(e,torch.zeros_like(e),beta=2.,reduction="none")
    loss=weighted(robust(error),weight)
    # Learn direction of air-to-voice motion over short and longer time spans.
    for k in (5,13):
        slope=error[:,:,k:]-error[:,:,:-k]
        live=mask[:,:,k:]*mask[:,:,:-k]
        loss=loss+.18*weighted(robust(slope),live*(weight[:,:,k:]+weight[:,:,:-k]))
    if augment:
        state=F.binary_cross_entropy_with_logits(states,lab[:,:3],reduction="none",
                     pos_weight=states.new_tensor([4.,4.,4.])[None,:,None])
        loss=loss+.32*weighted(state,factor*mask)+.055*weighted(change.abs(),mask)
        loss=loss+.10*weighted(torch.diff(change,dim=2).abs(),mask[:,:,1:])
    return loss


@torch.no_grad()
def measure(model,rows,air):
    # Recompute the ratios after the real overlap-add operation. No clipping
    # of errors and no inference from the training objective.
    groups={k:[] for k in ("all",*KINDS)}
    for r in rows:
        y,h,l,b,p=pair(r)
        c=x.context(y[:,None],h,air)
        result,_=x.rebalance(b[:,None],p,c,model)
        ref=x.ratios(a.spectrum(y[:,None]),h)
        w=x.ratios(a.spectrum(b[:,None]),p)
        new=x.ratios(a.spectrum(result),p)
        ok=(h>135)&(p>135)&((p-h).abs()<.07*h)&(c[:,8]>-.72)&(c[:,2]>.25)&(c[:,6]<.74)
        ok[:,:4]=ok[:,-4:]=False
        for i,k in enumerate(groups):
            m=ok if not i else ok&(l[:,i-1]>0)
            if not m.any():continue
            row=dict(id=r["id"],source=r["source"],n=int(m.sum()))
            for name,value in (("W",w),("X",new)):
                err=value-ref
                diff=err[:,:,7:]-err[:,:,:-7]
                mask=m[:,7:]&ok[:,:-7]
                row[name]=dict(air=float(err[:,:2].abs()[0,:,m[0]].mean()),
                  tilt=float(err[0,2,m[0]].abs().mean()),
                  motion=float(diff[0,:2,mask[0]].abs().mean()) if mask.any() else None,
                  steps=int(mask.sum()))
            groups[k].append(row)
    stats={}
    for k,rs in groups.items():
        rec=stats[k]=dict(clips=len(rs),sources=len(set(t["source"] for t in rs)),frames=sum(t["n"] for t in rs))
        for j in ("W","X"):
            rec[j]={}
            for metric in ("air","tilt","motion"):
                vals=[(t[j][metric],t[j]["steps"] if metric=="motion" else t["n"]) for t in rs if t[j][metric]!=None]
                rec[j][metric]=sum(v*n for v,n in vals)/sum(n for _,n in vals) if vals else None
    return dict(stats=stats,detail=groups)


def train():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    device="cuda" if torch.cuda.is_available() else "cpu"
    freeze()
    rows=read(BASE/"真人数据.json")
    sources={s:[r for r in rows if r["split"]==s] for s in ("train","dev","test")}
    air=old.load("cpu")
    d={k:prepare(sources[k],air,device) for k in ("train","dev")}
    model=x.Mixer().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.016)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,N,eta_min=.00016)
    report=dict(seed=SEED,params=sum(t.numel() for t in model.parameters()),epochs=[],
                code=digest(Path(x.__file__)),base=digest(SEAL),data=digest(BASE/"真人数据.json"))
    with torch.no_grad():report["initial"]=float(step(model,d["dev"],False))
    best=report["initial"]
    print("initial",best,flush=True)
    for epoch in range(1,N+1):
        model.train()
        for idx in torch.randperm(len(d["train"]),device=device).split(16):
            opt.zero_grad(set_to_none=True)
            loss=step(model,d["train"][idx],True)
            if not torch.isfinite(loss):raise FloatingPointError("非有限损失")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():val=float(step(model,d["dev"],False))
        report["epochs"].append(val)
        if val<best:
            best=val
            report.update(selected=epoch,dev_loss=val)
            torch.save({k:p.cpu() for k,p in model.state_dict().items()},PATH)
        if epoch%7==0:
            print(epoch,val,best,flush=True)
            thermal.pause_if_hot(block=True)
    require("selected" in report,"没有优于基础气声的验证轮次")
    model.cpu().load_state_dict(torch.load(PATH,weights_only=True,map_location="cpu"))
    report["sha256"]=digest(PATH)
    for split in ("dev","test"):
        report[split]=measure(model,sources[split],air)
        print(split,report[split]["stats"],flush=True)
    write(REPORT,report)


def load(device):
    r=read(REPORT)
    require(r["sha256"]==digest(PATH) and r["code"]==digest(Path(x.__file__)) and r["base"]==digest(SEAL),
            "自适应气声融合器已变化")
    with torch.random.fork_rng(devices=[]):
        m=x.Mixer()
    m.load_state_dict(torch.load(PATH,map_location="cpu",weights_only=True))
    return m.to(device).eval()


if __name__=="__main__":train()
