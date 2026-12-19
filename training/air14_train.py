"""Train only W's air controller and spectral decoder. Independent of G checkpoint updates."""
from pathlib import Path
import json,random
import soundfile as sf
import numpy as np
import torch
from torch.nn import functional as F
from assets import ROOT,digest
from cover import air14 as net,audio
from training import selected11,thermal
from training.sources07 import read,write

BASE=ROOT/"训练记录/架构14"
POOL=ROOT/"训练素材/持续寻声/发声专项"
PLAN=ROOT/"训练记录/数据集10/特征/plan.json"
LABELS=("换气","带音高气声","气实转换")
DEV={"BV118CozcE75","BV1Gu4y1c7Vz"}
NEW={"Z02","Z09","Z10","Z11","Z12"}
TEST={"Z01","Z13","Z14","Z15"}
SEED=1417


def corpus():
    if digest(PLAN)!="6ffd8d546206fd78ac19137db556f450927090bcbf8c68582d4bc330b8956329":
        raise ValueError("原训练清单已变")
    for r in read(PLAN):
        if r["kind"]!="real":continue
        src=ROOT/r["file"]
        if digest(src)!=r["sha256"]:raise ValueError(src)
        y,sr=sf.read(src,dtype="float32")
        with np.load(PLAN.parent/"train"/r["clip"]) as f: hz=f["f0"]
        if sr!=40000 or len(y)!=400*len(hz):raise ValueError(src)
        yield r["id"],r["title"],r["bvid"],src,y,hz,r["spots"],"dev" if r["bvid"] in DEV else "train"
    mapping={"吸":0,"轻":1,"气转实":2,"实转气":2}
    for r in read(POOL/"有效区间.json")["片段"]:
        key=r["编号"]
        if key not in NEW|TEST:continue
        folder=POOL/r["批次"]
        src=next(folder.glob(key+"-*.wav"))
        with np.load(folder/"帧数据"/(digest(src)+".npz")) as f:hz=f["f0"]
        y,sr=sf.read(src,dtype="float32",always_2d=True)
        y=audio.fit(audio.resample(y.mean(1),sr,40000),len(hz)*400)
        spots=[dict(start=a,end=b,label=LABELS[mapping[x["标记"]]]) for x in r["标签"]
            if x["标记"] in mapping for a,b in x["有效区间"]]
        yield key,r["曲名"],r["链接"].split("/")[-2],src,y,hz,spots,"train" if key in NEW else "test"


def prepare(device):
    rows=[]
    data={k:[] for k in ("train","dev","test")}
    for key,title,bv,src,wave,hz,spots,split in corpus():
        n=len(hz)
        y=torch.as_tensor(wave,device=device)[None,None]
        h=torch.as_tensor(np.nan_to_num(hz).astype("f"),device=device)[None]
        x,target,level=net.controls(y,h,teacher=True)
        active=level>level.quantile(.95)-35.
        labels=torch.zeros(1,3,n,device=device)
        for s in spots:
            if s["label"] in LABELS:labels[:,LABELS.index(s["label"]),round(s["start"]*100):round(s["end"]*100)]=1
        labels[:,0]*=(h<85)
        labels[:,1]*=(h>75)
        labels*=active
        mask=active.float()
        # On noisy live supplements supervise the state only, not the filter colour.
        clean=mask*(0. if key in NEW else 1.)
        data[split].append(torch.cat((x,target,labels,mask,clean),1)[0])
        rows.append(dict(id=key,title=title,source=bv,path=src.relative_to(ROOT).as_posix(),sha=digest(src),
            split=split,seconds=n/100,labels={l:float(labels[0,k].sum())/100 for k,l in enumerate(LABELS)}))
    sources=[set(r["source"] for r in rows if r["split"]==k) for k in data]
    if sum(map(len,sources))!=len(set.union(*sources)) or len(rows)!=183:
        raise ValueError("来源分组错误")
    for k,parts in data.items():
        n=max(t.shape[-1] for t in parts)
        data[k]=torch.stack([F.pad(t,(0,n-t.shape[-1])) for t in parts])
        group=[r for r in rows if r["split"]==k]
        print(k,len(parts),round(sum(r["seconds"] for r in group),2),
             [round(sum(r["labels"][l] for r in group),2) for l in LABELS],flush=True)
    write(BASE/"素材.json",rows)
    return data


def batch(model,data,train):
    x,target,label,active,clean=data.split([net.CONTROL,len(net.KNOTS),3,1,1],dim=1)
    if train:
        x=x.clone()
        x[:,9:]+=.055*torch.randn_like(x[:,9:])
        x[:,7]+=torch.randn_like(x[:,7:8])[:,0,:1]*.29*x[:,0]
    states,pred=model(x)
    weight=states.new_tensor([5.,6.,7.])[None,:,None]
    loss=F.binary_cross_entropy_with_logits(states,label,pos_weight=weight,reduction="none")
    prob_loss=(loss*active).sum()/(3.*active.sum()).clamp_min(1.)
    selected=label.amax(1,keepdim=True)
    focus=clean*(.15+1.2*(1.-x[:,:1])+2.5*selected)
    def mean(v,w):
        return (v.mean(1,keepdim=True)*w).sum()/w.sum().clamp_min(1.)
    err=mean(F.smooth_l1_loss(pred,target,reduction="none",beta=3.),focus)
    slope=mean(torch.diff(pred,dim=2).abs(),focus[:,:,1:]*clean[:,:,:-1])
    loss=prob_loss+.085*err+.006*slope
    if train:return loss
    area=[]
    for k in range(3):
        a=active[:,0].bool()
        ranked=label[:,k][a][states[:,k][a].argsort(descending=True)]
        precision=ranked.cumsum(0)/torch.arange(1,len(ranked)+1,device=ranked.device)
        area.append(float((ranked*precision).sum()/ranked.sum().clamp_min(1.)))
    return dict(loss=float(loss),envelope_mae_db=float(mean((pred-target).abs(),focus)),
                average_precision=dict(zip(LABELS,area)))


def train():
    BASE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32=False
    d=prepare(device)
    model=net.Decoder().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.0018)
    curve=torch.optim.lr_scheduler.CosineAnnealingLR(optim,36,eta_min=.00012)
    report=dict(seed=SEED,params=sum(p.numel() for p in model.parameters()),epochs=[],
                manifest=digest(BASE/"素材.json"),base=selected11.resolve()[2],model=digest(Path(net.__file__)))
    best=float("inf")
    with torch.no_grad():report["initial"]=batch(model,d["dev"],False)
    for epoch in range(1,37):
        model.train()
        for ids in torch.randperm(len(d["train"]),device=device).split(14):
            optim.zero_grad(set_to_none=True)
            loss=batch(model,d["train"][ids],True)
            if not torch.isfinite(loss):raise FloatingPointError("训练出现非有限值")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optim.step()
        curve.step()
        model.eval()
        with torch.no_grad():dev=batch(model,d["dev"],False)
        report["epochs"].append(dev)
        if dev["loss"]<best:
            best=dev["loss"]
            report["selected"]=epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},BASE/"air.pt")
        if epoch%6==0 or epoch==1:
            print(epoch,dev,flush=True)
            thermal.pause_if_hot(block=True)
    model.load_state_dict(torch.load(BASE/"air.pt",map_location=device,weights_only=True))
    report["sha256"]=digest(BASE/"air.pt")
    with torch.no_grad():report["test"]=batch(model,d["test"],False)
    print("selected",report["selected"],report["test"],flush=True)
    write(BASE/"训练.json",report)


def load(device):
    meta=read(BASE/"训练.json")
    if meta["sha256"]!=digest(BASE/"air.pt") or meta["model"]!=digest(Path(net.__file__)):
        raise ValueError("气流权重或代码变化")
    with torch.random.fork_rng(devices=[]):
        model=net.Decoder()
    model.load_state_dict(torch.load(BASE/"air.pt",weights_only=True,map_location="cpu"))
    return model.to(device).eval()


if __name__=="__main__":train()
