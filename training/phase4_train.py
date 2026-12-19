"""Stage 4. Independent singer training with context, acoustic and attack supervision."""
import gc
import math
import os
import random
import time
import warnings
import torch
from assets import ROOT,digest,verified
from train import require_features
from training import engine as e,performance_train as pt,thermal
from training.attack_loss import articulation
from training.longrun import atomic
from training.retrain163 import FEATURES,INDEX,read
from training.window_history import WindowHistory

HOME=pt.BASE/"独立重训"
MODEL=HOME/"模型"
SEED,LR,EPOCHS,BATCH=2026,1.e-4,20,3
CODE=["training/"+p+".py" for p in ("phase4_train","performance_train","attack_loss","engine",
      "silk_train","window_history","spectral","phrase_context")]+[
      "cover/"+p+".py" for p in ("air_source","performance","conditions","conditioner","silk",
      "silk_ab","harmonic","phrase_plan")]+["vendor/rvc/models.py"]


def configuration(data):
    require_features(FEATURES)
    if digest(INDEX)!=read(FEATURES.parent/"训练配置.json")["index"]:
        raise ValueError("原训练索引变化")
    for p in data.files:
        data.context.get(p)
    return dict(parent=None,generator=digest(verified("pretrained_v2/f0G40k.pth")),
                discriminator=digest(verified("pretrained_v2/f0D40k.pth")),version=pt.VERSION,
                factors=[*pt.FACTORS,"attack_spectrum","attack_slope","excess_burst"],
                seed=SEED,batch=BATCH,epochs=EPOCHS,lr=LR,segment=pt.SEGMENT,clips=len(data.files),
                signature=pt.FROZEN,index=digest(INDEX),labels=data.label_sha,tf32=True,
                context=data.context.summary(),audit=digest(FEATURES/"audit.json"),
                code={k:digest(ROOT/k) for k in CODE})


def train():
    from librosa.filters import mel
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    data=pt.Corpus()
    cfg=configuration(data)
    MODEL.mkdir(exist_ok=True,parents=True)
    config=HOME/"训练配置.json"
    if config.exists() and read(config)!=cfg:
        raise ValueError("配置发生变化，不能继续此实验")
    if not config.exists():
        atomic(config,cfg)
    state=MODEL/"resume.pt"
    key=digest(config)
    weights=MODEL/"voice.pth"
    done=HOME/"训练完成.json"
    if done.exists():
        saved=read(done)
        if (saved["config_sha"]!=key or saved["checkpoint"]!=digest(state)
                or digest(weights)!=saved["weights"]):
            raise ValueError("完成记录和实际模型不一致")
        print("核对通过",saved)
        return
    thermal.pause_if_hot(block=True)
    g,d=pt.build("cuda")
    g.train()
    d.train()
    def adam(params):
        return torch.optim.AdamW(params,lr=LR,betas=(.8,.99),eps=1.e-9,fused=True)
    og,od=adam(pt.groups(g,LR)),adam(d.parameters())
    history=WindowHistory(pt.SEGMENT)
    files=data.files
    per_epoch=math.ceil(len(files)/BATCH)
    start,steps,records=0,0,[]
    if state.exists():
        saved=torch.load(state,map_location="cpu",weights_only=True)
        if (saved["config_sha"]!=key or saved["steps"]!=saved["epoch"]*per_epoch
                or not 1<=saved["epoch"]<=EPOCHS):
            raise ValueError("拒绝载入其他实验断点")
        for name,item in (("g",g),("d",d),("og",og),("od",od)):
            item.load_state_dict(saved[name])
        history=WindowHistory(pt.SEGMENT,saved["history"])
        start,steps,records=saved["epoch"],saved["steps"],saved["records"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        gc.collect()
    print("通用底模独立重训",start,"/",EPOCHS,cfg["context"],flush=True)
    window=torch.hann_window(e.FFT,device="cuda")
    mel_filter=torch.from_numpy(mel(sr=e.SR,n_fft=e.FFT,n_mels=125)).cuda()
    for epoch in range(start+1,EPOCHS+1):
        before=time.monotonic()
        order=files.copy()
        random.Random(SEED+epoch-1).shuffle(order)
        stats=[]
        for opt in (og,od):
            for i,group in enumerate(opt.param_groups):
                group["lr"]=LR*(5 if i else 1)*(.999875**(epoch-1))
        for offset in range(0,len(order),BATCH):
            batch=data.batch(order[offset:offset+BATCH],"cuda",window,history)
            row=pt.step(g,d,og,od,batch,window,mel_filter,history,articulation=articulation)
            steps+=1
            stats.append(torch.stack(list(row.values())))
            if steps%15==0 or steps in (1,2):
                thermal.pause_if_hot()
                print(f"轮 {epoch} 步 {steps} G {float(row['loss_g']):.2f} 显存峰值 {torch.cuda.max_memory_allocated()//2**20} MiB",flush=True)
        metrics=dict(zip(row,torch.stack(stats).mean(0).cpu().tolist(),strict=True))
        record=dict(epoch=epoch,steps=steps,seconds=round(time.monotonic()-before,2),mean=metrics,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20),coverage=history.summary())
        if record["coverage"]["draws"]!=epoch*len(files) or not all(map(math.isfinite,metrics.values())):
            raise ValueError("训练覆盖或损失异常")
        records.append(record)
        atomic(HOME/"进度.json",records)
        print("完成",epoch,record["seconds"],{k:round(v,4) for k,v in metrics.items()},flush=True)
        if epoch in (1,5,10,15,EPOCHS):
            e._save(state,dict(config_sha=key,epoch=epoch,steps=steps,history=history.state(),
                               rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),records=records,
                               g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict()))
            pt.export(g,weights,epoch,steps)
            atomic(HOME/"最新断点.json",dict(config_sha=key,epoch=epoch,steps=steps,weights=digest(weights)))
            print("保存完成",epoch,flush=True)
    if steps!=EPOCHS*per_epoch:
        raise ValueError("步数不匹配")
    pt.export(g,weights,EPOCHS,steps)
    result=dict(epoch=EPOCHS,steps=steps,config_sha=key,weights=digest(weights),checkpoint=digest(state),
                index=cfg["index"],coverage=history.summary())
    atomic(done,result)
    print("训练完成",result,flush=True)


if __name__=="__main__":
    import msvcrt
    warnings.filterwarnings("ignore",category=FutureWarning,module=r"torch.nn.utils.weight_norm")
    HOME.mkdir(exist_ok=True,parents=True)
    with (HOME/"train.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train()
