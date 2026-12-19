"""Stage G. Independent training from verified generic RVC v2 40k G/D."""
import gc
import math
import os
import argparse
import time
import warnings
import torch
from assets import ROOT,digest,verified
from training.sources11 import BASE
from training import engine as e,performance_train as pt,thermal
from training import data11, loss11, resonance11 as teacher11
from cover import conditioner,silk
from cover.stage11 import Voice11, VERSION, FACTORS
from training.longrun import atomic
from training.retrain163 import read
from training.data11 import AttackSampler, summarize, SEED, BATCH, EPOCHS
LR=1.e-4
SAVE=(10,15,20,25,30)
CODE=["training/"+p+".py" for p in ("phase4_train","performance_train","attack_loss","engine",
      "silk_train","window_history","spectral","phrase_context")]+[
      "cover/"+p+".py" for p in ("air_source","performance","conditions","conditioner","silk",
      "silk_ab","harmonic","phrase_plan")]+["vendor/rvc/models.py"]


CODE.extend(["cover/stage06.py","cover/phase_source.py","cover/articulated.py",
             "training/stage06_train.py","training/stage06_loss.py","training/articulated_train.py",
             "training/attack_sampler.py","training/attack_coverage.py"])


def build(device):
    """Strictly load official RVC G & D before adding the untrained branches."""
    g=e.SynthesizerTrnMs768NSFsid(*pt.CONFIG,is_half=False)
    d=e.MultiPeriodDiscriminatorV2()
    e._load_base(g,verified("pretrained_v2/f0G40k.pth"))
    e._load_base(d,verified("pretrained_v2/f0D40k.pth"))
    conditioner.attach(g,"pitch")
    silk.attach(g)
    return Voice11(g).to(device),d.to(device)


def groups(model,lr):
    fast = [*model.style.parameters(),*model.phrase07.parameters(),*model.manner.parameters(),*model.phones.parameters(),*model.delivery.parameters(),*model.trunk.enc_p.acoustic.parameters(),*model.trunk.dec.control.parameters(),
            *model.planner.parameters(),*model.air.parameters()]
    ids={id(p) for p in fast}
    return [dict(params=[p for p in model.parameters() if id(p) not in ids],lr=lr),
            dict(params=fast,lr=5*lr)]


def export(model,path,epoch,steps,group):
    if min(epoch,steps)<1 or not hasattr(model.trunk,"enc_q"):
        raise ValueError("仅导出完成训练步骤的独立生成器")
    state={k:v.detach().to(device="cpu",dtype=torch.float16)
           for k,v in model.state_dict().items() if not k.startswith("trunk.enc_q.")}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("非有限参数，取消导出")
    e._save(path,dict(**conditioner.metadata(model.trunk),config=pt.CONFIG,weight=state,version="v2",
                      performance_version=pt.VERSION,stage11_version=VERSION,group=group,
                      factors=list(FACTORS),f0=1,sr="40k",epoch=epoch,steps=steps))


CODE.extend(["cover/stage07.py","cover/voiced_motion.py","training/train07.py",
             "training/loss07.py","training/data07.py","training/thermal.py"])


CODE.extend(["cover/stage11.py","training/loss11.py","training/data11.py","training/train11.py",
             "training/resonance11.py","training/register10.py","training/features10.py"])


def bundle(path,device,shared=None):
    from cover import voice
    row=torch.load(path,map_location="cpu",weights_only=True)
    if (row["stage11_version"]!=VERSION or row["config"]!=pt.CONFIG
            or row["performance_version"]!=pt.VERSION or row["factors"]!=list(FACTORS)
            or row["group"] not in ("real","mixed") or row["epoch"] not in SAVE
            or row["steps"]!=row["epoch"]*85 or conditioner.mode_from(row)!="pitch"
            or row["version"]!="v2" or row["f0"]!=1 or row["sr"]!="40k"
            or not all(torch.isfinite(p).all() for p in row["weight"].values())):
        raise ValueError("不是 G 版独立训练的候选模型")
    trunk=e.SynthesizerTrnMs768NSFsid(*pt.CONFIG,is_half=False)
    conditioner.attach(trunk,"pitch")
    silk.attach(trunk)
    del trunk.enc_q
    net=Voice11(trunk)
    net.load_state_dict(row["weight"],strict=True)
    trunk.remove_weight_norm()
    net=net.eval().requires_grad_(False).to(device)
    hubert=shared[0] if shared is not None else voice.load_hubert(device)
    return hubert,net,40000,voice.Retrieval(data11.INDEX)


def synthesize(*args,**kwargs):
    from cover.infer11 import synthesize as convert
    return convert(*args,**kwargs)


def configuration(data,group,bf16):
    return dict(parent=None,generator=digest(verified("pretrained_v2/f0G40k.pth")),
                discriminator=digest(verified("pretrained_v2/f0D40k.pth")),version=pt.VERSION,
                factors=list(FACTORS),stage11_version=VERSION,group=group,
                seed=SEED,batch=BATCH,epochs=EPOCHS,lr=LR,segment=pt.SEGMENT,tf32=True,
                bf16=bf16,teacher=digest(teacher11.BANK/"教师.json"),exports=list(SAVE),
                code={k:digest(ROOT/k) for k in CODE},**data11.configuration(data))


def train(group,smoke=False,bf16=True):
    from librosa.filters import mel
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    data=data11.Corpus(real_only=group=="real")
    teacher=teacher11.Targets()
    cfg=configuration(data,group,bf16)
    HOME=BASE/group
    MODEL=HOME/"模型"
    MODEL.mkdir(exist_ok=True,parents=True)
    config=HOME/"训练配置.json"
    if config.exists() and read(config)!=cfg:
        raise ValueError("配置发生变化，不能继续此实验")
    if not config.exists() and not smoke:
        atomic(config,cfg)
    state=MODEL/"resume.pt"
    key=None if smoke else digest(config)
    weights=MODEL/f"voice-{EPOCHS}.pth"
    done=HOME/"训练完成.json"
    if done.exists() and not smoke:
        saved=read(done)
        if (saved["config_sha"]!=key or saved["checkpoint"]!=digest(state)
                or digest(weights)!=saved["weights"]):
            raise ValueError("完成记录和实际模型不一致")
        print("核对通过",saved)
        return
    thermal.pause_if_hot(block=True)
    g,d=build("cuda")
    g.bf16=bf16
    assert len({id(p) for group in groups(g,LR) for p in group['params']})==len(list(g.parameters()))
    g.train()
    d.train()
    def adam(params):
        return torch.optim.AdamW(params,lr=LR,betas=(.8,.99),eps=1.e-9,fused=True)
    og,od=adam(groups(g,LR)),adam(d.parameters())
    history=AttackSampler(data)
    per_epoch=data.draws//BATCH
    assert per_epoch==85 and data.draws==255
    start,steps,records=0,0,[]
    if state.exists() and not smoke:
        saved=torch.load(state,map_location="cpu",weights_only=True)
        if (saved["config_sha"]!=key or saved["steps"]!=saved["epoch"]*per_epoch
                or not 1<=saved["epoch"]<=EPOCHS):
            raise ValueError("拒绝载入其他实验断点")
        for name,item in (("g",g),("d",d),("og",og),("od",od)):
            item.load_state_dict(saved[name])
        history=AttackSampler(data,saved["history"])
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
        order=data.order(epoch)
        check_time=0
        stats=[]
        for opt in (og,od):
            for i,param_group in enumerate(opt.param_groups):
                param_group["lr"]=LR*(5 if i else 1)*(.999875**(epoch-1))
        for offset in range(0,len(order),BATCH):
            paths=order[offset:offset+BATCH]
            batch=data.batch(paths,"cuda",window,history)
            batch=loss11.perturb(batch,paths,data,steps)
            info=(*teacher.batch(paths,batch),data.falsetto(paths,batch))
            row=loss11.step(g,d,og,od,batch,window,mel_filter,history,info,prior_step=steps%4==3)
            steps+=1
            stats.append(torch.stack(list(row.values())))
            # A large discriminator update can span several seconds on a laptop.
            # Sample between updates, independently of the progress log interval.
            if time.monotonic()-check_time>=2.:
                thermal.pause_if_hot(block=True)
                check_time=time.monotonic()
            if smoke or steps%17==0 or steps in (1,2):
                print(f"轮 {epoch} 步 {steps} G {float(row['loss_g']):.2f} 显存峰值 {torch.cuda.max_memory_allocated()//2**20} MiB",flush=True)
            if smoke and steps==4:
                print("双路径验证", {k:round(v.item(),5) for k,v in row.items()})
                return
        metrics=dict(zip(row,torch.stack(stats).mean(0).cpu().tolist(),strict=True))
        record=dict(epoch=epoch,steps=steps,seconds=round(time.monotonic()-before,2),mean=metrics,
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20),coverage=history.summary())
        if record["coverage"]["draws"]!=epoch*data.draws or not all(map(math.isfinite,metrics.values())):
            raise ValueError("训练覆盖或损失异常")
        records.append(record)
        atomic(HOME/"进度.json",records)
        print("完成",epoch,record["seconds"],{k:round(v,4) for k,v in metrics.items()},flush=True)
        e._save(state,dict(config_sha=key,epoch=epoch,steps=steps,history=history.state(),
                            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),records=records,
                            g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict()))
        if epoch in SAVE:
            path=MODEL/f"voice-{epoch}.pth"
            export(g,path,epoch,steps,group)
            atomic(HOME/f"候选{epoch}.json",dict(config_sha=key,epoch=epoch,steps=steps,weights=digest(path)))
            print("保存完成",epoch,flush=True)
    if steps!=EPOCHS*per_epoch:
        raise ValueError("步数不匹配")
    result=dict(epoch=EPOCHS,steps=steps,config_sha=key,weights=digest(weights),checkpoint=digest(state),
                index=cfg["index"],coverage=history.summary())
    result["events"]=summarize(history,history)["events"]
    if any(x["target_met"]!=x["total"] for x in result["events"].values()):
        raise ValueError("发声事件采样不完整")
    atomic(done,result)
    print("训练完成",result,flush=True)


if __name__=="__main__":
    import msvcrt
    warnings.filterwarnings("ignore",category=FutureWarning,module=r"torch.nn.utils.weight_norm")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=("mixed","real"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--fp32",action="store_true")
    args=p.parse_args()
    HOME=BASE/args.group
    HOME.mkdir(exist_ok=True,parents=True)
    with (HOME/"train.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train(args.group,args.smoke,not args.fp32)
