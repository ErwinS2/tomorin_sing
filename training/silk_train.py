"""Fresh 40 kHz RVC training. Only resume this experiment's own checkpoints."""
import math
import os
import random
import time
import warnings

import torch
from torch.nn import functional as F

from assets import ROOT, digest, verified
from cover import conditioner, silk
from train import require_features
from training import engine as e, thermal
from training.longrun import atomic
from training.retrain163 import FEATURES, INDEX, read
from training.spectral import multiresolution_loss
from training.window_history import WindowHistory

HOME = ROOT / "训练记录" / "架构04-去毛刺"
MODEL = HOME / "模型"
SEED, BATCH, EPOCHS = 2026, 3, 20
LR = 1e-4
CODE = ("training/silk_train.py","cover/silk.py","cover/harmonic.py","cover/conditions.py","cover/conditioner.py",
        "vendor/rvc/models.py","training/engine.py","training/window_history.py","training/spectral.py")


def objectives(aux,predicted,target,real,fake):
    """Match the moving harmonic envelope and its first two differences to the singer."""
    level,src,gains,hz,gate,conf,high,dynamics,periodicity = aux
    # Interpolate on a moving pitch grid. Avoid steps from rounding a partial to one bin.
    bins = hz[:,None]*torch.arange(1,9,device=hz.device)[None,:,None]*(e.FFT/e.SR)
    def partials(spectrum):
        power = spectrum.square()
        def sample(pos):
            i = pos.floor().long().clamp(0,e.FFT//2-1)
            return torch.lerp(power.gather(1,i),power.gather(1,i+1),(pos-i).clamp(0,1))
        return (sample(bins-1)+2*sample(bins)+sample(bins+1))*.25
    true,pred = partials(target),partials(predicted)
    def levels(wave):
        rms = (wave.reshape(len(hz),1,-1,400).square().mean(-1)+1e-9).sqrt()
        return ((20*torch.log10(rms)+48)/40).clamp(0,1)
    energy = levels(real)
    def pool(x,n):
        return F.avg_pool1d(x,n,1,n//2,count_include_pad=False)
    target_dyn = torch.cat((pool(energy,5),pool(energy,21)),dim=1)
    y = levels(fake)
    pred_dyn = torch.cat((pool(y,5),pool(y,21)),dim=1)
    def l1(x,ref,beta=.1):
        return F.smooth_l1_loss(x,ref,beta=beta,reduction="none")
    # The new phrase predictor participates directly in channel modulation.
    dynamics_loss = (l1(level,energy).mean()+l1(dynamics,target_dyn).mean()+
                     .65*l1(pred_dyn,target_dyn).mean()+
                     .4*l1(pred_dyn.diff(dim=-1),target_dyn.diff(dim=-1),.02).mean())
    def relative(power):
        p = power+.01
        return torch.log(p/p.mean(1,keepdim=True)+.002)
    a,b = relative(pred),relative(true)
    def avg(x,mask):
        return (x*mask).sum()/mask.expand_as(x).sum().clamp_min(1)
    valid = (energy>.1)*gate
    shape = avg(l1(a,b,1.),valid)
    # Avoid enforcing stationary spectra through a glide, a plosive or a voicing change.
    stable = valid*conf
    first = torch.minimum(stable[:,:,1:],stable[:,:,:-1])
    second = torch.minimum(first[:,:,1:],first[:,:,:-1])
    reliability = (true/(true.mean(1,keepdim=True)+.01)).sqrt().clamp(.1,1)
    def temporal(order,mask):
        weights = mask*reliability[:,:,order:]
        diff = l1(a.diff(n=order,dim=-1),b.diff(n=order,dim=-1),.25)
        return avg(diff*(1+.38*high[:,:,order:]),weights)
    d1,d2 = temporal(1,first),temporal(2,second)
    # Between-harmonic energy supervises the coherent/noise mixture.
    between = bins - .5*bins[:,:1]
    width = between.round().long().clamp(0,e.FFT//2)
    floor = target.gather(1,width).square().sum(1,keepdim=True)
    peaks = true.sum(1,keepdim=True)
    ratio = (peaks/(peaks+4*floor+.01)).clamp(0,1)
    noise_loss = avg(l1(periodicity,ratio),valid)
    reg = .025*src.square().mean()+.006*gains.square().mean()
    return shape,dynamics_loss,d1,d2,noise_loss,reg


def step(g,d,og,od,batch,window,mel_filter,history):
    wave,hz,phone,pitch,lengths,speaker,cond = batch
    spec = e._spectrum(wave,window)
    fake,ids,_,mask,latent = g(phone,lengths,pitch,hz,spec,lengths,speaker,
                                segment_selector=history.select,acoustic=cond)
    real = e._gather_segments(wave[:,None],ids*e.HOP,e.SEGMENT*e.HOP)
    ref = e._gather_segments(spec,ids,e.SEGMENT)
    predicted = e._spectrum(fake[:,0],window)
    shape,energy,d1,d2,noise,reg = objectives(g.dec.supervision,predicted,ref,real,fake)
    g.dec.supervision = None
    mel = 45*F.l1_loss((mel_filter@ref).clamp_min(1e-5).log(),
                       (mel_filter@predicted).clamp_min(1e-5).log())
    _,zp,mu,logs,_,logq = latent
    kl = ((logs-logq-.5+.5*(zp-mu).square()*torch.exp(-2*logs))*mask).sum()/mask.sum()
    scores_r,scores_f,_,_ = d(real,fake.detach())
    loss_d = sum((r-1).square().mean()+f.square().mean() for r,f in zip(scores_r,scores_f))
    e._update(od,d,loss_d)
    d.requires_grad_(False)
    try:
        _,scores,refs,fakes = d(real,fake)
        adv = sum((s-1).square().mean() for s in scores)
        feature = 2*sum(F.l1_loss(b,a.detach()) for rr,ff in zip(refs,fakes) for a,b in zip(rr,ff))
        spectral = multiresolution_loss(fake,real)
        loss_g = adv+feature+mel+kl+spectral+1.8*shape+2.5*energy+1.1*d1+.75*d2+.8*noise+reg
        e._update(og,g,loss_g)
    finally:
        d.requires_grad_(True)
    return torch.stack([loss_g,loss_d,mel,kl,spectral,shape,energy,d1,d2,noise]).detach()


def export(g,epoch,steps):
    weight = {k:v.detach().to(device="cpu",dtype=torch.float16)
              for k,v in g.state_dict().items() if not k.startswith("enc_q.")}
    if not all(torch.isfinite(t).all() for t in weight.values()):
        raise FloatingPointError("推理导出含非有限数值")
    path = MODEL / "voice.pth"
    e._save(path,dict(**conditioner.metadata(g),config=e.CONFIG,weight=weight,version="v2",
                      silk_version=silk.VERSION,factors=list(silk.FACTORS),f0=1,sr="40k",epoch=epoch,steps=steps))
    return digest(path)


def train():
    from librosa.filters import mel
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    require_features(FEATURES)
    files = sorted((FEATURES/"train").glob("*.npz"))
    signature = e._signature(files)
    if len(files)!=163 or signature!="59e84c98f2b52105e364e7c858426b762627ef8f1ff87fa34e4f64859dea8fcc":
        raise ValueError("163 段特征签名有变化")
    gen,disc = [verified(f"pretrained_v2/f0{p}40k.pth") for p in "GD"]
    cfg = dict(generator=digest(gen),discriminator=digest(disc),parent=None,version=silk.VERSION,factors=list(silk.FACTORS),
               seed=SEED,batch=BATCH,epochs=EPOCHS,lr=LR,clips=len(files),signature=signature,
               audit=digest(FEATURES/"audit.json"),index=digest(INDEX),code={k:digest(ROOT/k) for k in CODE})
    if cfg["index"]!=read(FEATURES.parent/"训练配置.json")["index"]:
        raise ValueError("训练索引校验失败")
    MODEL.mkdir(parents=True,exist_ok=True)
    config = HOME/"训练配置.json"
    if config.exists() and read(config)!=cfg:
        raise ValueError("训练条件已变化，请另建目录")
    atomic(config,cfg)
    state = MODEL/"resume.pt"
    key = digest(config)
    g = e.SynthesizerTrnMs768NSFsid(*e.CONFIG,is_half=False)
    d = e.MultiPeriodDiscriminatorV2()
    # Strict loading precedes installing any new modules. No singer checkpoint.
    e._load_base(g,gen)
    e._load_base(d,disc)
    conditioner.attach(g,"pitch")
    silk.attach(g)
    g.train().cuda()
    d.train().cuda()
    extension = list(g.dec.control.parameters())+list(g.enc_p.acoustic.parameters())
    ids = {id(p) for p in extension}
    core = [p for p in g.parameters() if id(p) not in ids]
    def adam(params):
        return torch.optim.AdamW(params,lr=LR,betas=(.8,.99),eps=1e-9,fused=True)
    og = adam([dict(params=core),dict(params=extension,lr=5*LR)])
    od = adam(d.parameters())
    history = WindowHistory(e.SEGMENT)
    start,steps,records = 0,0,[]
    if (HOME/"训练完成.json").exists():
        done = read(HOME/"训练完成.json")
        if (done["config_sha"]==key and digest(state)==done["checkpoint"]
                and digest(MODEL/"voice.pth")==done["weights"]):
            print("已完成并核对本次独立重训")
            return
        raise ValueError("已完成的训练记录与实际权重不一致")
    if state.is_file():
        saved = torch.load(state,map_location="cpu",weights_only=True,mmap=True)
        if saved["config_sha"]!=key or saved["steps"]!=saved["epoch"]*math.ceil(len(files)/BATCH):
            raise ValueError("断点配置或进度异常")
        g.load_state_dict(saved["g"])
        d.load_state_dict(saved["d"])
        og.load_state_dict(saved["og"])
        od.load_state_dict(saved["od"])
        history = WindowHistory(e.SEGMENT,saved["history"])
        start,steps,records = saved["epoch"],saved["steps"],saved["records"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        # Materialize mmap-backed tensors before replacing the next Windows checkpoint.
        history.rows = {k:v.copy() for k,v in history.rows.items()}
        del saved
    print(f"通用 RVC v2 G/D · 163 段 · {start}/{EPOCHS} 轮 · 新模块 {sum(p.numel() for p in extension):,} 参数",flush=True)
    window = torch.hann_window(e.FFT,device="cuda")
    mel_filter = torch.from_numpy(mel(sr=e.SR,n_fft=e.FFT,n_mels=125)).cuda()
    cache = e._ClipCache(320)
    thermal.pause_if_hot(block=True)
    for epoch in range(start+1,EPOCHS+1):
        t = time.time()
        order = files.copy()
        random.Random(SEED+epoch-1).shuffle(order)
        losses = []
        for opt in (og,od):
            for i,group in enumerate(opt.param_groups):
                group["lr"] = LR*(5 if i else 1)*(.999875**(epoch-1))
        for offset in range(0,len(order),BATCH):
            chunk = order[offset:offset+BATCH]
            batch = e._batch(chunk,"cuda",random.Random(SEED+steps),cache,history,conditioned=True)
            losses.append(step(g,d,og,od,batch,window,mel_filter,history))
            steps+=1
            if steps%18==0 or steps==1:
                print(f"第 {epoch} 轮 · 第 {steps} 步 · G {float(losses[-1][0]):.3f}",flush=True)
                thermal.pause_if_hot()
        means = torch.stack(losses).mean(0).cpu().tolist()
        metrics = dict(zip(("G","D","mel","kl","stft","harmonic","dynamics","d1","d2","periodicity"),means,strict=True))
        row = dict(epoch=epoch,steps=steps,seconds=round(time.time()-t,2),mean=metrics,
                   peak_mib=round(torch.cuda.max_memory_allocated()/2**20),coverage=history.summary())
        records.append(row)
        if row["coverage"]["draws"]!=epoch*len(files):
            raise ValueError("窗口记录不符")
        print(f"第 {epoch}/{EPOCHS} 轮 · {row['seconds']} 秒 · {row['peak_mib']} MiB ·",
              {k:round(v,4) for k,v in metrics.items()},flush=True)
        atomic(HOME/"进度.json",records)
        if epoch in (1,5,10,15,EPOCHS):
            e._save(state,dict(config_sha=key,epoch=epoch,steps=steps,history=history.state(),
                               rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),records=records,
                               g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict()))
            sha = export(g,epoch,steps)
            atomic(HOME/"最新断点.json",dict(config_sha=key,epoch=epoch,steps=steps,weights=sha))
            print("已保存断点",epoch,sha,flush=True)
    if steps!=EPOCHS*math.ceil(len(files)/BATCH):
        raise ValueError("训练轮数不足")
    result = dict(epoch=EPOCHS,steps=steps,config_sha=key,weights=export(g,EPOCHS,steps),
                  checkpoint=digest(state),index=cfg["index"],coverage=history.summary())
    atomic(HOME/"训练完成.json",result)
    print("训练完成",result,flush=True)


if __name__=="__main__":
    import msvcrt
    warnings.filterwarnings("ignore",category=FutureWarning,module=r"torch.nn.utils.weight_norm")
    HOME.mkdir(exist_ok=True,parents=True)
    with (HOME/"train.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train()
