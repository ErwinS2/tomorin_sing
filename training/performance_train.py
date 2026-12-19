"""Stage 2/3 training components. The executable entry point only runs preflight."""
from dataclasses import dataclass
import json
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from assets import ROOT,digest,verified
from cover import conditioner,silk,voice
from cover.conditions import acoustic_features
from cover.performance import Performance,SEGMENT,VERSION,FACTORS,gather,pool
from training import engine as e,silk_train as previous
from training.longrun import atomic
from training.phrase_context import PhraseContext
from training.retrain163 import FEATURES
from training.spectral import multiresolution_loss
from training.window_history import WindowHistory

BASE = ROOT/"训练记录"/"架构05-声源与乐句"
CONFIG = [e.CONFIG[0],SEGMENT,*e.CONFIG[2:]]
FROZEN = "59e84c98f2b52105e364e7c858426b762627ef8f1ff87fa34e4f64859dea8fcc"


def build(device):
    """Strictly load official RVC G & D before adding the untrained branches."""
    g=e.SynthesizerTrnMs768NSFsid(*CONFIG,is_half=False)
    d=e.MultiPeriodDiscriminatorV2()
    e._load_base(g,verified("pretrained_v2/f0G40k.pth"))
    e._load_base(d,verified("pretrained_v2/f0D40k.pth"))
    conditioner.attach(g,"pitch")
    silk.attach(g)
    return Performance(g).to(device),d.to(device)


def groups(model,lr):
    fast = [*model.trunk.enc_p.acoustic.parameters(),*model.trunk.dec.control.parameters(),
            *model.planner.parameters(),*model.air.parameters()]
    ids={id(p) for p in fast}
    return [dict(params=[p for p in model.parameters() if id(p) not in ids],lr=lr),
            dict(params=fast,lr=5*lr)]


def export(model,path,epoch,steps):
    if min(epoch,steps)<1 or not hasattr(model.trunk,"enc_q"):
        raise ValueError("仅导出完成训练步骤的独立生成器")
    state={k:v.detach().to(device="cpu",dtype=torch.float16)
           for k,v in model.state_dict().items() if not k.startswith("trunk.enc_q.")}
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise FloatingPointError("非有限参数，取消导出")
    e._save(path,dict(**conditioner.metadata(model.trunk),config=CONFIG,weight=state,version="v2",
                      performance_version=VERSION,factors=list(FACTORS),f0=1,sr="40k",epoch=epoch,steps=steps))


@dataclass
class Batch:
    wave: torch.Tensor
    hz: torch.Tensor
    phone: torch.Tensor
    pitch: torch.Tensor
    lengths: torch.Tensor
    speaker: torch.Tensor
    acoustic: torch.Tensor
    cues: torch.Tensor
    marks: torch.Tensor
    spec: torch.Tensor


class Corpus:
    """Only approved pre-existing T recordings may supply timbre, index or loss targets."""
    def __init__(self,*,cache=True):
        self.context=PhraseContext(cache=cache)
        self.files=sorted((FEATURES/"train").glob("*.npz"))
        if len(self.files)!=163 or e._signature(self.files)!=FROZEN:
            raise ValueError("基准训练素材变化")
        notes=ROOT/"训练素材"/"发声分类"/"分类结果.json"
        self.rows={}
        for r in json.loads(notes.read_text(encoding="utf8")):
            if r["group"]!="train":continue
            p=ROOT/r["path"]
            if (p not in self.files or p in self.rows or not r["id"].startswith("T")
                    or r["duplicate_of"] or r["status"]!="已入训" or digest(p)!=r["sha256"]):
                raise ValueError("身份或标注与基准数据不一致")
            self.rows[p]=r
        if set(self.files)!=self.rows.keys() or len({r["id"] for r in self.rows.values()})!=163:
            raise ValueError("标注覆盖不完整")
        self.label_sha=digest(notes)
        self.clips=e._ClipCache(320)

    def example(self,p):
        if p not in self.rows:raise ValueError("拒绝将候选或来源未知的音色作重建标签")
        cue=self.context.get(p)
        wave,hz,phone=self.clips.get(p)
        n=len(hz)
        marks=np.zeros((n,2),dtype="f")
        # Inhalation, frication and mere intensity changes are not labelled as pitched air.
        for spot in self.rows[p]["spots"]:
            t=spot["label"]
            if t not in ("带音高气声","气实转换"):continue
            i,j=round(100*spot["start"]),round(100*spot["end"])
            if not 0<=i<j<=n:raise ValueError("听评时标越界")
            marks[i:j,int(t=="气实转换")]=1.
        marks[hz<=0]=0.
        return wave,hz,phone,acoustic_features(wave,e.SR,hz),cue,marks

    def batch(self,paths,device,window,history):
        # Pad only after calculating features. Avoid the old shortest-clip crop.
        if not paths or history.size!=SEGMENT:raise ValueError("缺少训练片段或窗口长度不符")
        history.start_batch()
        examples=[]
        for p in paths:
            sample=self.example(p)
            n=len(sample[1])
            history.register(p,n,0,n)
            examples.append(sample)
        def stack(arrays):
            return pad_sequence([torch.tensor(a) for a in arrays],batch_first=True).to(device)
        wave,hz,phone,acoustic,cues,marks=[stack(group) for group in zip(*examples)]
        sizes=[len(row[1]) for row in examples]
        lengths=torch.tensor(sizes,device=device)
        pitch=torch.from_numpy(voice.quantize(hz.cpu().numpy())).to(device)
        # Compute per-clip boundary spectra rather than taking a reflection from padding.
        per_clip=[e._spectrum(wave[j:j+1,:n*e.HOP],window)[0].T for j,n in enumerate(sizes)]
        spec=pad_sequence(per_clip,batch_first=True).transpose(1,2)
        return Batch(wave,hz,phone,pitch,lengths,torch.zeros_like(lengths),acoustic,cues,marks,spec)


def masked_mean(x,mask):
    return (x*mask).sum()/mask.expand_as(x).sum().clamp_min(1)


def ratio(spec,hz):
    """Inter-harmonic fraction, using the 2nd to 8th partials to avoid the DC floor."""
    z=hz[:,None,:]*torch.arange(2,9,device=hz.device)[None,:,None]
    def power(x):
        pos=x*(e.FFT/e.SR)
        i=pos.floor().long().clamp(0,e.FFT//2-1)
        return torch.lerp(spec.gather(1,i).square(),spec.gather(1,i+1).square(),
                          (pos-i).clamp(0,1)).sum(1,keepdim=True)
    tone=power(z)
    gaps=power(z-.5*hz[:,None])
    return (4*gaps/(tone+4*gaps+.02)).clamp(0,1)


def state_loss(b,path,starts,fake_spec):
    """Whole-clip state supervision plus a trainable waveform noise target on the crop."""
    hz=b.hz
    valid=(torch.arange(hz.size(1),device=hz.device)[None,:]<b.lengths[:,None])[:,None].float()
    voiced=(hz>0).float()[:,None]*valid
    # No unverified labels or reference energy is supplied as input to the planner.
    rms=(b.wave.reshape(len(hz),1,-1,e.HOP).square().mean(-1)+1e-9).sqrt()
    db=20*torch.log10(rms)
    active=((db+52)/26).clamp(0,1)
    weight=voiced*(.2+.8*active)
    air_hint,transition=b.marks.transpose(1,2).split(1,dim=1)
    coverage=pool(voiced,7)/pool(valid,7).clamp_min(1e-6)
    breath=ratio(b.spec,hz)
    target_air=(.035+.65*breath+.24*air_hint).clamp(.02,.88)
    target_period=(.22+.55*coverage+.20*(1.-breath)).clamp(.02,.985)
    energy=((db+48)/40).clamp(0,1)
    def envelope(x,width):
        support=pool(valid,width)
        return pool(x*weight,width)/pool(weight,width).maximum(.05*support).clamp_min(1e-6)
    force=.55*envelope(energy,9)+.45*envelope(energy,61)
    period,air,effort=path.state.split(1,dim=1)
    def loss(x,y,mask):
        return masked_mean(F.smooth_l1_loss(x,y,reduction="none",beta=.10),mask)
    paired=weight[:,:,1:]*weight[:,:,:-1]
    d=lambda x:x.diff(dim=-1)
    continuity=loss(d(air),d(target_air),paired*(1.+transition[:,:,1:]))
    continuity=continuity+loss(d(period),d(target_period),paired)
    voiced_loss=loss(period,target_period,weight)
    air_loss=loss(air,target_air,weight*(1.+air_hint))+continuity*.5
    # Match long-term changes as well as the short-window level and release.
    effort_loss=loss(effort,force,weight*(1.+path.cues[:,:,2][:,None]))
    effort_loss=effort_loss+loss(envelope(effort,51),envelope(force,51),weight)
    actual=ratio(fake_spec,gather(hz[:,None],starts,SEGMENT)[:,0])
    gap_loss=loss(actual,gather(breath,starts,SEGMENT),gather(weight*coverage,starts,SEGMENT))
    return voiced_loss,air_loss,effort_loss,gap_loss


def forward_pass(g,b,history,window,mel_filter,*,articulation=None):
    fake,starts,mask,(zp,mu,logs,lq),aux,path=g(
        b.phone,b.lengths,b.pitch,b.hz,b.spec,b.speaker,b.acoustic,b.cues,history.select)
    real=gather(b.wave[:,None],starts*e.HOP,SEGMENT*e.HOP)
    ref=gather(b.spec,starts,SEGMENT)
    predicted=e._spectrum(fake[:,0],window)
    shape,dynamics,d1,d2,noise,reg=previous.objectives(aux,predicted,ref,real,fake)
    voiced,air,effort,gaps=state_loss(b,path,starts,predicted)
    mel=45*F.l1_loss((mel_filter@ref).clamp_min(1e-5).log(),
                     (mel_filter@predicted).clamp_min(1e-5).log())
    kl=((logs-lq-.5+.5*(zp-mu).square()*torch.exp(-2*logs))*mask).sum()/mask.sum()
    spectral=multiresolution_loss(fake,real)
    loss=(mel+kl+spectral+1.8*shape+2.5*dynamics+1.1*d1+.75*d2+.8*noise+reg
          +voiced+1.2*air+1.5*effort+.6*gaps)
    metrics=dict(mel=mel,kl=kl,spectral=spectral,shape=shape,dynamics=dynamics,
                 delta=d1,delta2=d2,noise=noise,voiced=voiced,air=air,effort=effort,gaps=gaps)
    if articulation is not None:
        attack,slope,burst,region=articulation(fake,real,aux[3])
        loss=loss+2.2*attack+1.4*slope+1.6*burst
        metrics.update(attack=attack,slope=slope,burst=burst,region=region)
    return real,fake,loss,{k:v.detach() for k,v in metrics.items()}


def step(g,d,og,od,batch,window,mel_filter,history,*,articulation=None):
    """Joint training step. Never invoked by preflight()."""
    real,fake,reconstruction,metrics=forward_pass(g,batch,history,window,mel_filter,
                                                  articulation=articulation)
    scores_r,scores_f,_,_=d(real,fake.detach())
    loss_d=sum((r-1).square().mean()+f.square().mean() for r,f in zip(scores_r,scores_f))
    e._update(od,d,loss_d)
    d.requires_grad_(False)
    try:
        _,scores,refs,fakes=d(real,fake)
        adv=sum((s-1).square().mean() for s in scores)
        feature=2*sum(F.l1_loss(y,x.detach()) for rr,ff in zip(refs,fakes) for x,y in zip(rr,ff))
        loss_g=adv+feature+reconstruction
        e._update(og,g,loss_g)
    finally:
        d.requires_grad_(True)
    return dict(metrics,loss_g=loss_g.detach(),loss_d=loss_d.detach())


def preflight():
    """Check full-size official networks and real variable-length examples with zero updates."""
    from librosa.filters import mel
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    data=Corpus()
    marks=np.zeros(2,dtype=np.int64)
    for p in data.files:
        sample=data.example(p)
        marks+=sample[-1].sum(0).astype(np.int64)
    print(data.context.summary(),flush=True)
    g,d=build("cpu")
    sizes=[sum(p.numel() for p in model.parameters()) for model in (g,d)]
    del d
    unique=[id(p) for group in groups(g,1e-4) for p in group["params"]]
    if len(unique)!=len(set(unique)) or set(unique)!={id(p) for p in g.parameters()}:
        raise RuntimeError("优化器参数组重复或遗漏")
    g.requires_grad_(False)
    heads=dict(air=g.air,state=g.planner.state,banks=g.planner.banks,
               arc=g.planner.arc,control=g.trunk.dec.control)
    g.planner.requires_grad_(True)
    g.air.requires_grad_(True)
    g.trunk.dec.control.requires_grad_(True)
    history=WindowHistory(SEGMENT)
    window=torch.hann_window(e.FFT)
    mel_filter=torch.from_numpy(mel(sr=e.SR,n_fft=e.FFT,n_mels=125))
    chosen=[p for p,r in data.rows.items() if r["id"] in ("T039","T059")]
    batch=data.batch(chosen,"cpu",window,history)
    print("窗口与样本帧数",SEGMENT,batch.lengths.tolist(),flush=True)
    real,fake,loss,metrics=forward_pass(g,batch,history,window,mel_filter)
    if (fake.shape!=real.shape or not torch.isfinite(fake).all() or
            not torch.isfinite(loss) or not all(torch.isfinite(t) for t in metrics.values())):
        raise FloatingPointError("预检波形或损失异常")
    loss.backward()
    grads={}
    for name,head in heads.items():
        tensors=[p.grad for p in head.parameters() if p.grad is not None]
        norm=sum(float(t.double().square().sum()) for t in tensors)**.5
        if not np.isfinite(norm) or norm<=0:
            raise FloatingPointError(f"预检梯度异常 {name}")
        grads[name]=norm
    report=dict(version=VERSION,factors=list(FACTORS),seed=2026,updates=0,
                clips=len(data.files),signature=FROZEN,labels=data.label_sha,
                voiced_hint_frames=marks.tolist(),context=data.context.summary(),
                parameters_G_D=sizes,segment=SEGMENT,shape=list(fake.shape),
                batch=[data.rows[p]["id"] for p in chosen],frames=batch.lengths.tolist(),
                losses={k:float(v) for k,v in metrics.items()},grad_norm=grads,
                parents={key:digest(verified(f"pretrained_v2/f0{key}40k.pth")) for key in "GD"})
    atomic(BASE/"结构预检.json",report)
    print("通过，权重更新 0 次",grads)


if __name__=="__main__":
    preflight()
