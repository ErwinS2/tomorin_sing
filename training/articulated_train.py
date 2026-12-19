"""Phase 06 experimental train path. Running the module only checks gradients on CPU."""
import torch
from torch.nn import functional as F
from assets import ROOT,digest,verified
from cover import conditioner,silk
from cover.performance import gather,SEGMENT
from cover.articulated import ArticulatedVoice,Switches,details,stft5,envelope
from training import performance_train as pt,engine as e
from training.attack_sampler import AttackSampler
from training.attack_loss import articulation
from training.longrun import atomic
from training.verify_ballads import require

HOME=ROOT/"训练记录"/"架构06-咬字与声源"


def build(device):
    """Install the branches after strict initialization of the two general networks."""
    core=e.SynthesizerTrnMs768NSFsid(*pt.CONFIG,is_half=False)
    disc=e.MultiPeriodDiscriminatorV2()
    e._load_base(core,verified("pretrained_v2/f0G40k.pth"))
    e._load_base(disc,verified("pretrained_v2/f0D40k.pth"))
    conditioner.attach(core,"pitch")
    silk.attach(core)
    return ArticulatedVoice(core).to(device),disc.to(device)


def parameter_groups(net,lr):
    fast=[*net.trunk.enc_p.acoustic.parameters(),*net.trunk.dec.control.parameters(),
          *net.planner.parameters(),*net.air.parameters(),*net.phones.parameters()]
    ids={id(p) for p in fast}
    return [dict(params=[p for p in net.parameters() if id(p) not in ids],lr=lr),
            dict(params=fast,lr=5*lr)]


def condition(b):
    # Compute controls before padding, especially at ends of shorter samples.
    cues=[]
    for i,n in enumerate(b.lengths.tolist()):
        x=details(b.wave[i:i+1,:n*e.HOP],b.hz[i:i+1,:n])
        cues.append(F.pad(x,(0,2*(b.hz.shape[1]-n))))
    return torch.cat(cues)


def compare_paths(real,post,prior,detail):
    """Supervise each branch against the target; compare envelopes, never noise phases."""
    v,active,_,_,onset,edge,_=detail[:,:7].split(1,dim=1)
    def describe(y):
        bands,levels,_=envelope(stft5(y),v)
        return torch.cat((bands,levels),1).clamp(-54,8)/20.
    truth=describe(real.detach())
    reconstruction=describe(post)
    voiced=v*active*(1.-.75*edge)
    weight=active*(1.+onset+edge)
    def err(a,b,w):
        return pt.masked_mean(F.smooth_l1_loss(a,b,beta=.12,reduction="none"),w)
    # Stable vowel envelope and adjacent onset structure are both supervised.
    formant=err(reconstruction[:,:4],truth[:,:4],voiced)
    fit=err(reconstruction,truth,weight)
    prior_fit=fit.new_zeros(())
    timing=prior_fit
    if prior is not None:
        est=describe(prior)
        prior_fit=err(est,truth,weight)+.35*err(est,reconstruction.detach(),weight)
        slope=est.diff(dim=2)
        timing=err(slope,truth.diff(dim=2),weight[:,:,1:])
        timing=timing+.35*err(slope,reconstruction.detach().diff(dim=2),weight[:,:,1:])
    return dict(formant=formant,attack_envelope=fit,prior_fit=prior_fit,prior_timing=timing)


def forward_pass(net,b,history,window,mel_filter,switch=Switches(),consistency=True):
    detail=condition(b)
    primary,prior,curves=net(b.phone,b.lengths,b.pitch,b.hz,b.spec,b.speaker,b.acoustic,b.cues,
                             history.select,detail=detail,switch=switch,consistency=consistency)
    # Pass the actual sampled tuple into the existing losses. No second crop or draw.
    real,fake,base,metrics=pt.forward_pass(lambda *_:primary,b,history,window,mel_filter,
                                         articulation=articulation)
    fine=gather(detail,primary[1]*2,2*SEGMENT)
    terms=compare_paths(real,fake,prior,fine)
    total=(base+1.2*terms["formant"]+terms["attack_envelope"]+1.4*terms["prior_fit"]+
           terms["prior_timing"]+.012*curves.square().mean())
    metrics.update({k:x.detach() for k,x in terms.items()})
    return real,fake,total,metrics


def step(net,disc,og,od,b,window,mel_filter,history,**kwargs):
    real,fake,loss,metrics=forward_pass(net,b,history,window,mel_filter,**kwargs)
    scores_r,scores_f,_,_=disc(real,fake.detach())
    loss_d=sum((a-1).square().mean()+p.square().mean() for a,p in zip(scores_r,scores_f,strict=True))
    e._update(od,disc,loss_d)
    disc.requires_grad_(False)
    try:
        _,scores,refs,preds=disc(real,fake)
        adv=sum((s-1).square().mean() for s in scores)
        feature=2*sum(F.l1_loss(y,x.detach()) for rr,ff in zip(refs,preds) for x,y in zip(rr,ff))
        loss_g=loss+adv+feature
        e._update(og,net,loss_g)
    finally:
        disc.requires_grad_(True)
    return dict(metrics,loss_g=loss_g.detach(),loss_d=loss_d.detach())


def preflight():
    from librosa.filters import mel
    torch.manual_seed(2026)
    torch.set_num_threads(3)
    data=pt.Corpus()
    history=AttackSampler(data)
    chosen=[p for p,r in data.rows.items() if r["id"] in ("T039","T059")]
    window=torch.hann_window(e.FFT)
    filt=torch.from_numpy(mel(sr=e.SR,n_fft=e.FFT,n_mels=125))
    batch=data.batch(chosen,"cpu",window,history)
    net,disc=build("cpu")
    del disc
    ids=[id(p) for group in parameter_groups(net,1e-4) for p in group["params"]]
    require(len(ids)==len(set(ids))==len(list(net.parameters())),"参数组重复或不完整")
    real,fake,loss,metrics=forward_pass(net,batch,history,window,filt)
    require(real.shape==fake.shape and torch.isfinite(fake).all() and torch.isfinite(loss),"前向不稳定")
    loss.backward()
    grads={}
    for k,mod in dict(prior=net.trunk.enc_p,posterior=net.trunk.enc_q,flow=net.trunk.flow,
                      consonant=net.phones.consonant,vowel=net.phones.vowel,
                      envelope=net.phones.resonance,planner=net.planner,air=net.air).items():
        norm=sum(float(p.grad.square().sum()) for p in mod.parameters() if p.grad is not None)**.5
        require(0<norm<float("inf"),f"梯度异常 {k}")
        grads[k]=norm
    require(all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()),"非有限梯度")
    result=dict(updates=0,init="pretrained_v2",parents={k:digest(verified(f"pretrained_v2/f0{k}40k.pth"))
                for k in "GD"},ids=[data.rows[p]["id"] for p in chosen],frames=batch.lengths.tolist(),
                gradients=grads,loss=float(loss.detach()),terms={k:float(v) for k,v in metrics.items()},
                shape=list(fake.shape),coverage=history.summary())
    HOME.mkdir(exist_ok=True)
    atomic(HOME/"架构预检.json",result)
    print("通过",grads,flush=True)


if __name__=="__main__":
    preflight()
