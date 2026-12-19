"""Supervise F directly in both official posterior and deployed prior paths."""
from dataclasses import replace
import torch
from torch.nn import functional as F
from training import engine as e,performance_train as pt, data07
from training.articulated_train import condition,compare_paths
from training.attack_loss import articulation
from training.stage06_loss import periodicity
from cover.performance import SEGMENT,gather,pool
from cover.articulated import stft5, envelope


def perturb(b,paths,data,step):
    """Separate deterministic retrieval rehearsal and content-channel style jitter.
    The latter simulates changes of feature statistics, not a labelled second voice.
    """
    b=data07.augment(b,paths,data,step)
    x=b.phone
    rng=torch.Generator(device=x.device).manual_seed(44007+step)
    scale=torch.randn(len(x),1,x.size(2),device=x.device,generator=rng).clamp(-2,2)
    offset=torch.randn(len(x),1,x.size(2),device=x.device,generator=rng).clamp(-2,2)
    valid=(torch.arange(x.shape[1],device=x.device)[None]<b.lengths[:,None])[:,:,None]
    rms=((x.square()*valid).sum(1,keepdim=True)/b.lengths[:,None,None]).sqrt()
    return replace(b,phone=(x*(1+.035*scale)+.025*rms*offset)*valid)


@torch.no_grad()
def weak_labels(b,fine):
    """Eight soft acoustic classes from target recordings, without lyric alignment."""
    v,active,rise,air,onset,edge,env=fine[:,:7].split(1,dim=1)
    p=b.spec.square()
    low=p[:,1:15].sum(1,keepdim=True)
    rest=p[:,15:95].sum(1,keepdim=True)
    nasal=((low/(low+rest+1.e-5)-.73)*4.5).clamp(0,1).repeat_interleave(2,dim=-1)
    nasal=nasal*(1-air)*(1-onset*.65)
    high=(air+.15*edge).clamp(0,1)
    prev=F.pad(pool(active,7),(8,0))[:,:,:v.shape[-1]]
    attack=(.65*rise.relu()+.35*(1-prev))*onset
    hiss=pool(high,11)
    followed=F.max_pool1d(F.pad(v,(0,20)),21,1)
    uv=(1-v)+v*high*edge*.30
    release=uv*attack
    friction=(uv-release)*high
    aspiration=(uv-release-friction).clamp_min(0.)
    scores=torch.cat([(1-uv)*(1-nasal),(1-uv)*nasal,release*(1-hiss),friction,
                      release*hiss,aspiration*followed,aspiration*(1-followed)],1)
    target=torch.cat((scores*active,1-active),1)
    valid=(torch.arange(v.shape[-1],device=v.device)[None]<2*b.lengths[:,None])
    return target,valid


def spectral_target(real,prior,hz,conf,fine):
    # A periodic signal can still have a wrong F0. Measure local contrast
    # against off-pitch hypotheses separately from the periodicity score.
    v=hz[:,None]>0
    w=v*F.avg_pool1d(fine[:,1:2],2,2)
    def loss(x,y,m):
        return pt.masked_mean(F.smooth_l1_loss(x,y,beta=.1,reduction="none"),m)
    ref=periodicity(real,hz).detach()
    near=torch.maximum(periodicity(real,hz*1.18),periodicity(real,hz/1.18))
    reliability=(.40+1.85*(ref-near)).clamp(.08,.98)
    trust=loss(conf,reliability,w)
    attack=F.avg_pool1d(fine[:,4:5],2,2)
    pitch=loss(periodicity(prior,hz),ref,w*(1.+attack))
    def shape(x):
        powers=stft5(x).abs().square()
        spec=F.avg_pool1d(powers.transpose(1,2),9,5).transpose(1,2)
        db=spec.clamp_min(1e-7).log()
        return pool(db-db.mean(1,keepdim=True),7)
    formants=loss(shape(prior),shape(real).detach(),w.repeat_interleave(2,-1))
    return dict(trust=trust,period_fit=pitch,tract=formants)


def forward_pass(net,b,history,window,mel_filter):
    detail=condition(b)
    primary,prior,curves=net(b.phone,b.lengths,b.pitch,b.hz,b.spec,b.speaker,b.acoustic,b.cues,
                             history.select,detail=detail)
    real,fake,base,metrics=pt.forward_pass(lambda *_:primary,b,history,window,mel_filter,
                                         articulation=articulation)
    starts=primary[1]
    path=primary[5]
    fine=gather(detail,starts*2,2*SEGMENT)
    terms=compare_paths(real,fake,prior,fine)
    terms.update(spectral_target(real,prior,primary[4][3],gather(path.confidence,starts,SEGMENT),fine))
    labels,valid=weak_labels(b,detail)
    weights=labels.new_tensor([1.,1.4,2.,1.7,2.1,1.8,1.6,.45])[None,:,None]
    ce=-(labels*weights*path.manner_logits.log_softmax(1)).sum(1)
    terms["manner"]=(ce*valid).sum()/valid.sum().clamp_min(1)
    # Supervise smoothed multiband energy in the prior rather than its exact phase.
    target=gather(b.spec,starts,SEGMENT)
    def logmel(x):
        return pool((mel_filter@x).clamp_min(1.e-5).log(),5)
    terms["prior_mel"]=F.l1_loss(logmel(e._spectrum(prior[:,0],window)),logmel(target))
    total=(base+1.2*terms["formant"]+terms["attack_envelope"]+1.4*terms["prior_fit"]
           +terms["prior_timing"]+.012*curves.square().mean()+.7*terms["trust"]
           +1.5*terms["period_fit"]+.48*terms["tract"]+.50*terms["manner"]+3.*terms["prior_mel"])
    metrics.update({k:x.detach() for k,x in terms.items()})
    return real,fake,prior,total,metrics


def step(net,disc,og,od,b,window,mel_filter,history,*,prior_step):
    real,fake,prior,loss,metrics=forward_pass(net,b,history,window,mel_filter)
    # On every fourth draw the discriminator and feature loss see the true
    # inference path. Both branches receive acoustic supervision at every step.
    prediction=prior if prior_step else fake
    scores_r,scores_f,_,_=disc(real,prediction.detach())
    loss_d=sum((a-1).square().mean()+p.square().mean() for a,p in zip(scores_r,scores_f,strict=True))
    e._update(od,disc,loss_d)
    disc.requires_grad_(False)
    try:
        _,scores,refs,preds=disc(real,prediction)
        adv=sum((s-1).square().mean() for s in scores)
        feat=2*sum(F.l1_loss(y,x.detach()) for rr,ff in zip(refs,preds,strict=True)
                   for x,y in zip(rr,ff,strict=True))
        loss_g=loss+(adv+feat)*(.56 if prior_step else 1.)
        e._update(og,net,loss_g)
    finally:
        disc.requires_grad_(True)
    return dict(metrics,loss_g=loss_g.detach(),loss_d=loss_d.detach(),match=feat.detach())
