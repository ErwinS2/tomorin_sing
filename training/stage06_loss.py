"""Additional supervision for the independent 06 model. No guide samples in the generator."""
import torch
from torch.nn import functional as F
from cover.performance import gather, SEGMENT, register_mix
from cover.articulated import stft5, envelope
from training import performance_train as pt
from training.articulated_train import condition, compare_paths
from training.attack_loss import articulation


def periodicity(wave,hz):
    """Normalized agreement at one F0 period within a 30 ms window, 10 ms hop."""
    windows=F.pad(wave[:,0],(400,400)).unfold(1,1200,400)
    lag=(40000/hz.clamp_min(70.)).round().long().clamp(1,580)
    pos=torch.arange(600,device=wave.device)[None,None]+300
    left=pos-(lag[:,:,None]//2)
    a=windows.gather(2,left)
    b=windows.gather(2,left+lag[:,:,None])
    a,b=a-a.mean(-1,keepdim=True),b-b.mean(-1,keepdim=True)
    score=(a*b).sum(-1)*torch.rsqrt(a.square().sum(-1)*b.square().sum(-1)+1e-8)
    return score[:,None]*(hz[:,None]>0)


def vocal_targets(real,prior,detail,hz,confidence):
    """Match periodicity and relative formant levels, never the phase of the reference."""
    ref=periodicity(real,hz).detach()
    v=hz[:,None]>0
    active=F.avg_pool1d(detail[:,1:2],2,2)
    onset=F.avg_pool1d(detail[:,4:5],2,2)
    w=v*active*(1.+onset)
    def l1(x,y,weight):
        return pt.masked_mean(F.smooth_l1_loss(x,y,beta=.12,reduction="none"),weight)
    trust=l1(confidence,ref.clamp(0,1),w)
    period=l1(periodicity(prior,hz),ref,w)
    def bands(wave):
        feat=envelope(stft5(wave),detail[:,:1])[0].clamp(-55,8)
        return (feat[:,0:2].mean(1,keepdim=True)-feat[:,2:4].mean(1,keepdim=True))/20
    register=register_mix(hz)
    voiced=(w*(1.+register[:,:1]+.7*register[:,2:])).repeat_interleave(2,-1)
    balance=l1(bands(prior),bands(real).detach(),voiced)
    return dict(pitch_confidence=trust,period_fit=period,register_balance=balance)


def forward_pass(net,b,history,window,mel_filter):
    detail=condition(b)
    primary,prior,curves=net(b.phone,b.lengths,b.pitch,b.hz,b.spec,b.speaker,b.acoustic,b.cues,
                             history.select,detail=detail)
    real,fake,base,metrics=pt.forward_pass(lambda *_:primary,b,history,window,mel_filter,
                                         articulation=articulation)
    starts=primary[1]
    fine=gather(detail,starts*2,2*SEGMENT)
    terms=compare_paths(real,fake,prior,fine)
    terms.update(vocal_targets(real,prior,fine,primary[4][3],gather(primary[5].confidence,starts,SEGMENT)))
    total=(base+1.2*terms["formant"]+terms["attack_envelope"]+1.4*terms["prior_fit"]+
           terms["prior_timing"]+.012*curves.square().mean()+.9*terms["pitch_confidence"]+
           1.4*terms["period_fit"]+.85*terms["register_balance"])
    metrics.update({k:x.detach() for k,x in terms.items()})
    return real,fake,total,metrics

from training import engine as e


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


