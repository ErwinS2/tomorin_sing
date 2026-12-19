"""G losses. Priors compare relative spectral shapes, not phase or guide loudness."""
import torch
from torch.nn import functional as F
from training import engine as e, performance_train as pt
from training.loss07 import perturb, weak_labels, spectral_target
from training.articulated_train import condition, compare_paths
from training.attack_loss import articulation
from training.resonance11 import timbre
from cover.performance import SEGMENT,gather,pool
from cover.articulated import stft5,envelope


def weak_and_harsh(estimate, target, fine):
    """Do not penalise a legitimate broadband rise, release or sustained fricative."""
    v,active,flux,air,onset,edge=fine[:,:6].split(1,1)
    z=stft5(estimate)
    ref=stft5(target)
    est,_,power=envelope(z,v)
    truth,_,refp=envelope(ref,v)
    context=F.max_pool1d(v,49,1,24)
    weak=active*context*(.20+.80*torch.maximum(onset,edge))
    def overshoot(x,mask):
        return pt.masked_mean(F.smooth_l1_loss(x.relu()/6.,torch.zeros_like(x),beta=.25,reduction="none"),mask)
    # Relative HF energy of a quiet consonant. Never boost genuine silence.
    low=overshoot(truth[:,3:]-est[:,3:]-1.8,weak*(.35+.65*air))
    # Local voiced or unresolved vowel after a transition; no F0 requirement here.
    guide=refp-F.max_pool1d(refp,55,1,27)
    candidate=power-F.max_pool1d(power,55,1,27)
    vowel=active*(1.-.65*air)*context*(.25+.75*F.max_pool1d(F.pad(onset,(37,0)),38,1))
    drop=overshoot(guide-candidate-2.,vowel)
    def narrow(spectrum):
        p=spectrum[:,35:174].abs().square().clamp_min(1.e-6)
        bed=F.avg_pool1d(p.transpose(1,2),11,1,5,count_include_pad=False).transpose(1,2)
        return 4.343*(p.log()-bed.log())
    # Only new narrow, temporally isolated outliers or anomalously high spectral share.
    sn=narrow(z)
    tn=narrow(ref)
    local=sn-pool(sn,9)
    new_peak=torch.minimum(sn-tn.clamp_min(3.)-2.,local-2.5)
    mask=active*(1.-.72*air)*(1.-.45*edge)
    rough=overshoot(new_peak,mask)
    def fraction(p):
        return p-10*torch.log10((10**(p/10)).sum(1,keepdim=True).clamp_min(1.e-9))
    tone=fraction(est)[:,3:]
    prior=fraction(truth)[:,3:]
    bright=overshoot(tone-F.max_pool1d(prior,7,1,3)-3.,mask)
    return dict(weak=low,short=drop,harsh=bright+.55*rough)


def control_loss(b,path,prior,real,starts,detail,fine,t,use,light,window):
    terms=weak_and_harsh(prior,real,fine)
    active=F.avg_pool1d(detail[:,1:2],2,2)
    valid=(torch.arange(active.size(-1),device=active.device)[None,:]<b.lengths[:,None])[:,None]
    voiced=(b.hz>0)[:,None]*valid
    terms["activity"]=pt.masked_mean((path.activity-active).square(),valid.float())
    # Acoustic evidence is weak positive supervision; a missing tag is not proof of chest voice.
    marked=light[:,None].float()
    weight=(.12+.88*marked)*voiced*active
    predicted=path.falsetto
    target=pool(.78*marked+.07,7)
    terms["light"]=pt.masked_mean((predicted-target).square(),weight)
    stable=F.avg_pool1d(fine[:,:1]*fine[:,1:2]*(1.-fine[:,4:5])*(1.-fine[:,3:4]),2,2)
    stable=stable*(pool(stable,9)>.72)*use
    wanted=gather(t,starts,SEGMENT)
    actual=timbre(e._spectrum(prior[:,0],window),gather(b.hz[:,None],starts,SEGMENT)[:,0])
    cost=F.smooth_l1_loss(actual,wanted,reduction="none",beta=.4)
    coeff=cost.new_tensor([1.,1.25,1.25,1.,1.,.85,.65,.45,.48,.32])[None,:,None]
    terms["distill"]=pt.masked_mean(cost*coeff,stable)
    return terms


def forward_pass(net,b,history,window,mel_filter,supervision):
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
    t, use, light = supervision
    extra = control_loss(b,path,prior,real,starts,detail,fine,t,use,light,window)
    total=total+.86*extra["distill"]+1.1*extra["weak"]+.78*extra["short"]+1.2*extra["harsh"]
    total=total+.40*extra["light"]+.45*extra["activity"]
    terms.update(extra)
    metrics.update({k:x.detach() for k,x in terms.items()})
    return real,fake,prior,total,metrics


def step(net,disc,og,od,b,window,mel_filter,history,supervision,*,prior_step):
    real,fake,prior,loss,metrics=forward_pass(net,b,history,window,mel_filter,supervision)
    # On every fourth draw the discriminator and feature loss see the true
    # inference path. Both branches receive acoustic supervision at every step.
    prediction=prior if prior_step else fake
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bool(net.bf16 and real.is_cuda)):
        scores_r,scores_f,_,_=disc(real,prediction.detach())
    loss_d=sum((a.float()-1).square().mean()+p.float().square().mean() for a,p in zip(scores_r,scores_f,strict=True))
    e._update(od,disc,loss_d)
    disc.requires_grad_(False)
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bool(net.bf16 and real.is_cuda)):
            _,scores,refs,preds=disc(real,prediction)
        adv=sum((s.float()-1).square().mean() for s in scores)
        feat=2*sum((y-x.detach()).abs().mean(dtype=torch.float32) for rr,ff in zip(refs,preds,strict=True)
                   for x,y in zip(rr,ff,strict=True))
        loss_g=loss+(adv+feat)*(.56 if prior_step else 1.)
        e._update(og,net,loss_g)
    finally:
        disc.requires_grad_(True)
    return dict(metrics,loss_g=loss_g.detach(),loss_d=loss_d.detach(),match=feat.detach())
