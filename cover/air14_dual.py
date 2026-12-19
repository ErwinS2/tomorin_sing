"""W inference. Keep the voiced G path and independently synthesize the air field."""
import numpy as np
import torch
from torch.nn import functional as F
from cover import air14 as a,audio,stage11 as g


def gates(x,posterior):
    inhale,light,transition=posterior.split(1,dim=1)
    voiced,neighbour,period,flat,local,flux,bright,_,level=x[:,:9].split(1,dim=1)
    valid=((level+1.18)*5.).clamp(0,1)
    # Unpitched frication, a quiet pitched vowel, and a missed F0 call for
    # different treatment. Preserve coherent vowels even on brief F0 dropouts.
    free=((.65-period)/.37).clamp(0,1)
    soft=(-local*2.5+.12).clamp(0,1)
    edge=(1.-neighbour).clamp(0,1)
    sibilant=((bright-.48)*2.2).clamp(0,1)
    diffuse=((flat-.055)*4.).clamp(0.,1.)
    air=free*(.12+.60*diffuse+.28*edge)
    unvoiced=(1.-voiced)*free*(.52+.53*inhale+.40*air+.19*edge)
    mixed=voiced*(.26*soft+.74)*(.27*soft+.69*light+.22*transition+.92*air+.30*edge)
    # The NN's state is advisory. A harmonic path stays in control of
    # pitched bins, including breathy notes whose stochastic part changes.
    gate=(unvoiced+mixed).clamp(0,1.)*(1.-.55*sibilant*(1.-inhale))*valid
    return a.avg(gate,3),a.avg(inhale*free*(1.-sibilant)*valid,3)


class Air:
    """Prepare full-song controls once. Adjacent chunks share sample-identical noise."""
    @torch.no_grad()
    def __init__(self,model,guide,unshifted,device,seed=1417):
        mono=guide.mean(1) if guide.ndim==2 else guide
        n=len(unshifted)
        sr40=audio.fit(audio.resample(mono,audio.SR,40000),n*400)
        hz=torch.as_tensor(unshifted,device=device,dtype=torch.float32)[None]
        wave=torch.as_tensor(sr40,device=device)[None,None]
        markers=[]
        for start in range(0,n,1600):
            # Keep full-song normalization independent of slice boundaries.
            left=max(0,start-100)
            right=min(n,start+1700)
            z,_,level=a.controls(wave[:,:,left*400:right*400],hz[:,left:right],teacher=True)
            markers.append(torch.cat((z,level),1)[:,:,start-left:start-left+1600])
        x=torch.cat(markers,2)
        level=x[:,-1:]
        x=x[:,:-1]
        x[:,8:9]=((level-level.amax(2,keepdim=True))/45.).clamp(-1.5,0.)
        logits,colour=model(x)
        state=logits.sigmoid()
        gate,breath=gates(x,state)
        # Spectral filters are independently predicted, never copied from the guide.
        colour=a.avg(colour,3)
        features=torch.cat((gate,breath,colour),1)
        idx=torch.from_numpy(np.pad(np.arange(n),150,mode="reflect")).to(device)
        self.frames=features.index_select(2,idx)
        rng=torch.Generator(device="cpu").manual_seed(seed)
        self.noise=torch.randn(1,1,(n+300)*400,generator=rng).to(device)
        self.stats=dict(air_seconds=float((gate>.55).sum())/100,
                        routed_seconds=float((gate>.2).sum())/100,
                        predicted_breath_s=float((breath>.5).sum())/100)

    def span(self,offset,n):
        buf=self.frames[:,:,offset:offset+n]
        if buf.size(2)!=n: raise ValueError("气流特征长度不匹配")
        return buf,self.noise[:,:,400*offset:400*(offset+n)]


def fuse(raw,hz,conditions,noise):
    """Separate G harmonics, replace nonperiodic energy with conditioned filtered noise.

    Broad band powers follow G. Noise carrier is independent of HuBERT, the
    transposed convolutions, the source F0 and the guide waveform.
    """
    z=a.spectrum(raw)
    gate,inhale,colour=conditions.split([1,1,len(a.KNOTS)],dim=1)
    kernel=a.basis(z)
    f=torch.arange(z.size(1),device=z.device)[None,:,None]*25.
    protected=a.harmonic(hz)
    residual=1.-protected
    old=z*residual
    profile=kernel.T@colour.clamp(-68,4)
    profile=profile-profile.amax(1,keepdim=True)
    # Roll off sub-bass rumble and ultrasonic hiss when regenerating the air.
    filt=torch.exp(a.LOG*profile)*((f-80)/260).clamp(0,1)*((17800-f)/3500).clamp(0,1)
    fresh=a.spectrum(noise)*filt*residual
    # Match local energy independently below/above 4 kHz. Layering a second
    # source at full gain creates a level jump that listeners mistake for detail.
    bands=torch.cat((((4200-f)/650).clamp(0,1),((f-3550)/650).clamp(0,1)),0)[:, :,0]
    def power(spec):
        p=bands@(spec.abs().square())
        return .68*p+.32*a.avg(p,3)
    scale=(power(old)/power(fresh).clamp_min(1.e-8)).sqrt().clamp_max(6.)
    carrier=fresh*(bands.T@scale)
    # Near-incoherent partials are blended at constant expected power.
    amount=gate*(.82+.18*((f-300)/1600).clamp(0,1))
    amount=amount+inhale*.9*(gate-amount)
    angle=amount*(torch.pi*.5)
    out=raw+a.reconstruct(old*(angle.cos()-1.)+carrier*angle.sin())
    # After overlap-add random partials need not add up to the predicted band
    # level. Check actual consonant support across the preceding/following frames.
    res=a.spectrum(out)
    def level(spec):
        p=spec[:,160:560].abs().square().sum(1,keepdim=True)
        return a.db(a.avg(p,5).clamp_min(1.e-9))
    diff=level(z)-level(res)
    delta=diff-diff.clamp(-.18,.04)
    amount=a.avg(delta.clamp(-2.4,3.2),3)*((f-3100)/1100).clamp(0.,1.)
    return out+a.reconstruct(res*torch.expm1(a.LOG*amount))


@torch.inference_mode()
def decode_pair(model,d,field,start):
    """Frozen G inputs, same z, oscillator and control curves. Fuse before saturating."""
    from cover.articulated import Switches
    from cover.performance import Controls
    z,hz,phone,lengths,speaker,acoustic,cues,detail=[d[k] for k in
        ("z","hz","phone","lengths","speaker","acoustic","cues","detail")]
    valid=torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None]
    hz,z=hz*valid,z*valid[:,None]
    local,path,mask=model.curves(z,hz,phone,lengths,acoustic,cues,Controls())
    manner=model.manner(phone,detail)
    light=path.falsetto
    edge=F.avg_pool1d(detail[:,5:6],2,2)
    weak=g.pool(path.activity*(.9-.6*path.confidence)*(1.-.8*light)*edge,5)
    keep=g.pool((.66*edge+.9*weak+.2*light).clamp(0,1),3)
    fine=torch.cat((detail,g.register_mix(hz).repeat_interleave(2,dim=2),manner.softmax(1)),1)
    _,_,film,gains,gate,conf,high,_,_=local
    logits=model.vocoder(model.trunk.dec.base,z,film,speaker,d["osc"],Switches()).float()
    correction=g.silk.suppress_spikes(logits,hz,conf,high).clamp_min(-2.4)
    gain=path.gain_db
    raw=g.h.synthesize(logits,hz,gains+path.gains+correction*(1.-.78*keep),gate)
    raw=raw*torch.exp(g.h.up(gain+.4*gain.neg().relu()*keep)*a.LOG)
    raw,_=model.phones(raw,z,fine)
    gaps=mask*(1.-.72*Controls().source*path.state[:,1:2])*(1.-.85*keep)
    def finish(q):
        return g.silk_ab.soften_gaps(g.ps.antialias_tanh(q),hz,gaps)
    return dict(G=finish(raw),W=finish(fuse(raw,hz,*field.span(max(0,start-4),hz.size(1)))))
