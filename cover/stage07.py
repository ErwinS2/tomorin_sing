"""F, independent RVC v2 training. 10 ms glottal and 5 ms acoustic controls.

Manner probabilities are weakly supervised acoustic classes. They are not
orthographic phonemes. No source waveform enters the generator.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from cover import harmonic as h, phase_source as ps, silk, silk_ab
from cover.performance import Performance, pool, SEGMENT, gather, register_mix
from cover.articulated import blur, stft5, istft5, envelope
from cover.stage06 import StageVoice, Delivery
from cover.voiced_motion import VoicedControl, VoicedPlanner, voiced_delta

VERSION = 1
MANNERS = ("vowel", "nasal_like", "closure_release", "friction", "affrication",
           "aspiration", "breath", "rest")
FACTORS = ("separate_reliability", "source_pair", "spline_tract", "manner",
           "slow_phrase", "internal_aa", "prior_feature_matching", "held_out_retrieval")


def zero(layer):
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class Manner(nn.Module):
    """Use content at 100 Hz and timing cues at twice that resolution."""
    def __init__(self):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768,32), nn.SiLU())
        self.predict = nn.Sequential(nn.Conv1d(39,40,5,padding=2), nn.SiLU(),
                    nn.Conv1d(40,32,5,dilation=2,padding=4), nn.SiLU(), nn.Conv1d(32,8,1))
        self.embedding = zero(nn.Conv1d(8,768,1,bias=False))

    def forward(self, phone, fine):
        x = self.text(phone).transpose(1,2)
        x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        return self.predict(torch.cat([x, fine[:,:7]],1))


class Tract(nn.Module):
    """Log-frequency spline envelope in Hz, not tied to harmonic number."""
    def __init__(self):
        super().__init__()
        anchors = torch.tensor([115,225,345,505,735,1030,1480,2110,2960,4200,6200,9400,13700.])
        f = torch.fft.rfftfreq(512, 1/40000)
        a = anchors.log()
        u = f.clamp_min(65.).log()
        # Cubic smoothstep interpolation with constant edges between knots.
        t = ((u[None,:]-a[:-1,None])/(a[1:]-a[:-1])[:,None]).clamp(0,1)
        t = t*t*(3-2*t)
        bank = torch.cat((1-t[:1], t[:-1]-t[1:], t[-1:]),0)
        self.register_buffer("bank", bank*((f-55)/100).clamp(0,1)*((16500-f)/3000).clamp(0,1),
                             persistent=False)
        self.local = nn.Conv1d(192,24,1)
        self.encoder = nn.Sequential(nn.Conv1d(42,40,5,padding=2),nn.SiLU(),
                                     nn.Conv1d(40,32,5,padding=4,dilation=2),nn.SiLU())
        self.vowels = zero(nn.Conv1d(32,3*len(anchors),1))
        self.attack = zero(nn.Conv1d(32,len(anchors),1))
        self.register_buffer("warmth",torch.tensor([
            [.30,.50,.50,.36,.24,.08,0,0,-.08,-.12,-.15,-.05,0],
            [.10,.24,.36,.34,.20,.08,.04,0,-.12,-.18,-.10,0,0],
            [.00,.08,.13,.30,.32,.16,.05,-.06,-.20,-.32,-.10,0,0]]),persistent=False)

    def forward(self, raw, z, detail):
        voiced,active,_,air,onset,edge,_ = detail[:,:7].split(1,dim=1)
        reg,prob = detail[:,9:12],detail[:,12:]
        local = F.interpolate(self.local(z), scale_factor=2, mode="linear", align_corners=False)
        ctx = self.encoder(torch.cat((local,detail[:,:7],reg,prob),1))
        v = blur(voiced*active*(1-.65*air*onset),3)
        c = blur(active*(1-voiced*(1-air*onset)),3)
        basis = self.vowels(ctx).reshape(len(raw),3,13,-1)
        shape = blur((reg[:,:,None]*(1.65*basis.tanh()+self.warmth[None,:,:,None])).sum(1),13)
        shape = shape - shape.mean(1,keepdim=True)
        s = (prob[:,3:6].sum(1,keepdim=True)+.25*prob[:,2:3]).clamp(0,1)
        delta = v*shape + (2.4*c+.75*v*onset)*self.attack(ctx).tanh()
        spec = stft5(raw)
        # Protect clear fricatives. Limit excessive noise only on ambiguous edges.
        generated = envelope(spec, voiced)[0][:,3:]
        excess = (generated-F.max_pool1d(detail[:,7:9]*60,5,1,2)-3.).clamp(0,9)
        cut = blur(excess*edge*(1-.74*s),3)
        delta = delta - F.pad(torch.cat((.25*cut[:,:1],.34*cut[:,:1],
                                         .54*cut[:,1:],.53*cut[:,1:]),1),(0,0,9,0))
        gain = self.bank.T @ delta
        return raw+istft5(spec*torch.expm1(gain*(math.log(10.)/20))),delta


class Phrase(nn.Module):
    """2.91 s of context with no downsampling-grid shift across RVC cuts."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv1d(11,24,5,dilation=10,padding=20),nn.SiLU(),
                        nn.Conv1d(24,24,5,dilation=20,padding=40),nn.SiLU(),
                        nn.Conv1d(24,24,5,dilation=40,padding=80),nn.SiLU(),
                        zero(nn.Conv1d(24,4,1)))
    def forward(self, inputs, lengths):
        # Each clip has its own endpoint. Radius 145 frames fits the 150-frame halo.
        pieces=[]
        for i,n in enumerate(lengths.tolist()):
            x=inputs[i:i+1,:,:n]
            y=self.encode(pool(x,11))
            pieces.append(F.pad(y[:,:,:n],(0,inputs.size(2)-n)))
        return torch.cat(pieces).tanh()


def excitation(air, src, hz, weights, state, onset, phase, amount):
    """Continuous phase. Independent periodic and aspiration gains in voiced frames."""
    _,uv,noise = src.l_sin_gen(hz,h.HOP)
    uv,noise = uv.transpose(1,2),noise.transpose(1,2)
    waves = ps._partials(hz,phase)
    order = torch.arange(1,9,device=hz.device)[None,:,None]
    guard = ((19000-hz[:,None]*order)/1500.).clamp(0,1)
    waves = waves*h.up(guard)
    periodic,breath,effort = state.clamp(0,1).split(1,dim=1)
    controls = torch.cat(((periodic-.8)*.12 + (effort-.5)*.065, .09*breath),1)
    controls = pool(controls*(hz[:,None]>0),3)*(1+.5*air.gains.tanh())[None,:,None]
    tone,wind = h.up(controls).split(1,dim=1)
    ramp = 1-.04*amount*uv*ps._attack(onset)
    w = h.up(weights)
    fund = src.sine_amp*waves[:,:1]*uv*(1+.55*w[:,:1]+amount*tone)
    upper = .028*(waves[:,1:]*w[:,1:8]).sum(1,keepdim=True)
    base = (fund+upper)*ramp + noise*(1+.4*w[:,8:])
    base = base + amount*src.sine_amp*wind*uv*air._filtered(noise)
    total = torch.lerp(base,noise*(src.sine_amp/(3*src.noise_std)),1-silk.fades(hz))
    return src.l_tanh(src.l_linear(total.transpose(1,2))).transpose(1,2)


def aa_relu(x, slope):
    """2x midpoint branch and symmetric three-tap decimation of the nonlinear
    residual. Exact linear path outside sign crossings, no sample shift."""
    y = F.leaky_relu(x,slope)
    mid = F.leaky_relu(.5*(x[:,:,1:]+x[:,:,:-1]),slope)
    err = mid-.5*(y[:,:,1:]+y[:,:,:-1])
    return y+.25*(F.pad(err,(1,0))+F.pad(err,(0,1)))


@dataclass
class State07(Delivery):
    manner_logits: torch.Tensor

class Voice07(StageVoice):
    """F adds control heads to freshly loaded official G. No E weights required."""
    def __init__(self,trunk):
        super().__init__(trunk)
        trunk.dec.control=VoicedControl(joint=True)
        self.planner=VoicedPlanner()
        self.phrase07=Phrase()
        self.manner=Manner()
        self.phones=Tract()
        self.delivery=nn.Sequential(nn.Conv1d(10,32,5,padding=2),nn.SiLU(),
                                   zero(nn.Conv1d(32,4,5,padding=2)))

    def content(self,phone,detail,switch):
        x=super().content(phone,detail,switch)
        prob=self.manner(phone,detail).softmax(1)
        return x+.12*self.manner.embedding(F.avg_pool1d(prob,2,2)).transpose(1,2)

    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        local,path,gap=Performance.curves(self,z,hz,phone,lengths,acoustic,cues,controls)
        valid=(torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None])[:,None]
        v=(hz[:,None]>0).float()*valid
        p=torch.log2(hz[:,None].clamp_min(70)/330.)*v
        speed=(4*voiced_delta(p,v).abs()).clamp(0,1)
        rel=acoustic[:,None,:,2].clamp(-1,1)
        pred=self.delivery(torch.cat((p,v,speed,rel,path.register,path.state),1)*valid)
        trust,period,air,force=pred.split(1,dim=1)
        scale=controls.expression
        curve=self.phrase07(torch.cat((cues.transpose(1,2),p,v,rel,speed,path.state),1),lengths)
        dp,da,df,dl=curve.split(1,dim=1)
        t,b,e=path.state.split(1,dim=1)
        conf=torch.sigmoid(1.65+.45*rel-.6*speed+trust)*v
        period=(t+.17*period.tanh()+.09*dp*scale).clamp(0,1)*v
        air=(b+.18*air.tanh()+.14*da*scale).clamp(0,1)*v
        effort=(e+(.18*force.tanh()+.14*df)*scale).clamp(0,1)*v
        state=torch.cat((period,air,effort),1)
        # Uncertain F0 changes how much harmonic EQ is added, not whether the
        # singer is singing softly. No multiplication of the voiced state by trust.
        support=(.70+.30*conf)*period*path.register[:,:1]*(.6+.4*effort)
        gains=path.gains+self.body*support*controls.source*local[4]
        db=(path.gain_db+scale*pool(dl*v,15)*1.4).clamp(-5.,3.2)
        return local,Delivery(state,path.register,gains,db,cues,conf),gap

    def decode_detail(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,
                      switch,starts=None):
        valid=torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None]
        hz=hz*valid
        z=z*valid[:,None]
        local,path,mask=self.curves(z,hz,phone,lengths,acoustic,cues,controls)
        manner=self.manner(phone,detail)
        fine=torch.cat((detail,register_mix(hz).repeat_interleave(2,dim=2),manner.softmax(1)),1)
        fine=gather(fine,starts*2 if starts is not None else None,2*SEGMENT)
        def crop(x):
            return gather(x,starts,SEGMENT)
        level,src,film,gains,gate,conf,high,dyn,period=map(crop,local)
        pitch=crop(hz[:,None])[:,0]
        phase=crop(initial[:,None])[:,0]
        state=crop(path.state)
        dec=self.trunk.dec.base
        osc=excitation(self.air,dec.m_source,pitch,src,state,fine[:,4:5],phase,controls.source)
        segment=crop(z)
        x=dec.conv_pre(segment*(1.+film))+dec.cond(speaker)
        for i,(up,conv) in enumerate(zip(dec.ups,dec.noise_convs,strict=True)):
            pre=aa_relu(x,dec.lrelu_slope) if switch.antialias else F.leaky_relu(x,dec.lrelu_slope)
            x=up(pre)+conv(osc)
            k=i*dec.num_kernels
            acc=dec.resblocks[k](x)
            for j in range(1,dec.num_kernels):
                acc=acc+dec.resblocks[k+j](x)
            x=acc/dec.num_kernels
        logits=dec.conv_post(aa_relu(x,.01) if switch.antialias else F.leaky_relu(x))
        gains=gains+crop(path.gains)+silk.suppress_spikes(logits,pitch,conf,high)
        raw=h.synthesize(logits,pitch,gains,gate)
        raw=raw*torch.exp(h.up(crop(path.gain_db))*(math.log(10)/20))
        raw,curves=self.phones(raw,segment,fine)
        y=ps.antialias_tanh(raw) if switch.antialias else torch.tanh(raw)
        y=silk_ab.soften_gaps(y,pitch,crop(mask)*(1.-.72*controls.source*state[:,1:2]))
        aux=(level,src,gains,pitch,gate,conf,high,dyn,period)
        return y,aux,State07(**vars(path),manner_logits=manner),curves
