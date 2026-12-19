"""G: voiced support independent of pitch trust, continuous light register and bounded de-harshing."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from cover import harmonic as h, phase_source as ps, silk, silk_ab
from cover.articulated import blur, stft5, istft5, envelope
from cover.performance import SEGMENT, gather, register_mix, pool
from cover.stage06 import Delivery
from cover.stage07 import Voice07, Tract, FACTORS as F_FACTORS, aa_relu, excitation, zero

VERSION = 1
FACTORS = (*F_FACTORS, "vowel_distillation", "harshness", "weak_presence", "light_register")


@dataclass
class Breath(Delivery):
    activity: torch.Tensor
    falsetto: torch.Tensor


@dataclass
class State11(Breath):
    manner_logits: torch.Tensor


class PreservedTract(Tract):
    """13 frequency anchors. Limit filtering near transitions, never cut an entire syllable."""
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
        cut = blur(excess*edge*(1-.88*s)*(.20+.80*voiced)*(.4+.6*active),3).clamp_max(2.6)
        delta = delta - F.pad(torch.cat((.25*cut[:,:1],.34*cut[:,:1],
                                         .54*cut[:,1:],.53*cut[:,1:]),1),(0,0,9,0))
        gain = self.bank.T @ delta
        return raw+istft5(spec*torch.expm1(gain*(math.log(10.)/20))),delta



class Voice11(Voice07):
    def __init__(self,trunk):
        super().__init__(trunk)
        self.phones=PreservedTract()
        self.bf16=True
        self.style=nn.Sequential(nn.Conv1d(14,32,5,padding=2),nn.SiLU(),
                      nn.Conv1d(32,24,5,dilation=3,padding=6),nn.SiLU(),zero(nn.Conv1d(24,3,1)))
        self.register_buffer("upper",torch.tensor([0,.25,.5,.65,.8,1,1,1,0])[None,:,None],persistent=False)

    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        local,path,gap=super().curves(z,hz,phone,lengths,acoustic,cues,controls)
        valid=(torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None])[:,None].float()
        v=(hz[:,None]>0).float()*valid
        rel=acoustic[:,:,2][:,None].clamp(-2.,1.)
        p=(hz[:,None].clamp_min(70.)/350.).log2()*v
        cond=torch.cat([v,p,rel,path.register,path.state,path.confidence,cues.transpose(1,2)],1)
        has_voice,light,pressure=self.style(cond*valid).split(1,dim=1)
        # Presence can stay high at F0 == 0 (breaths/frication). Silence is not voiced.
        active=torch.sigmoid(2.6+3.4*rel+.45*v+has_voice)*valid
        air=path.state[:,1:2]
        light=pool(torch.sigmoid(-2.25+1.95*p+.62*air-.64*rel+light)*v,7)*v
        strength=controls.source
        f=light*strength
        state=(path.state+torch.cat((-.022*f,.09*f,-.055*f),1)).clamp(0,1)*v
        weak=active*(-rel-.08).clamp(0,1)*(1.-.65*path.confidence)
        support=.5*path.confidence*path.state[:,:1]*v*(1.-.7*light)
        gains=path.gains+strength*(self.body*support+.35*f*(1.-self.upper)-.55*f*self.upper)
        db=(path.gain_db+pool(weak*(.42+.65*pressure.tanh()),5)*controls.expression).clamp(-4.,3.2)
        return local,Breath(state,path.register,gains,db,path.cues,path.confidence,active,light),gap

    def decode_detail(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,
                      switch,starts=None):
        valid=torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None]
        hz=hz*valid
        z=z*valid[:,None]
        local,path,mask=self.curves(z,hz,phone,lengths,acoustic,cues,controls)
        manner=self.manner(phone,detail)
        light=path.falsetto
        active=path.activity
        edge=F.avg_pool1d(detail[:,5:6],2,2)
        weak=pool(active*(.9-.6*path.confidence)*(1.-.8*light)*edge,5)
        # Release all suppressors together around low-reliability entries.
        protect=pool((.66*edge+.9*weak+.2*light).clamp(0,1),3)
        fine=torch.cat((detail,register_mix(hz).repeat_interleave(2,dim=2),manner.softmax(1)),1)
        fine=gather(fine,starts*2 if starts is not None else None,2*SEGMENT)
        def crop(x):
            return gather(x,starts,SEGMENT)
        level,src,film,gains,gate,conf,high,dyn,period=map(crop,local)
        pitch=crop(hz[:,None])[:,0]
        phase=crop(initial[:,None])[:,0]
        state=crop(path.state)
        dec=self.trunk.dec.base
        # Tilt partial balance rather than relabel every high pitch as falsetto.
        airy=crop(light)
        src=src*(1.-.12*airy*self.upper)
        keep=crop(protect)
        osc=excitation(self.air,dec.m_source,pitch,src,state,fine[:,4:5]*(1.-keep.repeat_interleave(2,-1)),phase,controls.source)
        segment=crop(z)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(z.is_cuda and self.training and self.bf16)):
            logits=self.vocoder(dec,segment,film,speaker,osc,switch)
        logits=logits.float()
        gains=gains+crop(path.gains)+silk.suppress_spikes(logits,pitch,conf,high).clamp_min(-2.4)*(1.-.78*keep)
        raw=h.synthesize(logits,pitch,gains,gate)
        gain=crop(path.gain_db)
        raw=raw*torch.exp(h.up(gain+.4*gain.neg().relu()*keep)*(math.log(10)/20))
        raw,curves=self.phones(raw,segment,fine)
        y=ps.antialias_tanh(raw) if switch.antialias else torch.tanh(raw)
        gaps=crop(mask)*(1.-.72*controls.source*state[:,1:2])*(1.-.85*keep)
        y=silk_ab.soften_gaps(y,pitch,gaps)
        aux=(level,src,gains,pitch,gate,conf,high,dyn,period)
        return y,aux,State11(**vars(path),manner_logits=manner),curves

    @staticmethod
    def vocoder(dec,segment,film,speaker,osc,switch):
        x=dec.conv_pre(segment*(1.+film))+dec.cond(speaker)
        for i,(up,conv) in enumerate(zip(dec.ups,dec.noise_convs,strict=True)):
            pre=aa_relu(x,dec.lrelu_slope) if switch.antialias else F.leaky_relu(x,dec.lrelu_slope)
            x=up(pre)+conv(osc)
            k=i*dec.num_kernels
            acc=dec.resblocks[k](x)
            for j in range(1,dec.num_kernels):
                acc=acc+dec.resblocks[k+j](x)
            x=acc/dec.num_kernels
        return dec.conv_post(aa_relu(x,.01) if switch.antialias else F.leaky_relu(x))
