"""Opt-in extensions to the joint 40 kHz D decoder. No historical file is patched."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from cover import harmonic as h, silk, silk_ab
from cover.air_source import AirSource

VERSION = 1
FACTORS = ("continuous_state", "independent_air", "three_registers", "gaps",
           "phrase_context", "dynamics", "vibrato", "release")
SEGMENT = 80


@dataclass(frozen=True)
class Controls:
    source: float = 1.
    expression: float = 1.
    vibrato: float = 1.
    release: float = 1.
    follow: float = .24  # Exponent of the smoothed guide / generated level ratio.

    def __post_init__(self):
        for value,limit in ((self.source,1),(self.expression,1),(self.vibrato,2),
                            (self.release,2),(self.follow,1)):
            if not 0 <= value <= limit:
                raise ValueError("声源、表达或乐句控制超出范围")

    @property
    def guide_weight(self):
        return .74 + self.expression*(self.follow-.74)


def register_mix(hz):
    # Smooth transitions in log frequency. No hard switch at C4 or at the passaggio.
    pitch = torch.log2(hz.clamp_min(70.)/330.)
    centers = pitch.new_tensor([-.58,.13,.86])[None,:,None]
    return torch.softmax(-5.*(pitch[:,None]-centers).square(),dim=1)*(hz[:,None]>0)


def pool(x, width):
    return F.avg_pool1d(x,width,1,width//2,count_include_pad=False)


def gather(x,starts,size):
    if starts is None:
        return x
    at = starts[:,None,None] + torch.arange(size,device=x.device)[None,None]
    return x.gather(2,at.expand(-1,x.size(1),-1))


@dataclass
class Path:
    state: torch.Tensor   # B,3,T -- periodic voicing, pitched breathiness, effort
    register: torch.Tensor
    gains: torch.Tensor   # B,9,T -- 8 partials and the residual noise
    gain_db: torch.Tensor
    cues: torch.Tensor


class Planner(nn.Module):
    """Predict controls from content and melody. No reference loudness input."""
    def __init__(self):
        super().__init__()
        self.phone = nn.Sequential(nn.LayerNorm(768),nn.Linear(768,40),nn.SiLU())
        self.context = nn.GRU(40+4+3+3,32,batch_first=True,bidirectional=True)
        self.state = nn.Linear(64,3)
        self.banks = nn.ModuleList(nn.Linear(64,9) for _ in range(3))
        self.arc = nn.Linear(64,1)
        # Preview uses explicit bounded priors and the frozen D predictors only.
        # Randomly initialized internal context features have zero output at step zero.
        for layer in (self.state,self.arc,*self.banks):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("partials",torch.tensor([
            [.65,.95,.72,.37,.10,0.,-.10,-.10,-.16],
            [.32,.55,.45,.24,.06,0.,-.10,-.14,-.13],
            [.13,.22,.1,0.,-.10,-.15,-.25,-.32,-.24],
        ]),persistent=False)

    def forward(self,phone,hz,lengths,cues,local,controls):
        b,n = hz.shape
        if phone.shape!=(b,n,768) or cues.shape!=(b,n,4) or lengths.shape!=(b,):
            raise ValueError("内容、音高和乐句必须在同一帧网格上")
        valid = torch.arange(n,device=hz.device)[None,:]<lengths[:,None]
        v = ((hz>0)&valid).float()[:,None]
        level,_,_,_,gate,conf,_,dyn,period = local
        p = torch.log2(hz.clamp_min(70.)/330.)*v[:,0]
        slope = torch.diff(p,dim=1,prepend=p[:,:1]).clamp(-.25,.25)
        mix = register_mix(hz)*v
        melody = torch.stack((p,slope,v[:,0]),dim=-1)
        seq = torch.cat((self.phone(phone),cues,mix.transpose(1,2),melody),dim=-1)
        packed = pack_padded_sequence(seq,lengths.detach().cpu(),batch_first=True,enforce_sorted=False)
        encoded,_ = self.context(packed)
        z = pad_packed_sequence(encoded,batch_first=True,total_length=n)[0]
        correction = self.state(z).transpose(1,2)
        # Mask transitions again after smoothing. Air is a separate dimension from UV.
        def logit_adjust(x,d):
            return torch.sigmoid(torch.logit(x.clamp(.025,.975))+d)
        voiced = logit_adjust(.22+.49*pool(v,7)+.24*period,correction[:,0:1])
        effort0 = (.55*level+.45*dyn[:,1:2])
        attack,arc,end,sustain = cues.transpose(1,2).split(1,dim=1)
        prior = .64*effort0+.36*arc
        strength = logit_adjust(prior,correction[:,2:3])
        effort = torch.lerp(effort0,strength,controls.expression)
        air_prior = .055+.42*(1-period)+.12*(1-effort)+.18*end*controls.expression
        air = logit_adjust(air_prior,correction[:,1:2])
        state = torch.cat((pool(voiced*v,5),pool(air*v,5),pool(effort*v,5)),dim=1)*v
        # Each bank can learn an independent timbre in its register. Blend before synthesis.
        learned = torch.stack([m(z) for m in self.banks],dim=1)
        banks = self.partials[None,:,None,:]+1.6*torch.tanh(learned)
        blend = (mix[:,:,:,None]*banks).sum(1).transpose(1,2)
        body = state[:,0:1]*(1-.70*state[:,1:2])*(.78+.38*state[:,2:3])
        gains = silk.smooth_frames(blend*body,conf,local[6])*gate*controls.source
        # Effort bends the whole phrase by at most a few dB, never amplifying silence.
        expected = (5.*(arc-.5)+2.4*(strength-.5)-2.35*end+.28*sustain)
        db = expected+2.0*torch.tanh(self.arc(z).transpose(1,2))
        gain_db = pool(db.clamp(-4.5,2.8)*v,7)*gate*controls.expression
        return Path(state,mix,gains,gain_db,cues)


class Performance(nn.Module):
    """RVC trunk plus full-context controls. The expensive waveform path runs on one crop."""
    conditioning = "pitch"

    def __init__(self,trunk):
        super().__init__()
        if getattr(trunk,"conditioning",None)!="pitch" or getattr(trunk.dec,"mode",None)!="joint":
            raise ValueError("新结构需要 D 版同构的联合解码器和清浊条件")
        self.trunk = trunk
        self.planner = Planner()
        self.air = AirSource()

    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        """Compute convolution, voicing boundaries and moving averages before padding."""
        def predict(z,hz,phone,lengths,acoustic,cues):
            local=self.trunk.dec.control(z,hz,"joint")
            path=self.planner(phone,hz,lengths,cues,local,controls)
            return local,path,silk_ab.confidence(hz,acoustic)
        # The legacy reference must use exactly the same batched operations as D + 3.
        if (not controls.source and not controls.expression) or torch.all(lengths==hz.size(1)):
            return predict(z,hz,phone,lengths,acoustic,cues)
        pieces=[]
        for i,n in enumerate(lengths.tolist()):
            if not 0<n<=hz.size(1):
                raise ValueError("片段有效帧数越界")
            s=slice(i,i+1)
            pieces.append(predict(z[s,:,:n],hz[s,:n],phone[s,:n],lengths[s],acoustic[s,:n],cues[s,:n]))
        def merge(xs):
            return torch.cat([F.pad(x,(0,hz.size(1)-x.size(-1))) for x in xs])
        local=tuple(merge(xs) for xs in zip(*(item[0] for item in pieces),strict=True))
        tensors=[merge(getattr(path,key) for _,path,_ in pieces)
                 for key in ("state","register","gains","gain_db")]
        return local,Path(*tensors,cues),merge(gap for _,_,gap in pieces)

    def decode(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,starts=None):
        dec = self.trunk.dec
        valid = (torch.arange(hz.shape[1],device=hz.device)[None,:]<lengths[:,None])
        hz = hz * valid
        z = z * valid[:,None]
        local,path,confidence = self.curves(z,hz,phone,lengths,acoustic,cues,controls)
        def crop(x):
            return gather(x,starts,SEGMENT)
        level,src,film,gains,gate,conf,high,dyn,period = map(crop,local)
        f0 = crop(hz[:,None])[:,0]
        state = crop(path.state)
        gains = gains+crop(path.gains)
        b = dec.base
        osc = self.air(b.m_source,f0,src,state,strength=controls.source)
        x = b.conv_pre(crop(z)*(1.+film))+b.cond(speaker)
        for i,(ups,conv) in enumerate(zip(b.ups,b.noise_convs,strict=True)):
            x = ups(F.leaky_relu(x,b.lrelu_slope))+conv(osc)
            start = i*b.num_kernels
            xs = b.resblocks[start](x)
            for j in range(1,b.num_kernels):
                xs = xs+b.resblocks[start+j](x)
            x = xs/b.num_kernels
        logits = b.conv_post(F.leaky_relu(x))
        gains = gains+silk.suppress_spikes(logits,f0,conf,high)
        raw = h.synthesize(logits,f0,gains,gate)
        output = torch.tanh(raw*torch.exp(h.up(crop(path.gain_db))*(math.log(10)/20)))
        # Apply 3's filter exactly once. Permit more air when the voiced-breath head requests it.
        protect = 1.-.72*controls.source*state[:,1:2]
        gap = crop(confidence)*protect
        output = silk_ab.soften_gaps(output,f0,gap)
        aux = (level,src,gains,f0,gate,conf,high,dyn,period)
        return output,aux,path

    def forward(self,phone,lengths,pitch,hz,spec,sid,acoustic,cues,selector):
        net = self.trunk
        g = net.emb_g(sid).unsqueeze(-1)
        m_p,logs_p,x_mask = net.enc_p(phone,pitch,lengths,acoustic=acoustic)
        z,m_q,logs_q,y_mask = net.enc_q(spec,lengths,g=g)
        z_p = net.flow(z,y_mask,g=g)
        starts = selector(torch.rand([len(z)]).to(z.device),lengths-SEGMENT+1)
        wave,aux,path = self.decode(z,hz,phone,lengths,g,acoustic,cues,Controls(),starts)
        return wave,starts,y_mask,(z_p,m_p,logs_p,logs_q),aux,path

    @torch.inference_mode()
    def infer(self,phone,lengths,pitch,hz,sid,*,acoustic,cues,controls,noise_scale=.66666):
        if not 0<=noise_scale<=1:
            raise ValueError("采样强度超出范围")
        net = self.trunk
        g = net.emb_g(sid).unsqueeze(-1)
        mu,logs,mask = net.enc_p(phone,pitch,lengths,acoustic=acoustic)
        zp = (mu+torch.exp(logs)*torch.randn_like(mu)*noise_scale)*mask
        z = net.flow(zp,mask,g=g,reverse=True)*mask
        wave,_,path = self.decode(z,hz,phone,lengths,g,acoustic,cues,controls)
        return wave,path
