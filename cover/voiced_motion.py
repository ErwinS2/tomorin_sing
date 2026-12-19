"""P0 inference-only E variant. Keep the historical E implementation byte-identical.

Only the three places that convert log F0 to a learned slope or speed change.
The frozen silk.context smoothing gate already excludes both sides of each
boundary via harmonic.stable. Voicing, breath and phase remain separate inputs.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path as FilePath

import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from cover import harmonic as h, silk
from cover.performance import Path, Performance, Planner, register_mix, pool
from cover.stage06 import Delivery, StageVoice

VERSION = 1


def voiced_delta(log_pitch, voiced):
    """Signed octaves/frame. No transition into/out of silence is a pitch slide."""
    if log_pitch.shape != voiced.shape or not log_pitch.size(-1):
        raise ValueError("基频和清浊标记需要相同的非空时间轴")
    pair = (voiced[..., 1:] > 0) & (voiced[..., :-1] > 0)
    values = log_pitch.diff(dim=-1).masked_fill(~pair, 0.)
    return torch.cat((torch.zeros_like(log_pitch[..., :1]), values), dim=-1)


# The frozen blocks below retain the original parameter names and transforms.
# See the all-voiced parity and state-dict tests before changing these mirrors.
class VoicedControl(silk.Control):
    def forward(self,z,hz,mode):
        v = (hz>0).float()
        p = torch.log2(hz.clamp_min(70)/330.) * v
        slope = voiced_delta(p, v).clamp(-.25,.25)
        centers = p.new_tensor([-.65,0.,.75])[None,:,None]
        register = torch.softmax(-5*(p[:,None]-centers).square(),dim=1)*v[:,None]
        normalized = self.norm(z.transpose(1,2)).transpose(1,2)
        x = self.context(torch.cat((normalized,register,p[:,None],v[:,None],slope[:,None]),1))
        level = torch.sigmoid(self.level(x))
        hidden = torch.cat((x,level),1)
        gate = h.stable(hz)
        source = gate*torch.tanh(self.source(hidden))
        film = .15*gate*torch.tanh(self.film(hidden))
        gains = 2*torch.tanh(self.natural(hidden))
        confidence,high = silk.context(hz)
        dynamics = periodicity = None
        if mode=="joint":
            dynamics = torch.sigmoid(self.phrase(x))
            film = film+.18*gate*torch.tanh(self.dynamics(dynamics-.5))
            periodicity = torch.sigmoid(self.periodicity(hidden))
        if mode in ("smooth","joint"):
            source = silk.smooth_frames(source,confidence,high)
            gains = silk.smooth_frames(gains,confidence,high)
            film = silk.smooth_frames(film,confidence,high)
        if mode in ("clean","joint"):
            # A separate gain for the coherent signal and for the very same noise realization.
            strength = (.35+.65*level) if periodicity is None else (.15+.85*periodicity)
            amount = confidence*strength*(1-.18*high)
            source = torch.cat((source[:,:1]+.23*amount,source[:,1:8],source[:,8:]-.98*amount),1)
            gains = torch.cat((gains[:,:8],gains[:,8:]-1.85*amount),1)
        return level,source,film,gains,gate,confidence,high,dynamics,periodicity


class VoicedPlanner(Planner):
    def forward(self,phone,hz,lengths,cues,local,controls):
        b,n = hz.shape
        if phone.shape!=(b,n,768) or cues.shape!=(b,n,4) or lengths.shape!=(b,):
            raise ValueError("内容、音高和乐句必须在同一帧网格上")
        valid = torch.arange(n,device=hz.device)[None,:]<lengths[:,None]
        v = ((hz>0)&valid).float()[:,None]
        level,_,_,_,gate,conf,_,dyn,period = local
        p = torch.log2(hz.clamp_min(70.)/330.)*v[:,0]
        slope = voiced_delta(p, v[:, 0]).clamp(-.25,.25)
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


class VoicedStage(StageVoice):
    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        hz = hz.masked_fill(torch.arange(hz.size(1),device=hz.device)[None]>=lengths[:,None], 0.)
        local,path,gap = Performance.curves(self,z,hz,phone,lengths,acoustic,cues,controls)
        valid = (torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None])[:,None]
        v = (hz[:,None]>0).float()
        p = (hz[:,None].clamp_min(70)/330).log2()*v
        motion = voiced_delta(p, v).abs()
        speed = (motion*12).clamp_max(3.)/3
        rel = acoustic[:,None,:,2].clamp(-1.,1.)
        features = torch.cat((p,v,speed,rel,path.register,path.state),dim=1)*valid
        trust,air_delta,effort_delta = self.delivery(features).split(1,dim=1)
        period,air,effort = path.state.split(1,dim=1)
        base = (.18 + .55*pool(v,5) + .2*period - .22*speed + .10*rel).clamp(.1,.95)
        confidence = torch.sigmoid(torch.logit(base)+trust)*v
        strength = controls.source
        air = (air + .14*air_delta.tanh()*strength).clamp(0,1)*v
        effort = (effort + .15*effort_delta.tanh()*controls.expression).clamp(0,1)*v
        state = torch.cat((period*(1-.26*(1-confidence)*strength),air,effort),dim=1)
        support = confidence*(1-air)*path.register[:,:1]*(.6+.4*effort)
        gain = path.gains + self.body*support*strength*local[4]
        # Attenuate the periodic contribution on ambiguous transitions without
        # quantizing slides or replacing the input melody.
        local = (local[0],local[1]*(1.-.16*strength*(1.-confidence)*v),*local[2:])
        return local,Delivery(state,path.register,gain,path.gain_db,path.cues,confidence),gap


def adapt(net):
    """Clone one verified E instance. No hooks or mutations of the reference model."""
    if type(net) is not StageVoice or net.training:
        raise ValueError("只能切换已加载且处于推理模式的原版 E 模型")
    parameter = next(net.parameters())
    # Initialize only the small replacement components, without consuming the
    # synthesis RNG stream. The trunk has already had weight norm removed.
    with torch.random.fork_rng(devices=[]):
        trunk = deepcopy(net.trunk)
        trunk.dec.control = VoicedControl(joint=True)
        updated = VoicedStage(trunk)
        updated.planner = VoicedPlanner()
        updated.to(device=parameter.device, dtype=parameter.dtype)
        updated.load_state_dict(net.state_dict(), strict=True)
    return updated.eval().requires_grad_(False)


def configure(loaded, plan, mode):
    if mode not in ("legacy", "voiced"):
        raise ValueError("未知 E 版基频差分模式")
    plan["pitch_motion"] = dict(mode=mode, revision=VERSION,
                                sha256=sha256(FilePath(__file__).read_bytes()).hexdigest())
    if mode == "legacy":
        return loaded
    return loaded[0], adapt(loaded[1]), loaded[2], loaded[3]
