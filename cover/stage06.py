"""Stage E. Register-dependent articulation, source support and pitch reliability."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

from cover.articulated import (ArticulatedVoice, Articulation, blur, stft5, istft5,
                               envelope, FACTORS as CORE)
from cover.performance import Path, register_mix, pool

VERSION = 1
FACTORS = (*CORE, "register_envelope", "source_resonance", "air_effort",
           "f0_confidence", "period_fit", "attack_balance")


class RegisterPhones(Articulation):
    """Smooth corrections in absolute frequency, separately for each vocal range."""
    def __init__(self):
        super().__init__()
        self.register = nn.Conv1d(48, 15, 1)
        nn.init.zeros_(self.register.weight)
        nn.init.zeros_(self.register.bias)
        # Broad relative tilt in dB. Keep noise, sibilants and unvoiced regions out.
        self.register_buffer("tilt", torch.tensor([
            [.45, .38, .08, -.08, -.15], [.14, .18, .08, -.04, -.08],
            [.12, .35, .06, -.28, -.40]]), persistent=False)

    def forward(self, raw, z, detail, switch):
        voiced, active, flux, air, onset, edge, env = detail[:, :7].split(1, 1)
        local = F.interpolate(self.context(z), scale_factor=2, mode="linear", align_corners=False)
        hidden = torch.cat((self.detail(detail[:, :7]), local), 1)
        vowel = blur(voiced * (1 - air * onset) * active, 3)
        cv = blur((1 - voiced * (1 - air * onset)) * active, 3)
        correction = z.new_zeros((len(z), 5, hidden.size(-1)))
        spec = stft5(raw)
        if switch.consonant:
            correction = 2.5*cv*self.consonant(hidden).tanh() + 1.5*vowel*self.vowel(hidden).tanh()
            gen = envelope(spec, voiced)[0][:, 3:]
            ceiling = F.max_pool1d(detail[:, 7:9]*60, 5, 1, 2)
            excess = (gen-ceiling-2.).relu().clamp_max(10.)
            cut = blur(excess.new_tensor([.36,.78])[None,:,None]*excess*edge, 3)
            correction = correction - F.pad(cut,(0,0,3,0))
        if switch.resonance:
            mix = detail[:, 9:12]
            learned = self.register(hidden).reshape(len(z), 3, 5, -1).tanh()
            banks = (mix[:, :, None] * (self.tilt[None,:,:,None]+.9*learned)).sum(1)
            shape = blur(1.35*self.resonance(hidden).tanh() + banks, 17)
            correction = correction + vowel*(shape-shape.mean(1,keepdim=True))
        gain = self.bank.T @ correction
        return raw + istft5(spec*torch.expm1(gain*(math.log(10)/20))), correction


@dataclass
class Delivery(Path):
    confidence: torch.Tensor


class StageVoice(ArticulatedVoice):
    def __init__(self, trunk):
        super().__init__(trunk)
        self.phones = RegisterPhones()
        # Separate outputs for reliability, voiced airflow and intensity.
        self.delivery = nn.Sequential(nn.Conv1d(10,32,5,padding=2),nn.SiLU(),
                                      nn.Conv1d(32,3,5,padding=2))
        nn.init.zeros_(self.delivery[-1].weight)
        nn.init.zeros_(self.delivery[-1].bias)
        self.register_buffer("body",torch.tensor([.42,.38,.18,.1,0.,0.,0.,0.,0.])[None,:,None],
                             persistent=False)

    def curves(self,z,hz,phone,lengths,acoustic,cues,controls):
        local,path,gap = super().curves(z,hz,phone,lengths,acoustic,cues,controls)
        v = (hz[:,None]>0).float()
        p = (hz[:,None].clamp_min(70)/330).log2()*v
        motion = p.diff(dim=2,prepend=p[:,:,:1]).abs()
        speed = (motion*12).clamp_max(3.)/3
        valid = (torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None])[:,None]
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

    def decode_detail(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,
                      switch,starts=None):
        mix = register_mix(hz).repeat_interleave(2,dim=-1)
        return super().decode_detail(z,hz,phone,lengths,speaker,acoustic,cues,controls,
                                    torch.cat((detail,mix),1),initial,switch,starts)
