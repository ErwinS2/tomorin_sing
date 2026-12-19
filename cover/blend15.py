"""X. A learned frame-wise harmonic / aperiodic power allocation inside W."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cover import air14 as a,audio

# In each band predict the dB odds of diffuse vs. periodic power.
# The third output describes the weight of H1 relative to H2–6.
DIMS=3
INPUTS=a.CONTROL+4+DIMS+2


def filters(hz):
    f=torch.arange(801,device=hz.device)[None,:,None]*25.
    h=hz[:,None].clamp_min(75.)
    order=(f/h).round().clamp_min(1.)
    d=(f-h*order).abs()
    # Soft skirts accommodate vibrato and pitch changes within the 40 ms window.
    r=(.15*h).clamp(39,55)+.003*f
    noise=((d-r)/(.09*h).clamp(18,40)).clamp(0,1)
    h1=(1.-noise)*(order==1)
    higher=(1.-noise)*((order>1)&(order<=6))
    body=((f-180)/240).clamp(0,1)*((12800-f)/1700).clamp(0,1)
    bright=((f-3150)/1200).clamp(0,1)
    return noise,h1,higher,body,bright


def ratios(z,hz):
    noise,h1,higher,body,bright=filters(hz)
    power=z.abs().square()
    def odds(one,two):
        def level(mask):return a.db((power*mask).sum(1,keepdim=True).clamp_min(1.e-8))
        return level(one)-level(two)
    values=[odds(area*noise,area*(1.-noise)) for area in (body*(1.-bright),body*bright)]
    return torch.cat((*values,odds(h1,higher)),1).clamp(-42.,24.)


def context(wave,hz,air):
    x=a.controls(wave,hz)
    state=air(x)[0].sigmoid()
    # Input tilt is only a cue. Never feed the unshifted guide's measured
    # air/harmonic ratios, time-domain samples or phases into the predictor.
    tilt=ratios(a.spectrum(wave),hz)[:,2:3]
    return torch.cat((x,state,tilt.clamp(-24,24)/18),1)


def features(src,base,pitch):
    v=(pitch[:,None]>=100).float()
    reg=(pitch[:,None].clamp(110.,860.)/320.).log2()*v
    return torch.cat((src,base/18.,reg,v),1)


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Conv1d(INPUTS,36,1)
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.Conv1d(36,36,5,padding=2*d,dilation=d),nn.SiLU(),
            nn.Conv1d(36,36,1)) for d in (1,2,4,2))
        self.out=nn.Conv1d(36,6,1)
        self.register_buffer("bounds",torch.tensor([6.,5.,4.])[None,:,None])
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        h=self.first(x)
        for layer in self.blocks:h=h+.55*layer(h)
        delta,state=self.out(h).split(3,1)
        return a.avg(self.bounds*delta.tanh(),3),state


def protected(x):
    # Keep all pure air, rests and very bright/unpitched articulation on W.
    v=x[:,-1:]*x[:,:1]
    local=a.avg(v,7)
    trusted=((x[:,2:3]-.18)/.29).clamp(0,1)
    clear=((.82-x[:,6:7])/.39).clamp(0,1)
    return v*local.square()*trusted*clear


def split_gains(ratio,change):
    # Multiply dB odds by moving power between two components at fixed sum.
    before=torch.sigmoid(ratio*(2*a.LOG))
    common=a.db(1.+before*torch.expm1(change*(2*a.LOG)))
    return change-common,-common


def rebalance(wave,hz,source,model):
    z=a.spectrum(wave)
    base=ratios(z,hz)
    x=features(source,base,hz)
    delta,_=model(x)
    safety=protected(x)
    amount=delta*safety
    noise,h1,higher,body,bright=filters(hz)
    shaped=[]
    for k in range(2):
        air,voice=split_gains(base[:,k:k+1],amount[:,k:k+1])
        shaped.append(voice+(air-voice)*noise)
    harmonic,upper=split_gains(base[:,2:],amount[:,2:])
    gain=body*torch.lerp(shaped[0],shaped[1],bright)+h1*harmonic+higher*upper
    # No new oscillator or phase resets. W has already generated the random
    # stream. Redistribute its power before the final nonlinearity.
    diff=a.reconstruct(z*torch.expm1(a.LOG*gain.clamp(-6.,5.)))
    # Match the zero mask exactly on inhalation frames, with an adjacent fade.
    v=x[:,-1:]*x[:,:1]
    edge=-F.max_pool1d(-v,3,1,1)
    window=F.interpolate(edge,scale_factor=400,mode="linear",align_corners=False)
    return wave+diff*window,amount


class Guide:
    def __init__(self,guide,hz,air,device):
        y=audio.resample(guide.mean(1) if guide.ndim==2 else guide,44100,40000)
        n=len(hz)
        wave=torch.as_tensor(audio.fit(y,n*400),device=device)[None,None]
        pitch=torch.as_tensor(hz,device=device)[None]
        features=[]
        # Keep windows overlapping for the network's neighbourhood. All chunks
        # see the same controls when conversion chunks overlap.
        for t in range(0,n,1600):
            l=max(0,t-110)
            r=min(n,t+1710)
            c=context(wave[:,:,l*400:r*400],pitch[:,l:r],air)
            features.append(c[:,:,t-l:t-l+1600])
        idx=torch.from_numpy(np.pad(np.arange(n),150,mode="reflect")).to(device)
        self.cues=torch.cat(features,2).index_select(2,idx)

    def span(self,start,n):
        i=max(0,start-4)
        return self.cues[:,:,i:i+n]
