"""Register experts inside the final 40 kHz vocal tract, before the two air paths.

All corrections are in dB, use the generated phase and have bounded support.
Zero target F0 and the extreme register use the original expert unchanged.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from cover import air14 as a
from cover.range21_bank import smooth, mask

KNOTS=(80,180,280,400,550,730,950,1250,1650,2100,2700,3400,4400,5800,7700,10200,13700,17000)
N=len(KNOTS)
CHANNELS=N+9+7
OUT=N+7
VERSION=1

def describes(p,hz):
    # Continuous windows follow the *generated* fundamentals, no pitch correction.
    f=torch.arange(801,device=p.device)[None,:,None]*25.
    h=hz[:,None].clamp_min(70.)
    o=(f/h).round().clamp_min(1.)
    bw=(.184*h).clamp(45.,76.)+.0018*f
    line=smooth((1.45-(f-h*o).abs()/bw)/.84)*(hz[:,None]>0.)
    bands=((o==1)*line,((o>=2)&(o<=3))*line,((o>=4)&(o<=6))*line)
    hiss=(1.-line)*smooth((f-2700.)/1250.)*smooth((16500.-f)/2000.)
    top=smooth((f-3700.)/1400.)*smooth((16500.-f)/2200.)
    return bands,hiss,top

def profile(p,hz,bands,hiss,top):
    total=p.sum(1,keepdim=True).clamp_min(1e-6)
    shares=[(p*x).sum(1,keepdim=True) for x in (*bands,hiss,top)]
    groups=torch.cat([a.basis(p,KNOTS)@p,*shares],dim=1)
    return a.db(groups/total).clamp(-57.,0.)

def control(z,hz,detail):
    p=z.abs().square()
    bands,hiss,top=describes(p,hz)
    desc=profile(p,hz,bands,hiss,top)
    d=F.avg_pool1d(detail,2,2)
    q=desc[:,N+3:N+4]
    pch=(hz[:,None].clamp_min(75.)/350.).log2().clamp(-2.,2.)
    impulse=((q-a.avg(q,11))/12.).clamp(-1.,1.)
    x=torch.cat([d,(desc+23.)/22.,pch,impulse],1)
    return x,desc,p,bands,hiss,top

class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        last=CHANNELS
        for dil in (1,2,4,8):
            layers.extend([nn.Conv1d(last,48,3,dilation=dil,padding=dil),nn.SiLU()])
            last=48
        self.encode=nn.Sequential(*layers)
        self.route=nn.Conv1d(48,3,1)
        self.parts=nn.ModuleList([nn.Sequential(nn.Conv1d(48,32,3,padding=1),nn.SiLU(),
                                nn.Conv1d(32,OUT,1)) for _ in range(3)])
        for m in (self.route,*(b[-1] for b in self.parts)):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.amount=1.
        self.off=frozenset()

    def predict(self,x,hz):
        ctx=self.encode(x)
        low=smooth((365.-hz[:,None])/156.)
        upper=smooth((hz[:,None]-388.)/199.)
        logits=(torch.cat((low,1.-low-upper,upper),1)+.025).log()
        routes=(logits+.95*self.route(ctx).tanh()).softmax(1)
        u=sum(routes[:,i:i+1]*expert(ctx) for i,expert in enumerate(self.parts))
        return u.tanh(),routes

    def shape(self,hz,x,desc,p,bands,hiss,top):
        y,distribution=self.predict(x,hz)
        onset=x[:,4:5]
        active=x[:,1:2]
        fric=x[:,3:4]
        # Fricatives and the aspirated front of an onset need a much higher noise floor.
        guard=F.max_pool1d(fric,5,1,2)
        gate=mask(hz)*active
        breath=smooth((guard-.15)/.65)
        clarity=(1.-.86*breath)*(1.-.18*onset)
        if "air" in self.off: clarity=torch.ones_like(clarity)
        form=a.avg(y[:,:N],9)
        form=(form-form.mean(1,keepdim=True))*1.35
        env=(a.basis(p,KNOTS).T@form)
        v=y[:,N:]
        reg=smooth((hz[:,None]-420.)/260.)
        h1,h23,h46=bands
        # Modest acoustic priors leave the decoder free to choose the balance of H1 vs H2/H3.
        core=(1.-.40*reg)*((1.8+1.3*v[:,:1])*h1+(1.7+1.25*v[:,1:2])*h23
                            +(.55+.9*v[:,2:3])*h46)
        noise=desc[:,N+3:N+4]
        excess=smooth((noise+42.)/19.)
        spikes=smooth((noise-a.avg(noise,11)+.5)/6.)
        risk=(.25+.75*excess)*(.72+.28*spikes)
        dehiss=-(3.65+2.1*v[:,3:4]+(.9+.9*v[:,4:5])*onset)*risk*hiss
        articulation=top*onset*(.50*v[:,5:6]+.24*breath)
        air=(top-hiss)*(.55*v[:,6:7])*breath
        if "formants" in self.off:env=0.
        if "partials" in self.off:core=0.
        if "gap" in self.off:dehiss=0.
        if "attack" in self.off:articulation=0.
        db=(clarity*(env+core+dehiss)+articulation+air)*gate*self.amount
        # Compensate changes of broadband power within each frame. Never match the guide's level.
        den=p.sum(1,keepdim=True).clamp_min(1.e-6)
        rms=a.db(((2*a.LOG*db).exp()*p).sum(1,keepdim=True).clamp_min(1.e-6)/den)
        return (db-rms).clamp(-6.8,3.6),distribution

    def forward(self,raw,hz,detail):
        z=a.spectrum(raw)
        fields=control(z,hz,detail)
        db,_=self.shape(hz,*fields)
        change=a.reconstruct(z*torch.expm1(db*a.LOG))
        # Overlap-add can cross the border of an unvoiced or high note.
        intact=F.interpolate(mask(hz),size=raw.size(-1),mode="linear",align_corners=False)
        return raw+change*intact

