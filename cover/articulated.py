"""Arch 06. Articulation, continuous excitation and independent source-envelope corrections.

All frame controls use the existing 100 Hz RVC grid or twice that rate. No guide waveform
or complex guide spectrum is supplied to the decoder. Residual heads start at zero.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

from cover import harmonic as h,silk,silk_ab
from cover.performance import Performance,Controls,gather,SEGMENT
from cover.phase_source import excite,frame_phase,antialias_tanh

FACTORS=("subphoneme","dual_residual","continuous_phase","envelope","bandlimited_tanh",
         "prior_consistency","event_sampling")
VERSION=1


@dataclass(frozen=True)
class Switches:
    timing: bool=True
    consonant: bool=True
    phase: bool=True
    resonance: bool=True
    antialias: bool=True


def stft5(x):
    """12.8 ms windows centred on each 5 ms frame, at 40 kHz."""
    n=x.shape[-1]
    if x.ndim!=3 or x.shape[1]!=1 or n%200 or n<400:
        raise ValueError("波形必须以 5 ms 为单位")
    w=torch.hann_window(512,device=x.device,dtype=x.dtype)
    frames=F.pad(x[:,0],(156,156),mode="reflect").unfold(-1,512,200)
    return torch.fft.rfft(frames*w).transpose(1,2)


def istft5(z):
    w=torch.hann_window(512,device=z.device,dtype=z.real.dtype)
    frames=torch.fft.irfft(z.transpose(1,2),n=512)
    def fold(x):
        y=F.fold(x.transpose(1,2),(1,frames.shape[1]*200+312),(1,512),stride=(1,200))
        return y[:,:,0,156:-156]
    return fold(frames*w)/fold(w.square().expand(1,z.size(-1),-1)).clamp_min(.01)


def db(p):
    return (10./math.log(10))*p.clamp_min(1.e-12).log()


def envelope(z,voiced):
    """Band energies relative to the same signal's nearest strong vowel region."""
    p=z.abs().square()/(512*96)
    energy=p.sum(1,keepdim=True)
    ref=F.max_pool1d(energy*(.12+.88*voiced),45,1,22)
    ref=ref.clamp_min(1.e-9)
    bands=torch.cat([p[:,a:b].sum(1,keepdim=True) for a,b in
                     ((1,10),(10,25),(25,51),(51,90),(90,180))],1)
    return db(bands)-db(ref),db(energy)-db(ref),db(energy)


@torch.no_grad()
def details(wave,hz):
    """Return only timing, relative energy and frication cues. Shape [B,9,2*T]."""
    if wave.ndim==2:wave=wave[:,None]
    if wave.shape!=(len(hz),1,hz.shape[1]*400):
        raise ValueError("5 ms 发音提示与 10 ms 音高错位")
    v=(hz>0).float()[:,None].repeat_interleave(2,-1)
    levels,env,absolute=envelope(stft5(wave),v)
    active=((absolute-absolute.amax(-1,keepdim=True).clamp_min(-45)+48)/20).clamp(0,1)
    def past(x,k):
        return F.pad(x,(k,0),mode="replicate")[:,:,:x.shape[-1]]
    # A short, bright noisy attack can still have a nonzero RMVPE estimate.
    air=((levels[:,3:].amax(1,keepdim=True)-env+24)/18).clamp(0,1)
    flux=((env-past(env,5))/12).clamp(-1,1)
    delta=(v-past(v,1)).relu()
    near=F.max_pool1d(delta,51,1,25)
    rise=F.max_pool1d(flux.relu(),13,1,6)
    transient=active*torch.maximum(near,rise)
    edge=active*torch.maximum(air,1.-v)*torch.maximum(near,rise)
    return torch.cat((v,active,flux,air,transient,edge,env.clamp(-55,8)/50,
                      levels[:,3:].clamp(-60,6)/60),1)


def blur(x,n=5):
    return F.avg_pool1d(x,n,1,n//2,count_include_pad=False)


class Articulation(nn.Module):
    """Two independent residual decoders, plus a smooth low/formant envelope."""
    def __init__(self):
        super().__init__()
        self.detail=nn.Sequential(nn.Conv1d(7,32,5,padding=2),nn.SiLU(),
                                  nn.Conv1d(32,24,5,padding=4,dilation=2),nn.SiLU())
        self.context=nn.Conv1d(192,24,1)
        def branch(count):
            return nn.Sequential(nn.Conv1d(48,24,3,padding=1),nn.SiLU(),nn.Conv1d(24,count,1))
        self.consonant=branch(5)
        self.vowel=branch(5)
        self.resonance=branch(5)
        for mod in (self.consonant,self.vowel,self.resonance):
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)
        freq=torch.fft.rfftfreq(512,1/40000)
        def smooth(center,width):
            return torch.sigmoid((freq-center)/width)
        steps=[smooth(c,w) for c,w in [(720,100),(1900,230),(3900,270),(7000,420)]]
        bank=torch.stack([1-steps[0],*(a-b for a,b in zip(steps,steps[1:])),steps[-1]])
        self.register_buffer("bank",bank*(1.-smooth(15200,740)),persistent=False)

    def forward(self,raw,z,detail,switch):
        # Do not pass the guide's high-band levels into the learned prediction heads.
        voiced,active,flux,air,onset,edge,_=detail[:,:7].split(1,1)
        local=F.interpolate(self.context(z),scale_factor=2,mode="linear",align_corners=False)
        hidden=torch.cat((self.detail(detail[:,:7]),local),1)
        cv=blur((1.-voiced*(1.-air*onset))*active,3)
        vowel=blur(voiced*(1.-air*onset)*active,3)
        correction=z.new_zeros((len(z),5,hidden.shape[-1]))
        if switch.consonant:
            correction=2.5*cv*torch.tanh(self.consonant(hidden))+1.5*vowel*torch.tanh(self.vowel(hidden))
        if switch.resonance:
            # Smooth absolute-frequency formant envelope, separate from harmonic gains.
            resonance=blur(torch.tanh(self.resonance(hidden)),17)
            correction=correction+1.6*vowel*(resonance-resonance.mean(1,keepdim=True))
        spec=stft5(raw)
        if switch.consonant:
            # Correct the local balance only where an attack is present; do not copy
            # timbre, pitch, phase, or overwrite a genuinely bright consonant.
            generated=envelope(spec,voiced)[0][:,3:]
            ceiling=F.max_pool1d(detail[:,7:]*60,5,1,2)
            excess=(generated-ceiling-2.).relu().clamp_max(10.)
            # Give room to the aspirated stop below 7 kHz. More protection above it.
            limit=excess.new_tensor([.36,.78])[None,:,None]
            cut=blur(limit*excess*edge,3)
            correction=correction-F.pad(cut,(0,0,3,0))
        gain=self.bank.T@correction
        # Synthesize only the correction so zero settings are numerically transparent.
        return raw+istft5(spec*torch.expm1(gain*(math.log(10)/20.))),correction


class ArticulatedVoice(Performance):
    """A separate experimental generator. Never changes the C/D inference path."""
    def __init__(self,trunk):
        super().__init__(trunk)
        self.phones=Articulation()

    def content(self,phone,detail,switch):
        # Interpolate repeated HuBERT centres only around attacks, never introduce a delay.
        if not switch.timing:return phone
        n=phone.size(1)
        data=F.interpolate(phone[:,::2].transpose(1,2),size=2*((n+1)//2),
                           mode="linear",align_corners=False)[:,:,:n].transpose(1,2)
        amount=F.avg_pool1d(detail[:,4:5],2,2).transpose(1,2)
        return torch.lerp(phone,data,.85*amount)

    def decode_detail(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,
                      switch,starts=None):
        valid=torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None]
        z=z*valid[:,None]
        hz=hz*valid
        local,path,confidence=self.curves(z,hz,phone,lengths,acoustic,cues,controls)
        def crop(x):
            return gather(x,starts,SEGMENT)
        level,src,film,gains,gate,conf,high,dyn,period=map(crop,local)
        f0=crop(hz[:,None])[:,0]
        phase=crop(initial[:,None])[:,0]
        fine=detail if starts is None else gather(detail,starts*2,SEGMENT*2)
        state=crop(path.state)
        gains=gains+crop(path.gains)
        b=self.trunk.dec.base
        if switch.phase:
            osc=excite(self.air,b.m_source,f0,src,state,fine[:,4:5],phase,strength=controls.source)
        else:
            osc=self.air(b.m_source,f0,src,state,strength=controls.source)
        segment=crop(z)
        x=b.conv_pre(segment*(1.+film))+b.cond(speaker)
        for i,(ups,conv) in enumerate(zip(b.ups,b.noise_convs,strict=True)):
            x=ups(F.leaky_relu(x,b.lrelu_slope))+conv(osc)
            k=i*b.num_kernels
            xs=b.resblocks[k](x)
            for j in range(1,b.num_kernels):
                xs=xs+b.resblocks[k+j](x)
            x=xs/b.num_kernels
        logits=b.conv_post(F.leaky_relu(x))
        gains=gains+silk.suppress_spikes(logits,f0,conf,high)
        raw=h.synthesize(logits,f0,gains,gate)
        raw=raw*torch.exp(h.up(crop(path.gain_db))*(math.log(10)/20))
        if switch.consonant or switch.resonance:
            raw,curves=self.phones(raw,segment,fine,switch)
        else:
            curves=raw.new_zeros((len(hz),5,fine.size(-1)))
        y=antialias_tanh(raw) if switch.antialias else torch.tanh(raw)
        protect=1.-.72*controls.source*state[:,1:2]
        y=silk_ab.soften_gaps(y,f0,crop(confidence)*protect)
        return y,(level,src,gains,f0,gate,conf,high,dyn,period),path,curves

    def prior(self,mu,logs,mask,g,detail,scale,switch):
        if switch.timing:
            activity=F.avg_pool1d(detail[:,5:6],2,2)
            scale=scale*(1.-.60*blur(activity,3))
        zp=(mu+torch.exp(logs)*torch.randn_like(mu)*scale)*mask
        return self.trunk.flow(zp,mask,g=g,reverse=True)*mask

    @torch.inference_mode()
    def perform(self,phone,lengths,pitch,hz,sid,*,acoustic,cues,controls,noise_scale,
                detail,initial,switch):
        phone=self.content(phone,detail,switch)
        g=self.trunk.emb_g(sid).unsqueeze(-1)
        mu,logs,mask=self.trunk.enc_p(phone,pitch,lengths,acoustic=acoustic)
        z=self.prior(mu,logs,mask,g,detail,noise_scale,switch)
        y,_,path,_=self.decode_detail(z,hz,phone,lengths,g,acoustic,cues,controls,
                                    detail,initial,switch)
        return y,path

    def forward(self,phone,lengths,pitch,hz,spec,sid,acoustic,cues,selector,*,detail,
                switch=Switches(),consistency=True):
        net=self.trunk
        phone=self.content(phone,detail,switch)
        speaker=net.emb_g(sid).unsqueeze(-1)
        mu,logs,mask=net.enc_p(phone,pitch,lengths,acoustic=acoustic)
        z,_,logq,y_mask=net.enc_q(spec,lengths,g=speaker)
        zp=net.flow(z,y_mask,g=speaker)
        starts=selector(torch.rand([len(z)]).to(z.device),lengths-SEGMENT+1)
        args=(hz,phone,lengths,speaker,acoustic,cues,Controls(),detail,frame_phase(hz),switch,starts)
        output,aux,path,curves=self.decode_detail(z,*args)
        main=(output,starts,y_mask,(zp,mu,logs,logq),aux,path)
        if not consistency:return main,None,curves
        generated=self.prior(mu,logs,mask,speaker,detail,.66666,switch)
        alternate=self.decode_detail(generated,*args)[0]
        return main,alternate,curves
