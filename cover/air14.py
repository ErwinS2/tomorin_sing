"""W. Independent aperiodic decoder conditioned only on coarse, real-valued controls."""
import math
import torch
from torch import nn
from torch.nn import functional as F

SR, HOP, FFT = 40000, 400, 1600
KNOTS=(0,175,300,475,700,950,1250,1600,2000,2450,3000,3600,4300,5100,
       6000,7050,8300,9800,11500,13500,15500,17500,20000)
COARSE=(0,400,1000,2000,3500,5800,8500,12000,17000)
CONTROL=9+len(COARSE)
LOG=math.log(10.)/20.


def avg(x,n):
    return F.avg_pool1d(x,n,1,n//2,count_include_pad=False)


def db(p):
    return p.clamp_min(1.e-14).log()*(.5/LOG)


def spectrum(wave):
    if wave.ndim!=3 or wave.size(1)!=1 or wave.size(-1)%HOP or wave.size(-1)<800:
        raise ValueError("需要整帧的 40 kHz 单声道输入")
    chunks=F.pad(wave[:,0],(600,600),mode="reflect").unfold(1,FFT,HOP)
    win=torch.hann_window(FFT,device=wave.device)
    return torch.fft.rfft(chunks*win).transpose(1,2)


def reconstruct(z):
    w=torch.hann_window(FFT,device=z.device)
    a=torch.fft.irfft(z.transpose(1,2))
    def fold(x):
        y=F.fold(x.transpose(1,2),(1,a.size(1)*HOP+1200),(1,FFT),stride=(1,HOP))
        return y[:,:,0,600:-600]
    return fold(a*w)/fold(w.square().expand(1,a.size(1),-1)).clamp_min(.01)


def basis(x,knots=KNOTS):
    centers=x.real.new_tensor(knots)
    freq=torch.arange(FFT//2+1,device=x.device)*25.
    delta=centers[:,None]-freq
    steps=torch.diff(centers)
    widths=torch.where(delta>0,F.pad(steps,(1,0),value=1)[:,None],
                       F.pad(steps,(0,1),value=1)[:,None])
    return (1.-delta.abs()/widths).clamp_min(0.)


def harmonic(hz):
    f=torch.arange(FFT//2+1,device=hz.device)[None,:,None]*25.
    h=hz[:,None].clamp_min(65.)
    distance=(f-(f/h).round().clamp_min(1.)*h).abs()
    width=(.22*h).clamp(40,68)+.003*f
    return ((1.4-distance/width)/.66).clamp(0.,1.)*(hz[:,None]>0)


def controls(wave,hz,*,teacher=False):
    """Real 10 ms features, before pitch shift. No reference phase enters synthesis."""
    p=spectrum(wave).abs().square()
    if p.shape[2]!=hz.shape[1]: raise ValueError("时间轴不一致")
    tot=p.sum(1,keepdim=True).clamp_min(1.e-9)
    level=db(tot/(FFT*FFT*.1875))
    peak=F.max_pool1d(level,101,1,50)
    v=(hz>0).float()[:,None]
    ac=torch.fft.irfft(p.transpose(1,2))
    period=(ac[:,:,45:530].amax(-1)/ac[:,:,0].clamp_min(1.e-9)).clamp(0,1)[:,None]
    whiten=p[:,14:320].clamp_min(1.e-10)
    flat=(whiten.log().mean(1,keepdim=True).exp()/whiten.mean(1,keepdim=True)).clamp(0,1)
    diff=torch.diff(level,dim=-1,prepend=level[:,:,:1])
    mass=(basis(p,COARSE)@p)/tot
    share=db(p[:,160:560].sum(1,keepdim=True)/tot)
    cues=torch.cat((v,avg(v,9),period,flat.sqrt(),(level-peak).clamp_min(-48)/32,
                    (diff/12).clamp(-1,1),((share+18)/18).clamp(-2,1),
                    (hz[:,None].clamp_min(75)/320.).log2()*v,
                    ((level-level.amax(2,keepdim=True))/45).clamp(-1.5,0.),
                    ((db(mass)+18)/24).clamp(-2,1)),1)
    if not teacher:return cues
    # Estimate a natural noise colour without rewarding isolated harmonics.
    band=basis(p)
    mask=1.-.992*harmonic(hz)
    floor=(band@(p*mask))/(band@mask).clamp_min(.01)
    ratio=floor/floor.amax(1,keepdim=True).clamp_min(1.e-9)
    target=db(ratio).clamp(-60,0)
    return cues,target,level


class Decoder(nn.Module):
    """Temporal network with a state head and a separately predicted noise filter."""
    def __init__(self):
        super().__init__()
        self.inp=nn.Conv1d(CONTROL,48,1)
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(48,48,5,padding=2*d,dilation=d),
                      nn.SiLU(),nn.Conv1d(48,48,1)) for d in (1,2,4,2,1))
        self.state=nn.Conv1d(48,3,1)
        self.air=nn.Sequential(nn.Conv1d(51,64,3,padding=1),nn.SiLU(),nn.Conv1d(64,len(KNOTS),1))

    def forward(self,x):
        h=self.inp(x)
        for branch in self.blocks:h=h+.5*branch(h)
        logits=self.state(h)
        colour=self.air(torch.cat((h,logits.sigmoid()),1))
        return logits,colour*15.-19.
