"""RVC v2 40k decoder with register-dependent excitation and harmonic synthesis."""
import math
import torch
from torch import nn
from torch.nn import functional as F

VERSION = 1
HOP, FFT, PARTIALS = 400, 1600, 8


def stable(hz):
    v = ((hz >= 70) & (hz <= 1050)).float()[:,None]
    inner = F.avg_pool1d(v,3,1,1) == 1
    return inner * F.avg_pool1d(v,7,1,3).square()


def up(x):
    return F.interpolate(x,scale_factor=HOP,mode="linear",align_corners=False)


def oscillators(hz, sr=40000):
    """Match RVC's wrapped phase at every hop without advancing its RNG."""
    t = torch.arange(1,HOP+1,device=hz.device)
    rad = hz[:,:,None] / sr * t
    turns = torch.fmod(rad[:,:,-1:]+.5,1.)-.5
    phase = rad + F.pad(turns.cumsum(1).fmod(1.),(0,0,1,-1))
    order = torch.arange(2,PARTIALS+1,device=hz.device)
    return torch.sin(2*math.pi*(phase.reshape(len(hz),1,-1)*order[None,:,None]))


class Control(nn.Module):
    """Local dynamics prediction, register conditioning and two independent output heads."""
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.context = nn.Sequential(nn.Conv1d(198,64,5,padding=2),nn.SiLU(),
                                     nn.Conv1d(64,48,5,padding=4,dilation=2),nn.SiLU())
        self.level = nn.Conv1d(48,1,1)
        self.source = nn.Conv1d(49,9,1)
        self.film = nn.Conv1d(49,192,1)
        self.natural = nn.Conv1d(49,9,1)
        self.rich = nn.Sequential(nn.Conv1d(49,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,9,1))
        # Start at the exact pretrained forward pass. All hidden layers use fresh weights.
        for layer in (self.source,self.film,self.natural,self.rich[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, z, hz):
        v = (hz>0).float()
        p = torch.log2(hz.clamp_min(70)/330.) * v
        slope = torch.diff(p,dim=-1,prepend=p[:,:1]).clamp(-.25,.25)
        centers = p.new_tensor([-.65,0.,.75])[None,:,None]
        register = torch.softmax(-5*(p[:,None]-centers).square(),dim=1)*v[:,None]
        normalized = self.norm(z.transpose(1,2)).transpose(1,2)
        h = self.context(torch.cat((normalized,register,p[:,None],v[:,None],slope[:,None]),1))
        level = torch.sigmoid(self.level(h))
        hidden = torch.cat((h,level),1)
        gate = stable(hz)
        return (level, gate*torch.tanh(self.source(hidden)),
                .15*gate*torch.tanh(self.film(hidden)),
                2*torch.tanh(self.natural(hidden)), 8*torch.tanh(self.rich(hidden)), gate)


def excitation(src, hz, weights):
    """Retain one noise realization. The seven additional partials share H1 phase."""
    mixed,_,noise = src.l_sin_gen(hz,HOP)
    mixed,noise = mixed.transpose(1,2),noise.transpose(1,2)
    w = up(weights)
    over = (oscillators(hz)*w[:,1:8]).sum(1,keepdim=True)
    total = mixed + .55*w[:,:1]*(mixed-noise) + .4*w[:,8:]*noise + .028*over
    return src.l_tanh(src.l_linear(total.transpose(1,2))).transpose(1,2)


def synthesize(logits,hz,gains,gate):
    """Trainable pre-tanh synthesis, preserving phase. Blend only the residual.

    Each bin follows the closest harmonic within a pitch-dependent bandwidth.
    Remaining energy has a separate gain. Hann overlap-add is centered on each
    10 ms frame. The last sample-level gate protects unvoiced segments exactly.
    """
    n = logits.shape[-1]
    pad = (FFT-HOP)//2
    frames = F.pad(logits[:,0],(pad,pad)).unfold(1,FFT,HOP)
    window = torch.hann_window(FFT,device=hz.device)
    spec = torch.fft.rfft(frames*window)
    freq = torch.arange(FFT//2+1,device=hz.device)*25.
    pitch = hz[:,:,None].clamp_min(70.)
    k = (freq/pitch).round()
    width = (.15*pitch).clamp(36.,86.)
    w = torch.exp(-.5*((freq-k*pitch)/width).square())*((k>=1)&(k<=8))
    # Only the learned network provides gains. No preset EQ is applied at inference.
    g = gains.transpose(1,2)
    peaks = g.gather(2,(k.long()-1).clamp(0,7))
    delta = torch.expm1((math.log(10.)/20.)*torch.lerp(g[:,:,8:],peaks,w))
    diff = torch.fft.irfft(spec*delta,n=FFT)*window
    # sum of four shifted squared periodic Hann windows = 1.5
    residual = F.fold(diff.transpose(1,2),(1,n+2*pad),(1,FFT),stride=(1,HOP))
    return logits + residual[:,0,:,pad:pad+n]*up(gate)/1.5


class HarmonicDecoder(nn.Module):
    def __init__(self, base):
        super().__init__()
        if base.upp!=HOP or base.m_source.l_sin_gen.dim!=1:
            raise ValueError("多谐波解码器需要 40 kHz 单基频底模")
        self.base = base
        self.control = Control()
        self.mode = "natural"
        self.supervision = None

    def remove_weight_norm(self):
        self.base.remove_weight_norm()

    def forward(self,x,f0,g=None,n_res=None):
        if n_res is not None or x.shape[-1]!=f0.shape[-1] or self.mode not in ("natural","rich"):
            raise ValueError("多谐波解码帧或音色档位错误")
        level,source,film,natural,rich,gate = self.control(x,f0)
        base = self.base
        osc = excitation(base.m_source,f0,source)
        x = base.conv_pre(x*(1.+film))
        if g is not None:
            x = x + base.cond(g)
        for i,(ups,conv) in enumerate(zip(base.ups,base.noise_convs,strict=True)):
            x = ups(F.leaky_relu(x,base.lrelu_slope)) + conv(osc)
            start = i*base.num_kernels
            xs = base.resblocks[start](x)
            for j in range(1,base.num_kernels):
                xs = xs + base.resblocks[start+j](x)
            x = xs/base.num_kernels
        logits = base.conv_post(F.leaky_relu(x))
        if self.training:
            self.supervision = (level,source,natural,rich,f0,gate)
        gains = natural if self.mode=="natural" else natural+rich
        return torch.tanh(synthesize(logits,f0,gains,gate))


def attach(net):
    if getattr(net,"conditioning",None)!="pitch" or isinstance(net.dec,HarmonicDecoder):
        raise ValueError("需要未扩展的清浊主干")
    net.dec = HarmonicDecoder(net.dec)
    return net


def load_synth(path,device,mode="natural"):
    from cover import conditioner
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    state = torch.load(path,map_location="cpu",weights_only=True)
    if (state.get("harmonic_version")!=VERSION or state.get("version")!="v2" or
            state.get("f0")!=1 or state["config"][-1]!=40000 or mode not in ("natural","rich")):
        raise ValueError("多谐波模型或档位不匹配")
    net = SynthesizerTrnMs768NSFsid(*state["config"],is_half=False)
    conditioner.attach(net,conditioner.mode_from(state))
    attach(net)
    del net.enc_q
    net.load_state_dict(state["weight"],strict=True)
    net.remove_weight_norm()
    net.dec.mode=mode
    return net.eval().to(device), 40000


def load_voice(path,index,device,rate,mode):
    from cover import voice
    if rate!=.52:
        raise ValueError("多谐波实验使用 52% 检索")
    net,sr = load_synth(path,device,mode)
    return voice.load_hubert(device),net,sr,voice.Retrieval(index)
