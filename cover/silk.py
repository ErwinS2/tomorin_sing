"""RVC inference for the natural reference, two isolated controls and a fresh joint model."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import harmonic as h

VERSION = 1
MODES = ("natural","clean","smooth","joint")
FACTORS = ("partial_deltas","periodic_noise","voicing_fades","register_smoothing","joint_dynamics")


def context(hz):
    """A stability mask and continuous register fraction. No changes to the pitch trajectory."""
    pitch = torch.log2(hz.clamp_min(70)/330)
    motion = torch.diff(pitch,dim=1,prepend=pitch[:,:1]).abs()*12
    motion = torch.maximum(motion,F.pad(motion[:,1:],(0,1)))
    return h.stable(hz)/(1+(motion[:,None]/1.55).square()), ((hz[:,None]-280)/350).clamp(0,1)


def smooth_frames(x, confidence, high):
    """Three-frame smoothing blending into seven frames at higher pitches."""
    narrow = F.avg_pool1d(x,3,1,1,count_include_pad=False)
    wide = F.avg_pool1d(x,7,1,3,count_include_pad=False)
    return torch.lerp(x,torch.lerp(narrow,wide,high),confidence*(.54+.37*high))


def fades(hz):
    """Half-cosine on the voiced side of a boundary. Never overwrite a consonant."""
    v = hz>0
    start = v & ~F.pad(v[:,:-1],(1,0),value=True)
    end = v & ~F.pad(v[:,1:],(0,1),value=True)
    t = torch.arange(h.HOP,device=hz.device)/float(h.HOP-1)
    envelope = .5+.5*torch.cos(math.pi*(t/.72).clamp_max(1))
    fade = (1-start[:,:,None]*envelope)*(1-end[:,:,None]*envelope.flip(0))
    return fade.reshape(len(hz),1,-1)


def excitation(src,hz,weights):
    mixed,_,noise = src.l_sin_gen(hz,h.HOP)
    mixed,noise = mixed.transpose(1,2),noise.transpose(1,2)
    w = h.up(weights)
    extra = (h.oscillators(hz)*w[:,1:8]).sum(1,keepdim=True)
    fade = fades(hz)
    # Continue the same noise draw at the unvoiced amplitude through the crossfade.
    ratio = src.sine_amp/(3*src.noise_std)
    original = mixed + .55*w[:,:1]*(mixed-noise) + .4*w[:,8:]*noise + .028*extra
    total = torch.lerp(original,noise*ratio,1-fade)
    return src.l_tanh(src.l_linear(total.transpose(1,2))).transpose(1,2)


def partial_envelope(logits,hz):
    """F0-following partial levels and an upper interharmonic energy estimate."""
    pad = (h.FFT-h.HOP)//2
    frames = F.pad(logits[:,0],(pad,pad)).unfold(1,h.FFT,h.HOP)
    window = torch.hann_window(h.FFT,device=hz.device)
    power = torch.fft.rfft(frames*window).abs().square()
    centers = hz[:,:,None]*torch.arange(1,9,device=hz.device)/25
    bins = centers.round().long()
    bands = sum(power.gather(2,(bins+i).clamp(0,h.FFT//2)) for i in (-1,0,1))
    # Above 9 kHz the first eight harmonics cannot occur at supported F0.
    top = power[:,:,360:561].mean(2,keepdim=True)
    return 10*torch.log10(torch.cat((bands,top),2).transpose(1,2)+.01)


def suppress_spikes(logits,hz,confidence,high):
    """Only penalize rapid peaks, retaining gradual gain changes, vibrato and attacks."""
    db = partial_envelope(logits,hz)
    # Wideband envelope changes are usually syllable dynamics, not roughness.
    total = 10*torch.log10(torch.pow(10.,db[:,:8]/10).sum(1,keepdim=True))
    local = db-total
    residual = local-smooth_frames(local,confidence,high)
    excess = F.relu(residual-(2.0-.8*high))
    return -confidence*excess.clamp_max(6.)*(.55+.24*high)


class Control(nn.Module):
    def __init__(self,joint):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.context = nn.Sequential(nn.Conv1d(198,64,5,padding=2),nn.SiLU(),
                                     nn.Conv1d(64,48,5,padding=4,dilation=2),nn.SiLU())
        self.level = nn.Conv1d(48,1,1)
        self.source = nn.Conv1d(49,9,1)
        self.film = nn.Conv1d(49,192,1)
        self.natural = nn.Conv1d(49,9,1)
        if joint:
            # A separate longer-context predictor; future inference needs only z and F0.
            self.phrase = nn.Sequential(nn.Conv1d(48,32,5,dilation=4,padding=8),nn.SiLU(),
                                        nn.Conv1d(32,2,1))
            self.dynamics = nn.Conv1d(2,192,1,bias=False)
            self.periodicity = nn.Conv1d(49,1,1)
            nn.init.zeros_(self.dynamics.weight)
        for layer in (self.source,self.film,self.natural):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,z,hz,mode):
        v = (hz>0).float()
        p = torch.log2(hz.clamp_min(70)/330.) * v
        slope = torch.diff(p,dim=-1,prepend=p[:,:1]).clamp(-.25,.25)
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
        confidence,high = context(hz)
        dynamics = periodicity = None
        if mode=="joint":
            dynamics = torch.sigmoid(self.phrase(x))
            film = film+.18*gate*torch.tanh(self.dynamics(dynamics-.5))
            periodicity = torch.sigmoid(self.periodicity(hidden))
        if mode in ("smooth","joint"):
            source = smooth_frames(source,confidence,high)
            gains = smooth_frames(gains,confidence,high)
            film = smooth_frames(film,confidence,high)
        if mode in ("clean","joint"):
            # A separate gain for the coherent signal and for the very same noise realization.
            strength = (.35+.65*level) if periodicity is None else (.15+.85*periodicity)
            amount = confidence*strength*(1-.18*high)
            source = torch.cat((source[:,:1]+.23*amount,source[:,1:8],source[:,8:]-.98*amount),1)
            gains = torch.cat((gains[:,:8],gains[:,8:]-1.85*amount),1)
        return level,source,film,gains,gate,confidence,high,dynamics,periodicity


class Decoder(nn.Module):
    def __init__(self,base,joint):
        super().__init__()
        if base.upp!=400 or base.m_source.l_sin_gen.dim!=1:
            raise ValueError("需要 40 kHz RVC v2 F0 底模")
        self.base = base
        self.control = Control(joint)
        self.mode = "joint" if joint else "natural"
        self.supervision = None

    def remove_weight_norm(self):
        self.base.remove_weight_norm()

    def forward(self,x,f0,g=None,n_res=None):
        if (self.mode not in MODES or (self.mode=="joint")!=hasattr(self.control,"phrase") or
                n_res is not None or x.size(-1)!=f0.size(-1)):
            raise ValueError("去毛刺模块档位或输入不符")
        level,src,film,gains,gate,conf,high,dyn,period = self.control(x,f0,self.mode)
        smooth = self.mode in ("smooth","joint")
        b = self.base
        osc = (excitation if smooth else h.excitation)(b.m_source,f0,src)
        x = b.conv_pre(x*(1.+film))
        if g is not None:
            x = x+b.cond(g)
        for i,(ups,conv) in enumerate(zip(b.ups,b.noise_convs,strict=True)):
            x = ups(F.leaky_relu(x,b.lrelu_slope))+conv(osc)
            start = i*b.num_kernels
            xs = b.resblocks[start](x)
            for j in range(1,b.num_kernels):
                xs = xs+b.resblocks[start+j](x)
            x = xs/b.num_kernels
        logits = b.conv_post(F.leaky_relu(x))
        if smooth:
            gains = gains+suppress_spikes(logits,f0,conf,high)
        if self.training:
            self.supervision = (level,src,gains,f0,gate,conf,high,dyn,period)
        return torch.tanh(h.synthesize(logits,f0,gains,gate))


def attach(net,joint=True):
    if getattr(net,"conditioning",None)!="pitch" or hasattr(net.dec,"control"):
        raise ValueError("需要尚未扩展的清浊主干")
    net.dec = Decoder(net.dec,joint)
    return net


def load_synth(path,device,mode):
    from cover import conditioner
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    ckpt = torch.load(path,map_location="cpu",weights_only=True)
    joint = mode=="joint"
    if (mode not in MODES or ckpt.get("version")!="v2" or ckpt.get("f0")!=1 or
            ckpt["config"][-1]!=40000 or (joint and ckpt.get("silk_version")!=VERSION) or
            (not joint and ckpt.get("harmonic_version")!=h.VERSION)):
        raise ValueError("解码模型与档位不匹配")
    net = SynthesizerTrnMs768NSFsid(*ckpt["config"],is_half=False)
    conditioner.attach(net,conditioner.mode_from(ckpt))
    attach(net,joint)
    del net.enc_q
    weights = ckpt["weight"]
    if not joint:
        # Archive 03 combined both modes in a single file. Only import the natural branch.
        weights = {k:v for k,v in weights.items() if not k.startswith("dec.control.rich.")}
    net.load_state_dict(weights,strict=True)
    net.remove_weight_norm()
    net.dec.mode = mode
    return net.eval().to(device),40000


def load_voice(path,index,device,rate,mode):
    from cover import voice
    if rate!=.52:
        raise ValueError("去毛刺实验固定使用 52% 检索")
    net,sr = load_synth(path,device,mode)
    return voice.load_hubert(device),net,sr,voice.Retrieval(index)
