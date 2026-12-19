"""Plan the original full F0 trajectory before the unchanged RVC chunking path."""
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import torch
from cover import audio, voice, silk, silk_ab, phrase_plan, conditioner
from cover.performance import Controls, Performance, VERSION, FACTORS, SEGMENT


def frozen_preview(model,index,device,rate=.52):
    """Read D without updating it. Newly allocated learnable residuals start at zero."""
    hubert,trunk,sr,retrieval = silk.load_voice(model,index,device,rate,"joint")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        net = Performance(trunk).to(device).eval().requires_grad_(False)
    return hubert,net,sr,retrieval


def load_trained(path,device):
    """Load only a future independently trained model. Reject preview and legacy formats."""
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    row = torch.load(path,map_location="cpu",weights_only=True)
    cfg = row.get("config",[])
    if (row.get("performance_version")!=VERSION or row.get("version")!="v2" or
        row.get("f0")!=1 or row.get("factors")!=list(FACTORS) or len(cfg)!=18 or
        cfg[-1]!=40000 or cfg[1]!=SEGMENT or conditioner.mode_from(row)!="pitch"):
        raise ValueError("需要独立训练的声源与乐句模型")
    trunk = SynthesizerTrnMs768NSFsid(*cfg,is_half=False)
    conditioner.attach(trunk,"pitch")
    silk.attach(trunk)
    del trunk.enc_q
    net = Performance(trunk)
    net.load_state_dict(row["weight"],strict=True)
    trunk.remove_weight_norm()
    return net.eval().to(device),40000


class PlannedVoice:
    """Bind an immutable full-song plan to one call to voice.convert.

    The historical converter keeps 150 frames of mirrored context and a four-frame
    overlap at each cut. Verify the pitch grid every time rather than matching on
    F0 values, which can be identical on adjacent sustained notes.
    """
    conditioning = "pitch"

    def __init__(self,net,controls,cues,shifted,cuts):
        if (len(cues)!=len(shifted) or len(cuts)<2 or cuts[0]!=0 or cuts[-1]!=len(cues)
                or any(a>=b for a,b in zip(cuts,cuts[1:]))):
            raise ValueError("乐句与分块不对应")
        self.net,self.controls = net,controls
        self.cues = np.pad(cues,((150,150),(0,0)),mode="reflect")
        self.expected = np.pad(shifted,150,mode="reflect")
        self.offsets = [max(0,k-4) for k in cuts[:-1]]
        self.index = 0

    def infer(self,phone,lengths,pitch,f0,sid,*,acoustic,noise_scale=.66666):
        a = self.offsets[self.index]
        self.index+=1
        b = a+f0.shape[1]
        if (b>len(self.cues) or not torch.equal(f0[0],torch.from_numpy(self.expected[a:b]).to(f0))):
            raise ValueError("当前 RVC 分块已与全曲控制帧错位")
        cues = torch.from_numpy(self.cues[a:b])[None].to(f0)
        return self.net.infer(phone,lengths,pitch,f0,sid,acoustic=acoustic,cues=cues,
                              controls=self.controls,noise_scale=noise_scale)


def convert(x,pitch,cuts,plan,device,rate,count,progress,*,loaded,controls=Controls(),feature_cache=None):
    if plan.get("phrasing",False):
        raise ValueError("整句规划和旧乐句修饰不能重复改变 F0")
    if loaded[2]!=40000 or not isinstance(loaded[1],Performance):
        raise ValueError("需要 40 kHz 声源与乐句模型")
    factor = 2**(plan["rvc_semitones"]/12)
    original = pitch*factor
    # With expression off, the learned source branch sees the neutral training cues.
    release=controls.release if controls.expression else 1.
    modified,cues = phrase_plan.plan(original,vibrato=controls.vibrato*controls.expression,
                                     release=release)
    # Preserve the exact input on untouched frames, including when comparing sources.
    guide = np.where(modified==original,pitch,modified/factor).astype(np.float32)
    delta = 1200*np.log2(np.maximum(1.,modified)/np.maximum(1.,original))
    binding = PlannedVoice(loaded[1],controls,cues,guide*factor,cuts)
    bundle = (loaded[0],binding,*loaded[2:])
    y = voice.convert(x,guide,cuts,plan,device,rate,count,progress,loaded=bundle,
                      feature_cache=feature_cache)
    if binding.index!=len(binding.offsets):
        raise ValueError("乐句分块数目不一致")
    plan["performance"]=dict(source=controls.source,expression=controls.expression,
        guide_weight=controls.guide_weight,release=release,vibrato=controls.vibrato,
        vibrato_frames=int(np.count_nonzero(abs(delta)>.1)),
        max_cents=float(abs(delta).max(initial=0)),tail_frames=int(np.count_nonzero(cues[:,2]>.1)))
    return y


def ride(source,y,controls=Controls()):
    """Reduce only guide following. Keep D's rest suppression and global loudness match."""
    if controls.guide_weight==.74:
        return audio.ride_voice(source,y)
    if source.ndim!=2 or y.shape!=(len(source),) or len(y)<audio.SR//2:
        raise ValueError("目标人声和导唱时长不匹配或过短")
    sr=audio.SR
    out=signal.sosfiltfilt(signal.butter(2,62,"high",fs=sr,output="sos"),y).astype("f")
    a=audio.rms10(np.sqrt(np.mean(source**2,axis=1)))
    b=audio.rms10(out)
    anchor=max(float(np.percentile(a,97)),.1*float(a.max()))
    active=a>anchor*.055
    if not np.any(active) or np.max(b[active])<1.e-6:
        raise ValueError("未生成可用的人声")
    a0,b0=np.median(a[active]),np.median(b[active])
    scale=a0/max(b0,1.e-6)
    ratio=np.sqrt((gaussian_filter1d(a*a,9)+(a0*.04)**2)/
                  (gaussian_filter1d((b*scale)**2,9)+(a0*.04)**2))
    contour=gaussian_filter1d(np.clip(ratio,.25,3.)**controls.guide_weight,3)
    gate=np.clip((20*np.log10(gaussian_filter1d(a,2.5)/anchor+1.e-8)+52)/22,0,1)
    env=scale*contour*gate**1.5
    grid=(np.arange(len(env))+.5)*(sr//100)
    for i in range(0,len(out),10*sr):
        piece=out[i:i+10*sr]
        piece*=np.interp(np.arange(i,i+len(piece)),grid,env).astype("f")
    delta=audio.loudness(source)-(audio.loudness(out)+10*np.log10(2))
    if not np.isfinite(delta):
        raise ValueError("目标人声响度异常")
    return out*np.float32(audio.gain(np.clip(delta,-10,10)))
