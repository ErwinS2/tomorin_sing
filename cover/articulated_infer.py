"""Bindings used by both the controlled preview and future independent training."""
import numpy as np
import torch
from torch import nn
from cover import audio,phrase_plan
from cover.performance import Performance
from cover.articulated import ArticulatedVoice,Switches,details,frame_phase


def upgrade(net,device):
    """Frozen inference preview only. New trainable residuals are still zero."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2026)
        new=ArticulatedVoice(net.trunk)
        new.planner=net.planner
        new.air=net.air
    return new.to(device).eval()


def frame_detail(guide,pitch,device):
    # 40 kHz stereo guide -> normalized cues only. The decoder never receives this audio.
    mono=audio.resample(guide.mean(1),audio.SR,40000)
    wave=torch.from_numpy(audio.fit(mono,len(pitch)*400))[None].to(device)
    return details(wave,torch.as_tensor(pitch,device=device)[None])


class Binding(Performance):
    """Map the complete articulation curve into the untouched phase-4 chunker."""
    def __init__(self,net,guide,pitch,cuts,step,device,switch=Switches(),controls=None):
        nn.Module.__init__(self)
        self.net,self.switch=net,switch
        factor=2**(step/12)
        original=pitch*factor
        vibrato=1. if controls is None else controls.vibrato*controls.expression
        changed,_=phrase_plan.plan(original,vibrato=vibrato)
        raw=np.where(changed==original,pitch,changed/factor).astype("f")
        hz=np.pad(raw*factor,150,mode="reflect")
        self.hz=torch.from_numpy(hz)[None].to(device)
        self.phase=frame_phase(self.hz)
        fine=frame_detail(guide,pitch,device)
        # Mirror whole 10 ms frames to match voice.convert, including their two subframes.
        idx=torch.from_numpy(np.pad(np.arange(len(pitch)),150,mode="reflect")).to(device)
        self.fine=fine.reshape(1,9,len(pitch),2).index_select(2,idx).flatten(2)
        self.offsets=[max(0,i-4) for i in cuts[:-1]]
        self.calls=0

    def infer(self,phone,lengths,pitch,hz,sid,*,acoustic,cues,controls,noise_scale=.66666):
        if self.calls>=len(self.offsets):
            raise ValueError("多余的发音分块")
        a=self.offsets[self.calls]
        b=a+hz.size(1)
        if not torch.equal(hz,self.hz[:,a:b]):
            raise ValueError("发音和音高分块失去对齐")
        self.calls+=1
        return self.net.perform(phone,lengths,pitch,hz,sid,acoustic=acoustic,cues=cues,
                    controls=controls,noise_scale=noise_scale,switch=self.switch,
                    detail=self.fine[:,:,2*a:2*b],initial=self.phase[:,a:b])
