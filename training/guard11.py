"""Frozen G inference, one vocoder realization and a paired 2 x 2 guard experiment.

Run python -m training.guard11 0 1 2 3. Only writes into a new experiment folder.
"""
import argparse
import math
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from assets import digest
from training import sources11, extra11, selected11, thermal
from training.sources07 import read, write
from training.ablate07 import stamp, save
from cover import audio, infer11, stage11 as g
from cover.voice_body import lift_voice

BASE = sources11.BASE/"字头解耦"
TITLES = (*sources11.NAMES, *extra11.NAMES)
ARMS = ("G", "P", "N", "PN")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def source(i):
    lib = sources11 if i < 2 else extra11
    return lib.BASE/str(i % 2), *lib.load(i % 2)


def levels(keep, correction, gap):
    """Only remove the two keep-dependent reductions. All other masks remain."""
    return (correction*(1.-.78*keep), correction), (gap*(1.-.85*keep), gap)


class Parallel:
    """Inference-only drop-in for a single loaded instance, never used during training."""
    def __init__(self, net, cuts):
        self.net, self.cuts = net, cuts
        self.buffers = {a:np.zeros(cuts[-1]*400, dtype="f") for a in ARMS}
        self.i = 0

    def push(self, key, signal):
        # Same mirror context and 80 ms sin^2 overlap as cover.voice.convert.
        a = max(0, self.cuts[self.i]-4)
        b = min(self.cuts[-1], self.cuts[self.i+1]+4)
        part = signal[0,0,60000:60000+(b-a)*400].cpu().numpy().copy()
        out = self.buffers[key]
        if self.i:
            ramp = np.sin(np.linspace(0, np.pi/2, 3200))**2
            out[a*400:a*400+3200] *= 1-ramp
            part[:3200] *= ramp
        out[a*400:b*400] += part

    def decode(self,z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,switch):
        net = self.net
        require(not net.training and len(hz)==1 and not torch.is_grad_enabled(), "只适用于单曲推理")
        valid = torch.arange(hz.size(1),device=hz.device)[None]<lengths[:,None]
        hz, z = hz*valid, z*valid[:,None]
        local,path,mask = net.curves(z,hz,phone,lengths,acoustic,cues,controls)
        manner = net.manner(phone,detail)
        light = path.falsetto
        edge = F.avg_pool1d(detail[:,5:6],2,2)
        weak = g.pool(path.activity*(.9-.6*path.confidence)*(1.-.8*light)*edge,5)
        keep = g.pool((.66*edge+.9*weak+.2*light).clamp(0,1),3)
        fine = torch.cat((detail,g.register_mix(hz).repeat_interleave(2,dim=2),manner.softmax(1)),1)
        _,src,film,gains,gate,conf,high,_,_ = local
        src = src*(1.-.12*light*net.upper)
        dec = net.trunk.dec.base
        osc = g.excitation(net.air,dec.m_source,hz,src,path.state,
                           fine[:,4:5]*(1.-keep.repeat_interleave(2,-1)),initial,controls.source)
        logits = net.vocoder(dec,z,film,speaker,osc,switch).float()
        correction = g.silk.suppress_spikes(logits,hz,conf,high).clamp_min(-2.4)
        gap = mask*(1.-.72*controls.source*path.state[:,1:2])
        spikes,gaps = levels(keep,correction,gap)
        gain = path.gain_db
        amplitude = torch.exp(g.h.up(gain+.4*gain.neg().relu()*keep)*(math.log(10)/20))
        for p,adj in zip(("", "P"),spikes):
            raw = g.h.synthesize(logits,hz,gains+path.gains+adj,gate)*amplitude
            raw,curves = net.phones(raw,z,fine)
            y = g.ps.antialias_tanh(raw) if switch.antialias else torch.tanh(raw)
            for n,strength in zip(("", "N"),gaps):
                wave = g.silk_ab.soften_gaps(y,hz,strength)
                self.push(p+n or "G", wave)
                if not (p or n):
                    baseline = wave
        self.i += 1
        return baseline, None, path, None


def finish(buffer,guide,hz,original):
    raw = audio.fit(audio.resample(buffer,40000,audio.SR),len(guide))
    y = infer11.perf.ride(guide,raw,infer11.Controls())
    shaped,events = infer11.guard.process(y,guide,hz)
    y,stats = infer11.support(y+.32*(shaped-y),guide,hz)
    return lift_voice(y,original,enabled=True), dict(support=stats, events=len(events["events"]))


@torch.inference_mode()
def render(i):
    from training import train11
    torch.set_num_threads(4)
    os.environ["RVC_THERMAL_GUARD"]="1"
    model,index,spec = selected11.resolve()
    src,x,row = source(i)
    guide = x.get("ref",x["guide"])
    frozen = read(src/"dry/G.json")
    device = frozen["device"]
    identity = dict(input=digest(src/"source.json"),guide=stamp(guide),pitch=stamp(x["hz"]),
                    seed=2026,model_sha256=spec["weights"],index_sha256=spec["index"],
                    epoch=spec["epoch"],steps=spec["steps"],selection=spec["selection"],device=device)
    require(all(frozen[k]==v for k,v in identity.items()) and digest(src/"dry/G.npy")==frozen["sha256"]
            and frozen["disabled"] is None and index==train11.data11.INDEX, "归档 G 或输入已变")
    identity.update(baseline=frozen["sha256"],program=digest(Path(__file__)))
    out = BASE/str(i)
    out.mkdir(exist_ok=True,parents=True)
    receipt = out/"对齐.json"
    if receipt.exists():
        old = read(receipt)
        require(old["identity"]==identity and all(digest(out/(k+".npy"))==old["files"][k] for k in ARMS),
                "已有实验条件或结果变化")
        print(TITLES[i],"已验证",flush=True)
        return
    plan = dict(row["plan"],synthesis_seed=2026)
    require(plan["rvc_semitones"]==plan["voice_semitones"]==7 and plan["vocal_post_semitones"]==0,
            "升调设置错误")
    start = monotonic()
    print(TITLES[i],device,"载入 G",flush=True)
    torch.manual_seed(2026)
    loaded = train11.bundle(model,device)
    experiment = Parallel(loaded[1],row["cuts"])
    def progress(j,n):
        if device=="cuda":
            thermal.pause_if_hot(block=True)
        print(TITLES[i],j,n,round(monotonic()-start,1),flush=True)
    with patch.object(loaded[1],"decode_detail",experiment.decode):
        y = train11.synthesize(x["x"],x["hz"],row["cuts"],plan,device,.52,guide,progress,loaded=loaded)
    control = lift_voice(y,x["hz"],enabled=True)
    require(experiment.i==len(row["cuts"])-1 and control.shape==(row["n"],) and
            plan["index_rate"]==.52 and plan["noise_scale"]==.66666, "分段或检索错误")
    ref = np.load(src/"dry/G.npy",allow_pickle=False)
    err = float(np.max(abs(control-ref)))
    print(TITLES[i],"归档差值",err,stamp(control)[:12],flush=True)
    require(err<1e-4, "未能复现归档 G")
    refined,_ = infer11.refine_pitch(x["x"],x["hz"])
    files = {}
    for k in ARMS:
        dry,meta = finish(experiment.buffers.pop(k),guide,refined,x["hz"])
        require(dry.shape==control.shape and dry.dtype==np.float32, "时间轴错误")
        if k=="G":
            require(np.array_equal(dry,control),"分支后处理与原程序不符")
        save(out,k,dry,dict(**identity,**meta,arm=k))
        files[k] = digest(out/(k+".npy"))
        print(i,k,files[k][:12],"max delta",float(abs(dry-control).max()),flush=True)
    write(receipt,dict(title=TITLES[i],identity=identity,files=files,baseline_max_error=err,
                       identical=stamp(control)==frozen["pcm"],frames=len(control),shift=7))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",type=int,nargs="+",choices=range(4))
    for song in p.parse_args().ids:
        render(song)
