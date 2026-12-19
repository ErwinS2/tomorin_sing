"""Full-song, one-switch-at-a-time tests. No trained weight is edited."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
from time import monotonic
from unittest.mock import patch

import numpy as np
from training.sources07 import BASE,SONGS,load,freeze,read,write,digest
from assets import local_voice
from cover import stage06_infer as E, voiced_motion, phase4, onset_guard, voice
from cover import silk, silk_ab, phase_source
from cover.voice_body import lift_voice
import torch

ARMS=("E","onset","lift","guide","integrity","repair","retrieval","unvoiced",
      "ceiling","noise","timing","spikes","gaps","source_attack","antialias","motion","dereverb",
      "fades","smooth","stable","clean","rest","follow","cue","boundary")


def undo_clean(module,args,out):
    """Undo only the final joint source and residual noise offsets in silk.Control."""
    level,source,film,gains,gate,confidence,high,dynamics,periodicity=out
    amount=confidence*(.15+.85*periodicity)*(1-.18*high)
    s=source.clone()
    s[:,:1]-=.23*amount
    s[:,8:]+=.98*amount
    g=gains.clone()
    g[:,8:]+=1.85*amount
    return level,s,film,g,gate,confidence,high,dynamics,periodicity


@contextmanager
def isolate(net, arm, keep):
    """Reversible changes scoped to a single sequential evaluation process."""
    with ExitStack() as stack:
        swap=lambda owner,key,val: stack.enter_context(patch.object(owner,key,val))
        if arm=="smooth":
            swap(silk,"smooth_frames",lambda x,*args:x)
        elif arm=="stable":
            swap(silk.h,"stable",lambda hz:((hz>=70)&(hz<=1050)).float()[:,None])
        elif arm=="fades":
            original=silk.fades
            swap(silk,"fades",lambda hz:torch.ones_like(original(hz)))
        elif arm=="clean":
            stack.callback(net.trunk.dec.control.register_forward_hook(undo_clean).remove)
        elif arm=="rest":
            # The rest gate alone uses sigma 2.5. A constant envelope equal
            # to the peak reference leaves this multiplier exactly one.
            fn=phase4.perf.gaussian_filter1d
            def smooth(x,sigma,*args,**kw):
                if sigma==2.5:
                    return np.full_like(x,x.max())
                return fn(x,sigma,*args,**kw)
            swap(phase4.perf,"gaussian_filter1d",smooth)
        elif arm=="follow":
            fn=phase4.perf.ride
            swap(phase4.perf,"ride",lambda x,y,c:fn(x,y,replace(c,follow=0.)))
        elif arm=="cue":
            from cover import phrasing
            swap(phrasing,"protect",lambda x,pitch:np.ones_like(pitch))
        elif arm=="boundary":
            from cover import articulation
            from scipy.ndimage import gaussian_filter1d
            fn=articulation.boundaries
            def only_cues(x,pitch):
                _,points=fn(x,pitch)
                cue=articulation.phrasing.protect(x,pitch)
                keep=1.-gaussian_filter1d((1.-cue).astype(np.float64),.8)
                return np.clip(keep.astype("f"),.47,1.),points
            swap(articulation,"boundaries",only_cues)
        elif arm=="ceiling":
            # Only these two upper bounds change. All learned heads still run.
            def no_limit(module,args):
                raw,z,d,s=args
                fine=d.clone()
                fine[:,7:9]=1.
                return raw,z,fine,s
            stack.callback(net.phones.register_forward_pre_hook(no_limit).remove)
        elif arm=="noise":
            fn=net.prior
            swap(net,"prior",lambda m,l,x,g,d,s,w:fn(m,l,x,g,d,s,replace(w,timing=False)))
        elif arm=="timing":
            swap(net,"content",lambda phone,*_:phone)
        elif arm=="spikes":
            fn=silk.suppress_spikes
            swap(silk,"suppress_spikes",lambda *a:torch.zeros_like(fn(*a)))
        elif arm=="gaps":
            swap(silk_ab,"soften_gaps",lambda wave,*a:wave)
        elif arm=="source_attack":
            fn=phase_source._attack
            swap(phase_source,"_attack",lambda x:torch.zeros_like(fn(x)))
        elif arm=="antialias":
            from cover import articulated
            swap(articulated,"antialias_tanh",torch.tanh)
        elif arm=="retrieval":
            class NoGuard(phase4.AttackRetrieval):
                def __init__(self,*args):
                    super().__init__(*args)
                    self.keep.fill(1.)
                    self.stats.update(reduced_frames=0,min_multiplier=1.)
            swap(phase4,"AttackRetrieval",NoGuard)
        elif arm=="unvoiced":
            old=voice.Retrieval.blend
            swap(voice.Retrieval,"blend",lambda obj,x,hz,rate:old(obj,x,np.ones_like(hz),rate))
        elif arm=="repair":
            swap(E,"refine_pitch",lambda x,p:(p,[]))
        elif arm=="E":
            fn=onset_guard.process
            def trace(y,*a,**kw):
                keep["unguarded"]=y
                return fn(y,*a,**kw)
            swap(onset_guard,"process",trace)
        yield


def stamp(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def save(folder,key,y,meta):
    if not np.isfinite(y).all() or not np.any(y): raise ValueError("无效人声")
    folder.mkdir(exist_ok=True)
    audio=folder/(key+".npy")
    np.save(audio,y,allow_pickle=False)
    write(folder/(key+".json"),dict(**meta,pcm=stamp(y),sha256=digest(audio),frames=len(y)))


def render(i,arms,device):
    freeze()
    inputs,row=load(i)
    folder=BASE/str(i)/"dry"
    reference=inputs.get("ref",inputs["guide"])
    x,hz=inputs["x"],inputs["hz"]
    ref_sha,pitch_sha=stamp(reference),stamp(hz)
    key=digest(folder.parent/"source.json")
    arms=list(dict.fromkeys(["E",*arms]))
    loaded=E.bundle(*local_voice("stage06"),device)
    cache={}
    trace={}
    def progress(done,total):
        if device=="cuda":
            from training import thermal
            thermal.pause_if_hot(block=True)
    for arm in arms:
        now=monotonic()
        out=folder/(arm+".json")
        if out.is_file():
            meta=read(out)
            alias=meta.get("identity")
            if alias and (alias!="E" or arm not in ("guide","integrity","repair")):
                raise ValueError("未知对照引用")
            audio=folder/((alias or arm)+".npy")
            if (meta["input"]!=key or meta["device"]!=device or meta["seed"]!=2026 or
                    meta["frames"]!=row["n"] or meta["sha256"]!=digest(audio) or
                    meta["disabled"]!=(None if arm=="E" else arm)):
                raise ValueError("已有结果的来源或设备不一致 "+arm)
            if arm not in ("guide","integrity","dereverb") or alias:
                if meta["guide"]!=ref_sha or meta["pitch"]!=pitch_sha:
                    raise ValueError("导唱或音高变化")
            if alias or arm not in ("guide","integrity","dereverb") or meta.get("analysis")=="cuda_fixed_cuts":
                print("reuse",i,arm,flush=True)
                continue
        plan=dict(row["plan"],synthesis_seed=2026)
        ref,source,pitch,cuts=reference,x,hz,row["cuts"]
        skip=(arm=="guide" and not row["adjust"]["changed"]) or (
            arm=="integrity" and not row["sep"]["guide_integrity"]["changed"])
        if arm in ("guide","integrity","dereverb") and not skip:
            from cover.guide_auto import enhance
            if arm=="integrity":
                from cover import full_separation as sep
                _,_,main,ref,stats=sep.extract(SONGS[i],0,None,True,"cuda",lambda *a:None)
                if not stats["full_hit"] or not np.array_equal(main,inputs["lead"]):
                    raise ValueError("原始分离缓存已变化")
            else:
                ref=inputs["guide" if arm=="guide" else "lead"]
            # E uses CUDA for analysis for both songs. Preserve synthesis chunk
            # boundaries so that the seeded noise stream is aligned with E.
            source,pitch,_,_=voice.analyze(ref,"cuda",7)
            if arm!="guide":
                alternate=enhance(ref.copy(),pitch,report={})
                if not np.array_equal(ref,alternate):
                    ref=alternate
                    source,pitch,_,_=voice.analyze(ref,"cuda",7)
            if len(pitch)!=len(hz) or len(source)!=len(x):
                raise ValueError("导唱时标变化")
            cache={}
        if arm=="repair" and not E.refine_pitch(source,pitch)[1]: skip=True
        if skip:
            meta=read(folder/"E.json")
            write(out,dict(meta,identity="E",disabled=arm))
            print("inactive",i,arm,flush=True)
            continue
        if arm in ("lift","onset") and arm in trace:
            y=trace.pop(arm)
        else:
            bundle=voiced_motion.configure(loaded,plan,"voiced" if arm=="motion" else "legacy")
            with isolate(bundle[1],arm,trace):
                if arm=="onset":
                    with patch.object(onset_guard,"process",lambda y,*a:(y,{})):
                        raw=E.synthesize(source,pitch,cuts,plan,device,.52,ref,progress,loaded=bundle,feature_cache=cache)
                else:
                    raw=E.synthesize(source,pitch,cuts,plan,device,.52,ref,progress,loaded=bundle,feature_cache=cache)
            if arm=="E":
                trace["lift"]=raw.copy()
                trace["onset"]=lift_voice(trace.pop("unguarded"),pitch,enabled=True)
            y=lift_voice(raw,pitch,enabled=True) if arm!="lift" else raw
        if len(y)!=row["n"]: raise ValueError("时间轴已改变")
        save(folder,arm,y,dict(plan=plan,disabled=arm if arm!="E" else None,device=device,seed=2026,
            seconds=round(monotonic()-now,2),input=digest(folder.parent/"source.json"),
            guide=stamp(ref),pitch=stamp(pitch),analysis="cuda_fixed_cuts"))
        print("render",i,arm,stamp(y)[:9],round(monotonic()-now,2),flush=True)
        # AttackRetrieval is intentionally stateful. Keep only the shared HuBERT data.
        cache={} if ref is not reference else {k:v for k,v in cache.items() if k=="guide" or len(k)==2}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("i",type=int,choices=(0,1))
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(6)
    render(args.i,args.arms,args.device)
