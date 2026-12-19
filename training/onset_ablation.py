"""Matched high-onset ablations. Inference only, never changes a model on disk."""
import os
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
from scipy.signal import butter,sosfiltfilt
import soundfile as sf
import torch
from assets import ROOT,digest
from cover import voice,audio,performance_infer as perf,phase4,harmonic,silk,silk_ab,onset_guard
from cover.articulation import AttackRetrieval
from cover.performance import Controls
from training import phase4_render as prev,thermal
from training.body_render import CORE,RATE,PROFILE
from training.body_inputs import SR,read,record
from training.phase4_guide import load
from training.silk_metrics import _transient
from training.verify_ballads import require

HOME=ROOT/"训练记录"/"架构06-咬字与声源"
OUT=HOME/"搁浅消融"
CENTERS=(469,882,1514)
STARTS=((468,474),(877,880),(1509,1513))
VOWELS=((479,487),(881,889),(1514,1522))
BANDS=[(4000,14000),(4000,7000),(7000,10000),(10000,14000)]
FILTERS=[butter(4,pair,btype="bandpass",fs=SR,output="sos") for pair in BANDS]
ARMS=("D","C","no_index","no_latent","no_exc_noise","no_aspiration","no_source",
      "no_phrase","no_gaps","no_partials","original_key","no_shift_index","no_pre",
      "wet_guide","delay_period","no_guard","half_latent","no_both_noise","keep_uv")
SEEDS=(2026,2027,2028,1771,4927)
REPEAT=("D","C","no_index","no_latent","no_exc_noise","no_source","no_phrase","original_key",
        "delay_period","no_both_noise")


def measure(y):
    y=np.asarray(y,dtype=np.float64)
    if y.ndim==2:y=y.mean(1)
    if len(y)==24*SR:y=y[CORE]
    if len(y)!=16*SR or not np.isfinite(y).all():raise ValueError("时标异常")
    bands=[sosfiltfilt(f,y) for f in FILTERS]
    peaks=_transient(y,audio.rms10(y))
    def power(z):
        return 10*np.log10(np.mean(z*z)+1.e-14)
    out=[]
    for j,(l,r),(a,b) in zip(CENTERS,STARTS,VOWELS,strict=True):
        section=slice(441*l,441*r)
        vowel=power(y[441*a:441*b])
        level=[power(z[section])-vowel for z in bands]
        w=bands[0][section]**2
        centroid=np.average(np.arange(len(w))/44.1,weights=w+1.e-16)
        def peak(left):
            loc=j-left+int(np.argmax(peaks[j-left:j+8]))
            return int(loc),float(peaks[loc])
        at,score=peak(4)
        wide,val=peak(8)
        out.append(dict(at=at,peak=score,wide_at=wide,wide=val,bands=level,centroid_ms=centroid,
                        vowel_db=vowel,attack_db=power(y[section])-vowel))
    return out


def init():
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    model,index,info,path,settings=prev.check_models()
    meta,sig=load(3)
    archive=read(prev.BASE/"work/3/metrics.json")
    require(archive["stems"]==meta["stems"] and archive["settings"]==settings,"旧配置不同")
    session=prev.mandarin.Session(bundle=({"silk":(model,index)},{"silk":info}))
    loaded=phase4.trained_bundle(path,index,"cuda",RATE)
    def analyze(g):
        return (g,*session.analyze(g,5))
    original=analyze(sig["dry"])
    guide=prev.enhance(sig["dry"].copy(),original[2],report={})
    base=analyze(guide) if not np.array_equal(sig["dry"],guide) else original
    require(list(base[3])==archive["cuts"],"切块不同")
    return loaded,base,original,analyze(sig["lead"]),archive,sig


def force_zero_noise(module,args,output):
    mixed,uv,noise=output
    return mixed-noise,uv,noise*0


def run_one(loaded,bundle,cache,key,seed,alternative=None):
    guide,x,hz,cuts,plan=bundle
    cfg=dict(plan,**PROFILE)
    cfg["synthesis_seed"]=seed
    if key in ("no_latent","no_both_noise"):cfg["noise_scale"]=0.
    if key=="half_latent":cfg["noise_scale"]*=.5
    if key in ("original_key","no_shift_index"):cfg["rvc_semitones"]=0
    if key=="delay_period":
        hz=hz.copy()
        # Postpone only the first detected periodic frames in the two ambiguous transitions.
        for a,b in ((1278,1281),(1912,1914)):hz[a:b]=0.
    rate=0. if key in ("no_index","no_shift_index") else RATE
    net=loaded[1]
    opts=Controls(source=float(key!="no_source"),expression=float(key!="no_phrase"))
    binding=None
    if rate and key!="C":
        binding=AttackRetrieval(loaded[3],x,hz,cuts)
        loaded=(*loaded[:3],binding)
    if not rate:loaded=(*loaded[:3],None)
    if alternative is not None:loaded=(loaded[0],alternative,*loaded[2:])
    with ExitStack() as resources:
        if key in ("no_exc_noise","no_both_noise"):
            h=net.trunk.dec.base.m_source.l_sin_gen.register_forward_hook(force_zero_noise)
            resources.callback(h.remove)
        if key=="no_aspiration":
            resources.enter_context(patch.object(net.air,"_filtered",lambda y:torch.zeros_like(y)))
        if key=="no_partials":
            resources.enter_context(patch.object(harmonic,"synthesize",lambda raw,*_:raw))
        if key=="no_gaps":
            resources.enter_context(patch.object(silk_ab,"soften_gaps",lambda y,*_:y))
        if key=="keep_uv":
            # Isolate the model pitch flag on the particularly noisy onset.
            hz=hz.copy()
            hz[1277:1279]=0
            binding=AttackRetrieval(loaded[3].base,x,hz,cuts)
            loaded=(*loaded[:3],binding)
        raw=perf.convert(x,hz,cuts,cfg,"cuda",rate,len(guide),lambda *_:None,
                         loaded=loaded,controls=opts,feature_cache=cache)
    if binding is not None:binding.finish()
    ride=perf.ride(guide,raw,opts)
    if key in ("C","no_guard"):
        guard=ride
        info={"count":0}
    else:
        guard,info=onset_guard.process(ride,guide,hz)
    lift=prev.lift_voice(guard.copy(),hz,enabled=True)
    result=prev.compress_vocal(lift.copy())
    stages=dict(raw=raw,ride=ride,guard=guard,lift=lift,final=result)
    return stages,info


def verify(y,arm,archive):
    path=prev.SITE/"audio/3"/(arm+"_dry.wav")
    require(digest(path)==archive["checks"]["files"][arm+"_dry"]["sha256"],"参考轨校验失败")
    data=sf.read(path,dtype="float32")[0][:,0]
    x=y[CORE].copy()
    ramp=np.sin(np.linspace(0,np.pi/2,round(.075*SR)))**2
    x[:len(ramp)]*=ramp
    x[-len(ramp):]*=ramp[::-1]
    x*=np.float32(audio.gain(archive["gain_db"][arm+"_dry"]))
    err=float(abs(x-data).max())
    require(err<1.e-5,f"无法复现{arm}，误差{err}")
    return err


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    loaded,base,orig,wet,archive,sig=init()
    cache={}
    guide=measure(base[0])
    report=dict(source=archive["source"],weights=archive["settings"]["trained"],
                code=digest(Path(__file__)),peaks=CENTERS,consonants=STARTS,vowels=VOWELS,
                pitch=[float(base[2][400+j]) for j in (469,878,1511)],
                guide=guide,original=measure(orig[0]),lead=measure(wet[0]),runs=[],match={})
    target=OUT/"消融数据.json"
    for seed in SEEDS:
        for key in (ARMS if seed==2026 else REPEAT):
            thermal.pause_if_hot(block=True)
            bundle=orig if key=="no_pre" else wet if key=="wet_guide" else base
            if key=="wet_guide":
                # Keep D's block grid, so the same random tensor dimensions are drawn.
                bundle=(*wet[:3],base[3],wet[4])
            stages,info=run_one(loaded,bundle,cache,key,seed)
            y=stages["final"]
            row=dict(arm=key,seed=seed,score=measure(y),events=info["count"])
            if seed==2026:
                if key in ("C","D"):report["match"][key]=verify(y,key,archive)
                row["stages"]={k:measure(v) for k,v in stages.items() if k!="final"}
                if key in ("D","C","no_latent","no_index","no_source","no_phrase","no_exc_noise",
                           "original_key","no_both_noise","delay_period","no_gaps","no_partials"):
                    sf.write(OUT/(key+".wav"),y[CORE],SR,subtype="FLOAT")
            report["runs"].append(row)
            record(target,**report)
            print(seed,key,[round(a["bands"][0]-b["bands"][0],2) for a,b in zip(row["score"],guide)],flush=True)
    print("complete",len(report["runs"]),report["match"],flush=True)


if __name__=="__main__":
    run()
