"""Matched 2x2 comparison using the frozen D voice. Never launches training."""
import argparse
import os
from dataclasses import asdict
from tempfile import TemporaryDirectory

import numpy as np
import torch
from assets import ROOT,digest
from cover import audio,voice,performance_infer as perf,silk_ab
from cover.performance import Controls
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin,thermal,silk_ab_render as previous
from training.body_inputs import WORK,SR,LENGTH,MARGIN,WINDOW,TITLES,pcm,read,record,source
from training.body_render import CORE,PROFILE,STEP,RATE,match,verify
from training.performance_listen import BASE,SITE
from training.sep_render import load_wav
from training.verify_ballads import require


ARMS = dict(A=Controls(0,0),B=Controls(1,0),C=Controls(0,1),D=Controls(1,1))
CODE = ["cover/"+f+".py" for f in ("performance","performance_infer","phrase_plan",
        "air_source","silk","harmonic","silk_ab","voice","audio")]+["training/performance_render.py"]


def render(inputs,session,loaded):
    guide = inputs["dry"]
    x,pitch,cuts,plan = session.analyze(guide,STEP)
    stats = {}
    reference = enhance(guide.copy(),pitch,report=stats)
    if not np.array_equal(reference,guide):
        x,pitch,cuts,plan = session.analyze(reference,STEP)
    require(plan["rvc_semitones"]==plan["backing_semitones"]==STEP and not
            plan["vocal_post_semitones"],"试听音高不一致")
    band = audio.shift_stereo(inputs["song"]-inputs["lead"],STEP)
    waves = dict(orig=inputs["song"][CORE].copy())
    cache,plans = {},{}
    for label,ctl in ARMS.items():
        thermal.pause_if_hot(block=True)
        cfg = dict(plan,**PROFILE)
        args = (x,pitch,cuts,cfg,"cuda",RATE,len(guide),lambda *_:None)
        if label=="A":
            baseline = (loaded[0],silk_ab.Variant(loaded[1].trunk,"gaps"),*loaded[2:])
            y=voice.convert(*args,loaded=baseline,feature_cache=cache)
        else:
            y=perf.convert(*args,loaded=loaded,controls=ctl,feature_cache=cache)
        plans[label]=cfg
        y=perf.ride(reference,y,ctl)
        dry=compress_vocal(lift_voice(y,pitch,enabled=True))
        wet=audio.room(dry,previous.ROOM)
        waves[label+"_dry"]=np.column_stack((dry[CORE],dry[CORE]))
        waves[label+"_mix"]=(band+wet)[CORE].copy()
        waves[label+"_room"]=(wet-dry[:,None])[CORE].copy()
        print(label,cfg.get("performance",{}),flush=True)
    return waves,dict(plans=plans,cuts=cuts,guide_stats=stats)


def review(waves):
    db={k:20*np.log10(audio.rms10(waves[k+"_dry"][:,0])+1.e-7) for k in ARMS}
    active=db["A"]>np.percentile(db["A"],97)-25
    score=np.convolve(np.abs(db["A"]-db["D"])*active,np.ones(50),"valid")
    score[np.convolve(active,np.ones(50),"valid")<36]=-1
    spots=[]
    for _ in range(3):
        j=int(np.argmax(score))
        if score[j]<=0:break
        spots.append(dict(offset_s=j/100,duration_s=.5))
        score[max(0,j-210):j+211]=-1
    delta={k:round(float(np.mean(abs(db[k][active]-db["A"][active]))),4) for k in "BCD"}
    return dict(review=spots,mean_abs_frame_level_db=delta)


def compare_baseline(i,out):
    archived=read(previous.BASE/"work"/str(i)/"metrics.json")
    result={}
    for kind in ("dry","mix"):
        f=previous.SITE/"audio"/str(i)/("C_"+kind+".wav")
        require(digest(f)==archived["checks"]["files"]["C_"+kind]["sha256"],"D＋3 归档变化")
        wav=load_wav(f,LENGTH*SR,"PCM_24")
        current=load_wav(out/("A_"+kind+".wav"),LENGTH*SR,"PCM_24")
        corr=float(np.corrcoef(wav[:,0],current[:,0])[0,1])
        require(corr>.99999,"基准无法复现")
        result[kind]=dict(correlation=corr,same_pcm=bool(np.array_equal(wav,current)))
    return result


def run(songs,audit=False):
    model,index,info=previous.models()
    cfg=dict(model=digest(model),index=digest(index),preview=True,trained=False,
             controls={k:asdict(v) for k,v in ARMS.items()},profile=PROFILE,rate=RATE,
             room=previous.ROOM,shift=STEP,code={p:digest(ROOT/p) for p in CODE})
    if not audit:
        torch.set_num_threads(3)
        os.environ["RVC_THERMAL_GUARD"]="1"
        session=mandarin.Session(bundle=({"silk":(model,index)},{"silk":info}))
        loaded=perf.frozen_preview(model,index,"cuda")
    for i in songs:
        folder=BASE/"work"/str(i)
        out=SITE/"audio"/str(i)
        meta=read(WORK/str(i)/"input.json")
        original,_=source(i)
        require(meta["margin"]==MARGIN and all(meta[k]==original[k] for k in
                ("title","artist","source","start","duration")),"曲目变化")
        signals={k:load_wav(WORK/str(i)/(k+".wav"),WINDOW*SR,"FLOAT") for k in ("song","lead","dry")}
        require(meta["stems"]=={k:pcm(v) for k,v in signals.items()},"分轨已改变")
        print(TITLES[i],flush=True)
        path=folder/"metrics.json"
        if audit:
            row=read(path)
            require(row["settings"]==cfg and all(row[k]==v for k,v in meta.items()),"预览配置变化")
            require(row["checks"]==verify(out,row["target_lufs"],row["gain_db"]),"预览轨道变化")
            require(row["baseline"]==compare_baseline(i,out),"基准变化")
        else:
            folder.mkdir(parents=True,exist_ok=True)
            out.mkdir(parents=True,exist_ok=True)
            waves,diag=render(signals,session,loaded)
            target,gains=match(waves)
            with TemporaryDirectory(dir=folder) as tmp:
                from pathlib import Path
                stage=Path(tmp)
                for key,w in waves.items():audio.save(stage/(key+".wav"),w,final=True)
                row=dict(meta,settings=cfg,target_lufs=target,gain_db=gains,**diag,**review(waves),
                         checks=verify(stage,target,gains),baseline=compare_baseline(i,stage))
                for p in stage.glob("*.wav"):p.replace(out/p.name)
            record(path,**row)
        print(row["baseline"],row["checks"]["spread_lu"],row["mean_abs_frame_level_db"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--songs",type=int,nargs="+",choices=range(4),default=range(4))
    args=parser.parse_args()
    run(args.songs,args.audit)
