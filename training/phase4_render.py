"""Render and audit the matched eight-song articulation trial. No training or model registration."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from assets import ROOT,digest
from cover import audio,voice,silk_ab,performance_infer as perf,phase4,onset_guard
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin,thermal,silk_ab_render as old,performance_listen as preview
from training import phase4_guide as inputs
from training.phase4_listen import BASE,SITE,SONGS,LABELS
from training.phase4_train import HOME,MODEL,CODE as TRAIN_CODE,EPOCHS
from training.body_inputs import SR,LENGTH,MARGIN,read,record
from training.body_render import CORE,PROFILE,STEP,RATE,match,verify
from training.verify_ballads import require
from training.sep_render import load_wav

CODE=sorted(set(TRAIN_CODE+["cover/"+p+".py" for p in ("voice","audio","performance_infer",
        "articulation","phase4","onset_guard","phrasing","mix_compressor","voice_body","guide_auto")]+
        ["training/"+p+".py" for p in ("phase4_render","phase4_inputs","phase4_guide","body_render")]))


def check_models():
    model,index,info=old.models()
    trained=MODEL/"voice.pth"
    cfg=read(HOME/"训练配置.json")
    done=read(HOME/"训练完成.json")
    require(done["epoch"]==cfg["epochs"]==EPOCHS and done["steps"]==1100 and cfg["parent"] is None,
            "未完成独立重训")
    require(done["config_sha"]==digest(HOME/"训练配置.json") and digest(trained)==done["weights"]
            and digest(index)==done["index"]==cfg["index"],"权重或检索索引不匹配")
    require(cfg["code"]=={p:digest(ROOT/p) for p in TRAIN_CODE},"训练实现发生变化")
    acceptance=read(HOME/"权重验收.json")
    require(acceptance["ok"] and acceptance["weights"]==done["weights"],"未通过权重验收")
    settings=dict(reference=digest(model),trained=done["weights"],index=digest(index),
                  epoch=done["epoch"],steps=done["steps"],rate=RATE,profile=PROFILE,
                  room=old.ROOM,shift=STEP,code={p:digest(ROOT/p) for p in CODE})
    return model,index,info,trained,settings


def markers(plans,detected,guide):
    """Select possible attacks across arms symmetrically. No listener ratings implied."""
    points=plans["D"]["articulation"]["points"]
    candidates=[(event["excess_db"],event["time_s"]-MARGIN)
                for track in detected.values() for event in track["events"]]
    rms=audio.rms10(guide.mean(axis=1))
    anchor=max(float(np.percentile(rms,95)),1e-6)
    for i in points:
        strength=float(rms[i:min(len(rms),i+6)].max(initial=0))/anchor
        candidates.append((min(strength,2.),i/100-MARGIN))
    selected=[]
    for _,t in sorted(candidates,reverse=True):
        if not .15<t<LENGTH-.18 or any(abs(t-s)<2 for s in selected):
            continue
        selected.append(t)
        if len(selected)>=4:break
    return [dict(offset_s=round(t-.075,3),duration_s=.15) for t in sorted(selected)]


def render(signals,session,legacy,trained):
    guide=signals["dry"]
    x,pitch,cuts,plan=session.analyze(guide,STEP)
    stats={}
    reference=enhance(guide.copy(),pitch,report=stats)
    if not np.array_equal(reference,guide):
        x,pitch,cuts,plan=session.analyze(reference,STEP)
    require(plan["rvc_semitones"]==plan["backing_semitones"]==STEP and not plan["vocal_post_semitones"],
            "移调不一致")
    band=audio.shift_stereo(signals["song"]-signals["lead"],STEP)
    waves={"orig":signals["song"][CORE].copy()}
    plans,detected,cache={},{},{}
    for key in LABELS:
        thermal.pause_if_hot(block=True)
        cfg=dict(plan,**PROFILE)
        args=(x,pitch,cuts,cfg,"cuda",RATE)
        def progress(*_):
            thermal.pause_if_hot()
        if key=="A":
            base=(legacy[0],silk_ab.Variant(legacy[1].trunk,"gaps"),*legacy[2:])
            raw=voice.convert(*args,len(reference),progress,loaded=base,feature_cache=cache)
            y=audio.ride_voice(reference,raw)
        else:
            y=phase4.synthesize(*args,reference,progress,loaded=legacy if key=="B" else trained,
                                protect=(key=="D"),feature_cache=cache)
        # Run the exact same detector on all four results, without changing them.
        detected[key]=onset_guard.process(y,reference,pitch)[1]
        plans[key]=cfg
        dry=compress_vocal(lift_voice(y,pitch,enabled=True))
        wet=audio.room(dry,old.ROOM)
        waves[key+"_dry"]=np.column_stack((dry[CORE],dry[CORE]))
        waves[key+"_mix"]=(band+wet)[CORE].copy()
        waves[key+"_room"]=(wet-dry[:,None])[CORE].copy()
        print(key,detected[key]["count"],flush=True)
    review=markers(plans,detected,reference)
    require(review,"缺少可复听字头")
    return waves,dict(plans=plans,detected=detected,cuts=cuts,guide_stats=stats,review=review)


def reference_check(i,out,gains):
    """A must reproduce archived D+3, B the accepted combined preview, after gain matching."""
    results={}
    if i<4:
        meta=read(preview.BASE/"work"/str(i)/"metrics.json")
        for new,prior in (("A","A"),("B","D")):
            for kind in ("dry","mix"):
                previous=prior+"_"+kind
                current=new+"_"+kind
                src=preview.SITE/"audio"/str(i)/(previous+".wav")
                require(digest(src)==meta["checks"]["files"][previous]["sha256"],"上轮试听文件变化")
                original=load_wav(src,SR*LENGTH,"PCM_24")
                actual=load_wav(out/(current+".wav"),SR*LENGTH,"PCM_24")
                scaled=original*audio.gain(gains[current]-meta["gain_db"][previous])
                diff=float(abs(scaled-actual).max())
                require(diff<1.e-5,f"{current} 无法复现历史版本，最大误差 {diff}")
                results[current]=dict(exact=bool(np.array_equal(original,actual)),max_diff=diff)
    return results


def run(songs,audit=False):
    model,index,info,trained,settings=check_models()
    if not audit:
        os.environ["RVC_THERMAL_GUARD"]="1"
        torch.set_num_threads(3)
        for i in songs:
            if i>=6:
                inputs.repair(i)
        session=mandarin.Session(bundle=({"silk":(model,index)},{"silk":info}))
        legacy=perf.frozen_preview(model,index,"cuda")
        fresh=phase4.trained_bundle(trained,index,"cuda",RATE,shared=legacy)
    for i in songs:
        work=BASE/"work"/str(i)
        out=SITE/"audio"/str(i)
        path=work/"metrics.json"
        meta,signals=inputs.load(i)
        print(i,meta["title"],flush=True)
        if audit or path.is_file():
            row=read(path)
            require(row["settings"]==settings and all(row[k]==v for k,v in meta.items()),"必须核实配置或输入变化")
            require(row["checks"]==verify(out,row["target_lufs"],row["gain_db"]),"音轨或响度异常")
            require(row["baseline"]==reference_check(i,out,row["gain_db"]),"基准变化")
        else:
            work.mkdir(parents=True,exist_ok=True)
            out.mkdir(parents=True,exist_ok=True)
            waves,metadata=render(signals,session,legacy,fresh)
            target,gains=match(waves)
            with TemporaryDirectory(dir=work) as tmp:
                stage=Path(tmp)
                for key,wave in waves.items():
                    audio.save(stage/(key+".wav"),wave,final=True)
                row=dict(meta,settings=settings,pitch=STEP,target_lufs=target,gain_db=gains,**metadata,
                         checks=verify(stage,target,gains),baseline=reference_check(i,stage,gains))
                for p in stage.glob("*.wav"):
                    p.replace(out/p.name)
            record(path,**row)
        print("核验通过",row["checks"]["spread_lu"],row["checks"]["peak_dbtp"],row["review"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--songs",type=int,nargs="+",choices=SONGS,default=SONGS)
    args=parser.parse_args()
    run(args.songs,args.audit)
