"""Select on a fixed list of development excerpts only, before rendering held-out songs."""
from __future__ import annotations

import json
import os
import shutil
import numpy as np
import soxr
import torch

from assets import ROOT, digest
from cover import voice
from training import mandarin as m, models5, thermal, control163 as ctl, retrain163 as main
from training.retrieval_similarity import speaker
from training.report163 import SOURCES
from training.longrun import atomic
from training.post_octave import fingerprints
from training.verify_ballads import read,require

HOME, MODEL, INDEX = main.HOME,main.MODEL,main.INDEX
FREEZE = HOME/"选定.json"
FIXED = {"noise_scale":.66666,"phrasing":False,"synthesis_seed":2026}
SCALES = {"standard":.66666,"middle":.45,"light":.25,"zero":0.}


def input_hashes():
    return {name:digest(ROOT/name) for name in
            ("cover/voice.py","cover/phrasing.py","vendor/rvc/models.py","training/mandarin.py",
             "training/select163.py","training/retrieval_similarity.py")}


def candidates():
    paths={}
    info={}
    index_sha=digest(INDEX)
    for key,base,checkpoints,sub in (
        ("fresh",HOME,main.TRIALS,MODEL),("tune",ctl.CONTROL,ctl.TRIALS,ctl.CONTROL)):
        meta=read(base/"训练配置.json")
        require(meta["index"]==index_sha and meta["audit"]==digest(main.FEATURES/"audit.json"),
                "候选训练数据或索引已变更")
        require((key=="fresh")==(meta["parent"] is None),"起始模型不符")
        require(meta["segment_policy"]=="coverage" and meta["spectral_weight"]==1,
                "训练参数不符")
        for e in checkpoints:
            card=read(base/f"轮次-{e}.json")
            model=sub/f"voice-{e}.pth"
            require((card["epoch"],card["steps"],card["model_sha256"],card["index_sha256"])==
                    (e,82*e,digest(model),index_sha),"候选模型版本不符")
            tag=key+str(e)
            paths[tag]=(model,INDEX)
            info[tag]=dict(branch=key,epoch=e,sha256=card["model_sha256"])
    return paths,info


def reference():
    rows=read(models5.WORK/"实测.json")
    dev=[r for r in rows if r["title"] in SOURCES]
    require(tuple(r["title"] for r in dev)==SOURCES,"开发曲目或顺序变化")
    for r in dev:
        x,y=models5.sources(r)
        require(r["pitch"]==5 and r["pcm_sha256"]==fingerprints(x,y),"开发选段变化")
        yield r,x,y


def assess(paths,profiles,cosine):
    results={tag:[] for tag in paths}
    session=m.Session(bundle=(paths,{}))
    for row,vox,bed in reference():
        m.yield_to_studio()
        thermal.pause_if_hot(block=True)
        dry,stats={},{}
        # Development metrics use the dry voice only. Skip transposing the bed.
        rendered=session.convert(vox,bed*0,5,keys=tuple(paths),dry_out=dry,
                                 profiles=profiles,inference_out=stats)
        require(rendered is not None,"导唱过短")
        _,metrics,guide=rendered
        require(guide==row["guide"],"开发集导唱发生改变")
        for key,wave in dry.items():
            require(np.isfinite(wave).all() and np.max(np.abs(wave))>1e-4,"无效干声")
            sim=cosine(soxr.resample(wave,m.SR,16000))
            require(-1.00001<=sim<=1.00001,"声纹异常")
            results[key].append(dict(title=row["title"],speaker=sim,pitch=metrics[key],info=stats[key]))
        print("开发曲",row["title"],list(paths),flush=True)
    del session
    voice.clean()
    return results


def summary(observations):
    require(tuple(obs["title"] for obs in observations)==SOURCES,"需核对开发选段")
    def avg(scope,field):
        return float(np.mean([r["pitch"][scope][field] for r in observations]))
    accuracy=avg("all","within_50_cents_pct")
    upper=avg("upper_decile","within_50_cents_pct")
    return dict(accuracy=accuracy,upper=upper,detected=avg("all","detected_pct"),
                pitch_score=.7*accuracy+.3*upper,cosine=float(np.mean([r["speaker"] for r in observations])))


def choose(options,order):
    # Within half a point of the best pitch score, prefer the closer voice.
    # Very small embedding differences are inconclusive. Use predeclared order.
    floor=max(options[k]["pitch_score"] for k in order)-.5
    keep=[k for k in order if options[k]["pitch_score"]>=floor]
    threshold=max(options[k]["cosine"] for k in keep)-.002
    return next(k for k in keep if options[k]["cosine"]>=threshold)


def select():
    if FREEZE.exists():
        return frozen()
    torch.set_num_threads(4)
    os.environ["RVC_THERMAL_GUARD"]="1"
    paths,info=candidates()
    signature=input_hashes()
    cosine=speaker()
    observations=assess(paths,dict.fromkeys(paths,FIXED),cosine)
    results={k:{**info[k],**summary(vals)} for k,vals in observations.items()}
    champions={}
    for name in ("fresh","tune"):
        key=choose(results,[k for k in results if info[k]["branch"]==name])
        champions[name]=results[key]
        print("入选",key,results[key],flush=True)
    pre=dict(development=observations,summary=results)
    atomic(HOME/"开发集选轮.json",pre)
    # All four scales are measured. Zero is only a deterministic-latent
    # diagnostic. Compare two conservative non-default strengths blind later.
    best_path=paths["fresh"+str(champions["fresh"]["epoch"])]
    profiles={k:dict(FIXED,noise_scale=scale,phrasing=True) for k,scale in SCALES.items()}
    scale_obs=assess(dict.fromkeys(profiles,best_path),profiles,cosine)
    scales={k:summary(vals) for k,vals in scale_obs.items()}
    scale_key=choose(scales,("middle","light"))
    atomic(HOME/"推理开发集.json",dict(profiles=profiles,observations=scale_obs,summary=scales,
                                selected=scale_key))
    for k,item in champions.items():
        model=paths[k+str(item["epoch"])][0]
        dest=MODEL/("best.pth" if k=="fresh" else "control.pth")
        tmp=dest.with_suffix(".part")
        shutil.copyfile(model,tmp)
        require(digest(tmp)==item["sha256"],"权重发布失败")
        tmp.replace(dest)
    require(signature==input_hashes(),"计算期间推理代码变化")
    result=dict(development=list(SOURCES),code=signature,models=champions,index=digest(INDEX),
                pitch=5,profile=profiles[scale_key],base=FIXED,trial=scale_key,
                weights_report=digest(HOME/"开发集选轮.json"),noise_report=digest(HOME/"推理开发集.json"))
    atomic(FREEZE,result)
    print("冻结推理参数",result["profile"],flush=True)
    return result


def frozen(*, audit_only=False):
    cfg=read(FREEZE)
    require(cfg["development"]==list(SOURCES),"选轮曲目变化")
    hashes = input_hashes()
    if audit_only and hashes != cfg["code"]:
        # Audit historical WAVs against the actual archived sources. Never
        # render additional files under a historical signature.
        archive = ROOT/"训练记录"/"架构01-音高与能量"/"原始代码"
        for name in hashes:
            if (archive/name).is_file():
                hashes[name] = digest(archive/name)
    require(cfg["code"]==hashes and cfg["index"]==digest(INDEX) and cfg["pitch"]==5,
            "推理版本变化")
    require(cfg["weights_report"]==digest(HOME/"开发集选轮.json") and
            cfg["noise_report"]==digest(HOME/"推理开发集.json"),"开发集记录不符")
    for k,file in [("fresh","best.pth"),("tune","control.pth")]:
        require(cfg["models"][k]["sha256"]==digest(MODEL/file),"选定权重摘要不符")
    require(cfg["base"]==FIXED and cfg["profile"]==dict(FIXED,phrasing=True,noise_scale=SCALES[cfg["trial"]]),
            "新旧推理参数不符")
    return cfg


if __name__=="__main__":
    select()
