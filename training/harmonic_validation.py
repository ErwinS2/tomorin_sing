"""Independent pitch check on 茜 and speaker-reference comparison of four dry trials."""
import argparse
import os
import numpy as np
import soxr
import torch

from assets import ROOT,digest
from cover import audio,voice
from cover.pitch import note_metrics
from training import mandarin as m,thermal
from training.harmonic_render import BASE,SITE,TITLES,MODES,RATE,PROFILE,models,load,read,record,load_wav,SR
from training.retrieval_similarity import speaker
from training.verify_ballads import require


def reference():
    """WeSpeaker is a similarity diagnostic, not a quality or fullness score."""
    cosine = speaker()
    items = []
    for i,title in enumerate(TITLES):
        metrics = read(BASE/"work"/str(i)/"metrics.json")
        row = {}
        for key in MODES:
            path = SITE/"audio"/str(i)/(key+"_dry.wav")
            require(digest(path)==metrics["checks"]["files"][key+"_dry"]["sha256"],"已发布音轨变化")
            y = load_wav(path,16*SR,"PCM_24").mean(axis=1)
            row[key] = float(cosine(soxr.resample(y,SR,16000)))
            require(-1.00001<=row[key]<=1.00001,"参考声纹异常")
        items.append(dict(title=title,score=row))
    means = {k:round(float(np.mean([r["score"][k] for r in items])),5) for k in MODES}
    print("四首歌的参考声纹余弦均值",means)
    record(BASE/"声纹参考.json",items=items,means=means)


def heldout():
    """Use the archived, isolated held-out vocal. Do not run a separator on this file."""
    ref = ROOT/"训练素材"/"分离"/"茜-双模型.wav"
    sha = digest(ref)
    require(sha==read(ROOT/"训练记录"/"精训"/"评估-20.json")["source_sha256"],"独立验证音轨变化")
    old,new,index,info = models()
    stem = audio.decode(ref,0,None)
    session = m.Session(bundle=({"harmonic":(new,index)},{"harmonic":info}))
    x,pitch,cuts,plan = session.analyze(stem,0)
    rms = audio.rms10(x,16000)
    pair = load(old,new,index)
    # Share time-aligned HuBERT and index results across all three runs.
    rows,cache = {},{}
    def progress(*_):
        thermal.pause_if_hot()
    for key in "ACD":
        thermal.pause_if_hot(block=True)
        loaded = pair[int(key!="A")]
        if key!="A":
            loaded[1].dec.mode = MODES[key]
        y = voice.convert(x,pitch,cuts,dict(plan,**PROFILE),"cuda",RATE,len(stem),
                          progress,loaded=loaded,feature_cache=cache)
        dry = audio.ride_voice(stem,y)
        _,out,_,_ = session.analyze(np.column_stack((dry,dry)),0)
        require(len(out)==len(pitch) and np.isfinite(dry).all(),"独立回唱异常")
        row = {name:note_metrics(pitch,out,rms,0,threshold=limit)
               for name,limit in (("all",55),("high",392),("c5",523.25))}
        rows[key] = row
        print(key,"全段",row["all"],"高音",row["high"],flush=True)
    record(BASE/"茜独立回唱.json",source=sha,settings=info,results=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("speaker","heldout"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    os.environ["RVC_THERMAL_GUARD"]="1"
    if args.mode=="speaker":
        reference()
    else:
        heldout()
