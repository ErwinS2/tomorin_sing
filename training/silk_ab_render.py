"""A two-by-two listening experiment on D with locked training and song inputs."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from assets import ROOT,architecture_preset,digest,local_voice
from cover import audio,silk,voice
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin as m, thermal
from training.body_inputs import WORK,SR,LENGTH,MARGIN,WINDOW,TITLES,pcm,read,record,source
from training.body_render import CORE,PROFILE,STEP,RATE,match,verify
from training.silk_listen import BASE as PRIOR
from cover.silk_ab import MODES,Variant,GAP_DB,RANDOM_REDUCTION
from training.silk_metrics import analyze
from training.sep_render import load_wav
from training.verify_ballads import require

BASE = ROOT/"训练记录"/"D版毛刺对照"
SITE = BASE/"site"
ROOM = .08


def models():
    model,index = local_voice("silk")
    info = dict(silk=architecture_preset("silk"),modes=MODES,step=STEP,rate=RATE,room=ROOM,
                profile=PROFILE,lift=True,auto_guide=True,compress=True,gap_db=GAP_DB,
                random_reduction=RANDOM_REDUCTION,adapter=digest(ROOT/"cover/silk_ab.py"))
    return model,index,info


def render(inputs,session,loaded,*,seed=PROFILE['synthesis_seed'],arms='ABCD'):
    guide = inputs["dry"]
    x,pitch,cuts,plan = session.analyze(guide,STEP)
    stats = {}
    reference = enhance(guide.copy(),pitch,report=stats)
    if not np.array_equal(reference,guide):
        x,pitch,cuts,plan = session.analyze(reference,STEP)
    require(plan["rvc_semitones"]==plan["backing_semitones"]==STEP and not
            plan["vocal_post_semitones"],"移调配置不一致")
    band = audio.shift_stereo(inputs["song"]-inputs["lead"],STEP)
    waves = dict(orig=inputs["song"][CORE].copy())
    cache = {}
    for key in arms:
        mode = MODES[key]
        thermal.pause_if_hot(block=True)
        selected = (loaded[0],Variant(loaded[1],mode),*loaded[2:])
        cfg = dict(plan,**PROFILE)
        cfg['synthesis_seed'] = seed
        y = voice.convert(x,pitch,cuts,cfg,"cuda",RATE,len(guide),lambda *_:None,
                    loaded=selected,feature_cache=cache)
        require(cfg["conditioning"]=="pitch","清浊分支未启用")
        y = audio.ride_voice(reference,y)
        dry = compress_vocal(lift_voice(y,pitch,enabled=True))
        wet = audio.room(dry,ROOM)
        waves[key+"_dry"] = np.column_stack((dry[CORE],dry[CORE]))
        waves[key+"_mix"] = (band+wet)[CORE].copy()
        waves[key+"_room"] = (wet-dry[:,None])[CORE].copy()
        print(key,mode,"已转换",flush=True)
    return waves,dict(cuts=cuts,guide_stats=stats,plan=plan)


def diagnostics(i,guide,waves):
    metrics = analyze(guide,waves)
    previous = read(PRIOR/"work"/str(i)/"metrics.json")
    old_path = PRIOR/"site"/"audio"/str(i)/"D_dry.wav"
    require(digest(old_path)==previous["checks"]["files"]["D_dry"]["sha256"],
            "D 原件有变化")
    y = load_wav(old_path,LENGTH*SR,"PCM_24")
    r = float(np.corrcoef(y[:,0],waves["A_dry"][:,0])[0,1])
    require(np.array_equal(y,waves["A_dry"]),"未能逐采样复现原 D")
    metrics["prior_correlation"] = dict(A=r)
    metrics["prior_exact"] = bool(np.array_equal(y,waves["A_dry"]))
    return metrics


def run(songs,audit=False):
    model,index,info = models()
    if not audit:
        os.environ["RVC_THERMAL_GUARD"]="1"
        torch.set_num_threads(4)
        session = m.Session(bundle=({"silk":(model,index)},{"silk":info}))
        loaded = silk.load_voice(model,index,"cuda",RATE,"joint")
    for i in songs:
        print(TITLES[i],flush=True)
        inputs = WORK/str(i)
        folder = BASE/"work"/str(i)
        out = SITE/"audio"/str(i)
        meta = read(inputs/"input.json")
        original,_ = source(i)
        require(meta["margin"]==MARGIN and all(meta[k]==original[k] for k in
                ("title","artist","source","start","duration")),"试听源变化")
        row = dict(meta,settings=info)
        signals = {k:load_wav(inputs/(k+".wav"),WINDOW*SR,"FLOAT") for k in ("song","lead","dry")}
        require(meta["stems"]=={k:pcm(v) for k,v in signals.items()},"分轨变化")
        receipt = folder/"metrics.json"
        if audit:
            saved = read(receipt)
            require(all(saved[k]==v for k,v in row.items()),"配置或输入变更")
            checks = verify(out,saved["target_lufs"],saved["gain_db"])
            require(saved["checks"]==checks,"发布轨道与记录不符")
            waves = {k+"_dry":load_wav(out/(k+"_dry.wav"),LENGTH*SR,"PCM_24") for k in MODES}
            require(all(saved[k]==v for k,v in diagnostics(i,signals["dry"],waves).items()),
                    "发布指标与本地复核不符")
        else:
            waves,details = render(signals,session,loaded)
            target,gains = match(waves)
            out.mkdir(exist_ok=True,parents=True)
            folder.mkdir(exist_ok=True,parents=True)
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                for name,x in waves.items():
                    audio.save(stage/(name+".wav"),x,final=True)
                checks = verify(stage,target,gains)
                dry = {k+"_dry":load_wav(stage/(k+"_dry.wav"),LENGTH*SR,"PCM_24") for k in MODES}
                row.update(**details,**diagnostics(i,signals["dry"],dry),
                           target_lufs=target,gain_db=gains,checks=checks)
                for suffix in ("dry","mix","room"):
                    ref = PRIOR/"site"/"audio"/str(i)/f"D_{suffix}.wav"
                    require(checks["files"][f"A_{suffix}"]["sha256"]==digest(ref),
                            f"D 参考轨 {suffix} 与上轮不同")
                for path in stage.glob("*.wav"):
                    path.replace(out/path.name)
            record(receipt,**row)
        print(f"13 轨通过，响度极差 {checks['spread_lu']:.6f} LU，最高 {checks['peak_dbtp']:.3f} dBTP",flush=True)
    require(models()[-1]==info,"权重在渲染期间发生变化")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs",nargs="+",type=int,choices=range(4),default=range(4))
    ap.add_argument("--audit",action="store_true")
    args = ap.parse_args()
    run(args.songs,args.audit)
