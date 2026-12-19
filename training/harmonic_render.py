"""Four matched conversions: pitch, prior combination, new natural and new rich."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from assets import architecture_preset,digest,local_voice
from cover import audio,fullness,harmonic,voice
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin as m, thermal
from training.body_inputs import WORK,SR,LENGTH,MARGIN,WINDOW,TITLES,pcm,read,record,source
from training.body_render import CORE,PROFILE,STEP,RATE,match,verify
from training.harmonic_listen import BASE,SITE
from training.harmonic_metrics import analyze
from training.sep_render import load_wav
from training.verify_ballads import require

MODES = dict(A="base",B="both",C="natural",D="rich")
ROOM = .08


def models():
    old,index = local_voice("archPitch")
    new,index2 = local_voice("harmonic")
    require(index.samefile(index2),"两版需要共用原检索库")
    info = dict(archPitch=architecture_preset("archPitch"),harmonic=architecture_preset("harmonic"),
                modes=MODES,old=digest(old),index=digest(index),new=digest(new),
                step=STEP,rate=RATE,room=ROOM,profile=PROFILE,lift=True,auto_guide=True,compress=True)
    return old,new,index,info


def load(old,new,index):
    before = voice.load_voice(old,index,"cuda",RATE)
    net,sr = harmonic.load_synth(new,"cuda")
    return before,(before[0],net,sr,before[3])


def render(inputs,session,pair):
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
    for key,mode in MODES.items():
        thermal.pause_if_hot(block=True)
        selected = pair[int(key in "CD")]
        if key in "CD":
            selected[1].dec.mode = mode
        cfg = dict(plan,**PROFILE)
        convert = fullness.convert_source if key=="B" else voice.convert
        y = convert(x,pitch,cuts,cfg,"cuda",RATE,len(guide),lambda *_:None,
                    loaded=selected,feature_cache=cache)
        require(cfg["conditioning"]=="pitch","清浊分支未启用")
        y = audio.ride_voice(reference,y)
        if key=="B":
            y = fullness.reshape_dynamics(y,pitch,cfg)
        dry = compress_vocal(lift_voice(y,pitch,enabled=True))
        wet = audio.room(dry,ROOM)
        waves[key+"_dry"] = np.column_stack((dry[CORE],dry[CORE]))
        waves[key+"_mix"] = (band+wet)[CORE].copy()
        waves[key+"_room"] = (wet-dry[:,None])[CORE].copy()
        print(key,mode,"已转换",flush=True)
    return waves,dict(cuts=cuts,guide_stats=stats,plan=plan)


def diagnostics(guide,waves):
    metrics = analyze(guide,waves)
    # Establish the isolated C/D effect with the same frames as the other comparison.
    swapped = dict(waves,A_dry=waves["C_dry"],C_dry=waves["A_dry"])
    other = analyze(guide,swapped)
    relative = other["analysis"]["D"]
    metrics["D_vs_C"] = dict(registers=relative["registers"],summary=relative["vs_A"],
                             review=other["review"])
    return metrics


def run(songs,audit=False):
    old,new,index,info = models()
    if not audit:
        os.environ["RVC_THERMAL_GUARD"]="1"
        torch.set_num_threads(4)
        session = m.Session(bundle=({"harmonic":(new,index)},{"harmonic":info}))
        pair = load(old,new,index)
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
            require(all(saved[k]==v for k,v in diagnostics(signals["dry"],waves).items()),
                    "发布指标与本地复核不符")
        else:
            waves,details = render(signals,session,pair)
            target,gains = match(waves)
            out.mkdir(exist_ok=True,parents=True)
            folder.mkdir(exist_ok=True,parents=True)
            with TemporaryDirectory(dir=folder) as tmp:
                stage = Path(tmp)
                for name,x in waves.items():
                    audio.save(stage/(name+".wav"),x,final=True)
                checks = verify(stage,target,gains)
                dry = {k+"_dry":load_wav(stage/(k+"_dry.wav"),LENGTH*SR,"PCM_24") for k in MODES}
                old_run = read(inputs/"metrics.json")
                correlations = {}
                for key,previous in (("A","A"),("B","D")):
                    old_path = WORK.parent/"site"/"audio"/str(i)/(previous+"_dry.wav")
                    require(digest(old_path)==old_run["checks"]["files"][previous+"_dry"]["sha256"],
                            "上一轮对照音轨已变化")
                    y = load_wav(old_path,LENGTH*SR,"PCM_24")
                    r = float(np.corrcoef(y[:,0],dry[key+"_dry"][:,0])[0,1])
                    require(r>.9999,"旧基线未能复现")
                    correlations[key] = r
                row.update(**details,**diagnostics(signals["dry"],dry),prior_correlation=correlations,
                           target_lufs=target,gain_db=gains,checks=checks)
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
