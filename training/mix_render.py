"""Matched E listening comparison. No vocal-model or index changes."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT,digest
from cover import audio,production
from cover.mix_compressor import compress_vocal
from training import mix_prepare as prep, mix_evaluate as evaluate
from training.body_inputs import SR,LENGTH,read,record
from training.body_render import CORE, STEP
from training.mix_listen import BASE, SITE, SONGS, GROUPS, FILES
from training.sep_render import load_wav
from training.verify_ballads import require

ROOM=.08


def signatures():
    return {k:digest(ROOT/k) for k in (
        "cover/studio_plugins.py","cover/production.py","cover/backing.py","cover/beat_mask.py",
        "training/mix_render.py","training/mix_evaluate.py","training/mix_prepare.py")}


def excerpt(x):
    z=x[CORE].copy()
    fade=np.sin(np.linspace(0,np.pi/2,round(.075*SR)))[:,None]**2
    z[:len(fade)]*=fade
    z[-len(fade):]*=fade[::-1]
    return z


def match(waves):
    gains={}
    for group,keys in GROUPS.items():
        for k in keys:
            y=waves[k]
            gains[k]=-16.-audio.loudness(y)
            y*=np.float32(audio.gain(gains[k]))
        trim=min(0., -1.25-max(float(audio.true_peak(waves[k])) for k in keys))
        for k in keys:
            waves[k]*=np.float32(audio.gain(trim))
            gains[k]+=trim
    return gains


def verify(folder):
    files={}
    for k in FILES:
        p=folder/(k+".wav")
        y=load_wav(p,SR*LENGTH,"PCM_24")
        peak=float(audio.true_peak(y))
        level=float(audio.loudness(y))
        require(peak<=-1.1 and np.isfinite(level),k+" 试听电平异常")
        files[k]=dict(sha256=digest(p),dbtp=peak,lufs=level)
    spread={name:float(np.ptp([files[k]["lufs"] for k in keys])) for name,keys in GROUPS.items()}
    require(max(spread.values())<.025,"组内等响失败")
    return dict(files=files,spreads=spread)


def render(i,meta,sig):
    proof,fp=prep.ready(i)
    with np.load(fp) as z:
        dry,hz,old,new=(z[k] for k in ("dry","hz","old","new"))
    original=sig["song"]-sig["lead"]
    old_dry=compress_vocal(dry)
    prev=audio.room(old_dry,ROOM)
    current,wet,direct,band,params=production.render(
        sig["song"],new,dry,sig["dry"],hz,STEP,0.,ROOM,compress=True,mode="auto")
    used=params["production"]["plugins"]
    require(used==["Pro-DS","Pro-C 2","ValhallaPlate"],
            f"本机插件未全部生效，取消本次插件对照 {params['production']['fallbacks']}")
    waves=dict(orig=sig["song"],back=original,A_band=old,B_band=new,A_vocal=prev,C_vocal=wet,
               A_mix=old+prev,B_mix=new+prev,C_mix=current)
    stats=evaluate.analyze(original[CORE],old[CORE],new[CORE],STEP)
    mix={}
    for k,w,b in (("A",prev,old),("B",prev,new),("C",wet,band)):
        scale=np.float32(audio.gain(params["mix_gain_db"]) if k=="C" else 1.)
        mix[k]=evaluate.mix_stats(waves[k+"_mix"][CORE],w[CORE]*scale,b[CORE]*scale)
        require(mix[k]["reconstruction"]["max_abs_error"]<2e-6,"混音分轨未正确重建")
    waves={k:excerpt(v) for k,v in waves.items()}
    gains=match(waves)
    # Equal-level A should reproduce the already accepted E mix, not just the same lyrics.
    ref=read(prep.stage.BASE/"work"/str(i)/"metrics.json")
    p=prep.stage.SITE/"audio"/str(i)/"E_mix.wav"
    require(digest(p)==ref["checks"]["files"]["E_mix"]["sha256"],"历史混音变化")
    anchor=load_wav(p,LENGTH*SR,"PCM_24")
    err=float(abs(waves["A_mix"]-anchor*audio.gain(gains["A_mix"]-ref["gain_db"]["E_mix"])).max())
    require(err<1.e-5,"A 路径未复现之前的 E 混音")
    info=dict(meta,pitch=STEP,room=ROOM,code=signatures(),source_proof=proof,
              gain_db=gains,previous_error=err,parameters=params,backing=stats,mix=mix)
    return waves,info


def run(songs=SONGS,*,audit=False):
    for i in songs:
        meta,sig=prep.stage.previous.inputs.load(i)
        work=BASE/"work"/str(i)
        out=SITE/"audio"/str(i)
        report=work/"metrics.json"
        if audit or report.is_file():
            row=read(report)
            require(row["code"]==signatures() and row["checks"]==verify(out)
                    and all(row[k]==v for k,v in meta.items())
                    and row["source_proof"]["config"]==prep.identity(i),"试听配置或内容发生变化")
        else:
            print("制作",i,meta["title"],flush=True)
            waves,row=render(i,meta,sig)
            work.mkdir(exist_ok=True,parents=True)
            out.mkdir(exist_ok=True,parents=True)
            with TemporaryDirectory(dir=work) as tmp:
                folder=Path(tmp)
                for k,y in waves.items():
                    audio.save(folder/(k+".wav"),y,final=True)
                row["checks"]=verify(folder)
                for p in folder.glob("*.wav"):
                    p.replace(out/p.name)
            record(report,**row)
        print("通过",i,row["title"],row["previous_error"],row["parameters"]["production"]["plugins"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--songs",nargs="+",type=int,choices=SONGS,default=SONGS)
    args=parser.parse_args()
    run(args.songs,audit=args.audit)
