"""Render one H final per accepted C excerpt. Never re-infer E or re-pitch an instrument."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT,digest,stage06_preset
from cover import audio,fusion
from training import mix_render as c
from training.body_inputs import SR,LENGTH,read,record,pcm
from training.fusion_listen import BASE,SITE,SONGS,FILES
from training.sep_render import load_wav
from training.verify_ballads import require


def signatures():
    return {k:digest(ROOT/k) for k in ("cover/fusion.py","cover/fusion_vst.py","training/fusion_render.py")}


def verify(folder):
    files={}
    for key in FILES:
        path=folder/(key+".wav")
        wave=load_wav(path,SR*LENGTH,"PCM_24")
        peak,level=float(audio.true_peak(wave)),float(audio.loudness(wave))
        require(peak<=-1.1 and np.isfinite(level),key+" 试听电平异常")
        files[key]=dict(sha256=digest(path),dbtp=peak,lufs=level)
    spread=float(np.ptp([v["lufs"] for v in files.values()]))
    require(spread<.01 and len(set(v["sha256"] for v in files.values()))==3,"C/H 等响或版本异常")
    return dict(files=files,spread=spread)


def checked_inputs(i,voice_hash):
    prev=c.BASE/"work"/str(i)/"metrics.json"
    row=read(prev)
    source=c.SITE/"audio"/str(i)
    meta,sig=c.prep.stage.previous.inputs.load(i)
    require(all(row[k]==v for k,v in meta.items()) and row["code"]==c.signatures(),"C 版配置变化")
    for key in ("orig","C_mix"):
        require(digest(source/(key+".wav"))==row["checks"]["files"][key]["sha256"],"C 版存档变化")
    proof,fp=c.prep.ready(i)
    require(row["source_proof"]==proof and proof["weights"]==voice_hash,"E 版缓存来源不符")
    with np.load(fp,allow_pickle=False) as z:
        dry,band,hz=z["dry"],z["new"],z["hz"]
    for x in (dry,band,hz):
        x.setflags(write=False)
    identity=dict(voice=voice_hash,original_report=digest(prev),cache=proof["sha256"],
                  backing_pcm=pcm(band),dry_pcm=pcm(dry),hz=pcm(hz),baseline=row["checks"]["files"]["C_mix"]["sha256"])
    return row,source,sig,dry,band,hz,identity


def publish(folder,source,mix):
    ref=load_wav(source/"C_mix.wav",SR*LENGTH,"PCM_24")
    orig=load_wav(source/"orig.wav",SR*LENGTH,"PCM_24")
    target=audio.loudness(ref)
    gain=target-audio.loudness(mix)
    mix=mix*np.float32(audio.gain(gain))
    trim=min(0.,-1.20-float(audio.true_peak(mix)))
    mix*=np.float32(audio.gain(trim))
    for key,x in (("orig",orig),("C_mix",ref)):
        path=folder/(key+".wav")
        original=source/path.name
        if trim:
            audio.save(path,x*np.float32(audio.gain(trim)),final=True)
        else:
            try:
                path.hardlink_to(original)
            except OSError:
                shutil.copyfile(original,path)
            require(digest(path)==digest(original),"C 版原音轨变化")
    audio.save(folder/"H_mix.wav",mix,final=True)
    checks=verify(folder)
    other=load_wav(folder/"C_mix.wav",SR*LENGTH,"PCM_24")
    difference=20*np.log10(max(1.e-12,np.linalg.norm(mix-other)/np.linalg.norm(other)))
    require(-65.<difference<-6.,"曲目或混音差异需检查")
    return dict(checks=checks,gain_h_db=gain+trim,common_trim_db=trim,
                relative_change_db=float(difference))


def run(songs=SONGS,audit=False):
    voice=stage06_preset()["weights"]
    for i in songs:
        row,source,sig,dry,band,hz,identity=checked_inputs(i,voice)
        folder=SITE/"audio"/str(i)
        work=BASE/"work"/str(i)
        report=work/"metrics.json"
        if audit or report.is_file():
            info=read(report)
            require(info["identity"]==identity and info["code"]==signatures()
                    and info["checks"]==verify(folder),"H 对照来源或文件发生变化")
        else:
            print("制作",i,row["title"],flush=True)
            proof={}
            def check_baseline(mix,cb,metrics):
                ref=load_wav(source/"C_mix.wav",SR*LENGTH,"PCM_24")
                delta=c.excerpt(mix)*audio.gain(row["gain_db"]["C_mix"])-ref
                proof.update(c_error=float(np.max(abs(delta))),c_bed_pcm=pcm(cb))
                require(proof["c_error"]<1.e-5 and not metrics["production"]["fallbacks"],
                        "未能复现原 C 版或原插件失效")
            mix,wet,_,back,params=fusion.render(sig["song"],band,dry,sig["dry"],hz,row["pitch"],
                0.,row["room"],compress=True,original_lead=sig["lead"],baseline_check=check_baseline)
            require(identity["backing_pcm"]==pcm(band) and identity["dry_pcm"]==pcm(dry),"输入有变化")
            prod=params["production"]
            require(set(prod["plugins"])=={"Pro-DS","Pro-C 2","ValhallaPlate","Pro-Q 4",
                                         "Saturn 2","ValhallaVintageVerb"} and not prod["fallbacks"]
                    and "Pro-C 2 · 总线" in prod["plugin_settings"],str(prod["fallbacks"])+" 插件不完整")
            scale=np.float32(audio.gain(params["mix_gain_db"]))
            h=c.evaluate.mix_stats(mix[c.CORE],wet[c.CORE]*scale,back[c.CORE]*scale)
            require(h["reconstruction"]["max_abs_error"]<2.e-6,"分轨重建失败")
            work.mkdir(parents=True,exist_ok=True)
            folder.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=work) as tmp:
                data=publish(Path(tmp),source,c.excerpt(mix))
                for key in FILES:
                    path=Path(tmp)/(key+".wav")
                    dest=folder/path.name
                    if dest.exists():
                        require(digest(dest)==digest(path),"遇到其他版本的音轨")
                    else:
                        path.rename(dest)
            info={k:row[k] for k in ("title","artist","start","duration","margin","pitch","room")}
            info.update(identity=identity,proof=proof,parameters=params,code=signatures(),
                        mix=dict(C=row["mix"]["C"],H=h),**data)
            record(report,**info)
        print("通过",i,row["title"],round(info["relative_change_db"],2),
              "dB",info["checks"]["spread"],info["parameters"]["production"]["plugins"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--songs",nargs="+",type=int,choices=SONGS,default=SONGS)
    args=parser.parse_args()
    run(args.songs,audit=args.audit)
