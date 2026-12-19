"""H vs J. Same frozen E take, same H renderer and six inserts; only backing input changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT,digest,stage06_preset
from cover import audio,fusion
from training import parts_band as j, fusion_render as h
from training.body_inputs import SR,LENGTH,pcm,read,record
from training.body_render import CORE
from training.parts_listen import BASE,SITE,SONGS,FILES,GROUPS
from training.sep_render import load_wav
from training.verify_ballads import require


def verify(folder):
    files={}
    for k in FILES:
        path=folder/(k+".wav")
        y=load_wav(path,LENGTH*SR,"PCM_24")
        peak,lufs=float(audio.true_peak(y)),float(audio.loudness(y))
        require(peak<=-1.1 and np.isfinite(lufs),"试听峰值或响度异常")
        files[k]=dict(sha256=digest(path),lufs=lufs,dbtp=peak)
    spread={name:float(np.ptp([files[k]["lufs"] for k in keys])) for name,keys in GROUPS.items()}
    require(max(spread.values())<.01 and len({v["sha256"] for v in files.values()})==6,"等响或音轨异常")
    return dict(files=files,spreads=spread)


def originals(i,row,hr):
    paths={}
    for key,name in (("H_band","B_band"),("back","back"),("orig","orig"),("H_mix","H_mix")):
        prev,recording=(h,hr) if key=="H_mix" else (h.c,row)
        path=prev.SITE/"audio"/str(i)/(name+".wav")
        require(digest(path)==recording["checks"]["files"][name]["sha256"],"原轨或基准 H 变化")
        paths[key]=path
    return paths


def publish(folder,paths,band,mix):
    gains={}
    for kind,keys in GROUPS.items():
        ref,base,current=keys
        x=h.c.excerpt(mix if current=="J_mix" else band)
        old=load_wav(paths[base],LENGTH*SR,"PCM_24")
        gain=audio.loudness(old)-audio.loudness(x)
        x*=np.float32(audio.gain(gain))
        # If the new transients need headroom, attenuate the entire comparison group.
        trim=min(0.,-1.20-float(audio.true_peak(x)))
        gains[kind]=dict(shared_db=trim,j_db=gain+trim)
        audio.save(folder/(current+".wav"),x*audio.gain(trim),final=True)
        for k in (ref,base):
            dest=folder/(k+".wav")
            if trim:
                audio.save(dest,load_wav(paths[k],LENGTH*SR,"PCM_24")*audio.gain(trim),final=True)
            else:
                try:
                    dest.hardlink_to(paths[k])
                except OSError:
                    shutil.copyfile(paths[k],dest)
                require(digest(dest)==digest(paths[k]),"参考音频不一致")
    return verify(folder),gains


def run_one(i,voice,audit):
    row,sig,dry,old,hz,config=j.prep.inputs(i,voice)
    hr=read(h.BASE/"work"/str(i)/"metrics.json")
    paths=originals(i,row,hr)
    identity=dict(voice=voice,source=config,dry=pcm(dry),hz=pcm(hz),h_mix=digest(paths["H_mix"]),
                  h_band=digest(paths["H_band"]),code=j.recipe(),renderer=digest(Path(__file__)))
    work=BASE/"work"/str(i)
    out=SITE/"audio"/str(i)
    report=work/"metrics.json"
    if report.is_file() or audit:
        result=read(report)
        require(result["identity"]==identity and result["checks"]==verify(out),"对照来源或试听轨变化")
    else:
        print("渲染",i,row["title"],flush=True)
        new,log=j.checked(i,config)
        require(log["input"]["config"]["original"]==pcm(sig["song"]-sig["lead"]),
                "原伴奏未对齐")
        mix,wet,_,back,params=fusion.render(sig["song"],new,dry,sig["dry"],hz,row["pitch"],0.,row["room"],
                                          compress=True,original_lead=sig["lead"])
        prod=params["production"]
        require(prod["plugins"]==hr["parameters"]["production"]["plugins"] and not prod["fallbacks"]
                and "Pro-C 2 · 总线" in prod["plugin_settings"],"插件链未复现 "+str(prod["fallbacks"]))
        require(pcm(new)==log["pcm"] and pcm(dry)==identity["dry"] and pcm(hz)==identity["hz"],
                "同一人声与伴奏输入发生变化")
        scale=np.float32(audio.gain(params["mix_gain_db"]))
        stats=h.c.evaluate.mix_stats(mix[CORE],wet[CORE]*scale,back[CORE]*scale)
        require(stats["reconstruction"]["max_abs_error"]<2e-6,"混音分轨重建失败")
        work.mkdir(parents=True,exist_ok=True)
        out.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=work) as tmp:
            folder=Path(tmp)
            checks,gains=publish(folder,paths,new,mix)
            for key in FILES:
                path=folder/(key+".wav")
                dest=out/path.name
                if dest.exists():
                    require(digest(dest)==digest(path),"目标位置有其他音轨")
                else:
                    path.rename(dest)
        result={k:row[k] for k in ("title","artist","start","duration","margin","pitch","room")}
        result.update(identity=identity,band=log,parameters=params,checks=checks,gains=gains,
                      mix=dict(H=hr["mix"]["H"],J=stats))
        record(report,**result)
    print("通过",i,row["title"],result["checks"]["spreads"],result["parameters"]["production"]["plugins"],flush=True)


def run(songs=SONGS,audit=False,workers=1):
    voice=stage06_preset()["weights"]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda i:run_one(i,voice,audit),dict.fromkeys(songs)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--workers",type=int,choices=[1,2],default=1)
    parser.add_argument("--songs",nargs="+",type=int,choices=SONGS,default=SONGS)
    args=parser.parse_args()
    run(args.songs,args.audit,args.workers)
