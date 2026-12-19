"""Rebuild and verify F. Pair the full dry stems and real J/K masters."""
import argparse
from pathlib import Path
import math
from time import monotonic
import numpy as np
import soundfile as sf
from training.sources07 import BASE, load, freeze, read, write, digest
from cover import audio

HOME=BASE/"独立重训"
AUDITION=BASE/"试听"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def final_weights():
    from training import train07 as t
    config=read(HOME/"训练配置.json")
    info=read(HOME/"训练完成.json")
    steps=t.EPOCHS*math.ceil(config["clips"]/t.BATCH)
    check(config["parent"] is None and config["seed"]==t.SEED and
          config["generator"]==digest(t.verified("pretrained_v2/f0G40k.pth")) and
          config["discriminator"]==digest(t.verified("pretrained_v2/f0D40k.pth")) and
          info["config_sha"]==digest(HOME/"训练配置.json") and info["epoch"]==t.EPOCHS and
          info["steps"]==steps and info["weights"]==digest(t.MODEL/"voice.pth") and
          info["index"]==config["index"]==digest(t.data07.INDEX), "重训或索引校验失败")
    for key,value in config["code"].items():
        check(digest(t.ROOT/key)==value, "训练实现已变更 "+key)
    return info


def f_bundle(device,shared=None):
    import torch
    from training import train07 as t
    from cover import voice, performance as perf, conditioner, silk
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    info=final_weights()
    row=torch.load(t.MODEL/"voice.pth",map_location="cpu",weights_only=True)
    cfg=row["config"]
    check(row.get("stage07_version")==t.VERSION and row.get("factors")==list(t.FACTORS)
          and row.get("performance_version")==perf.VERSION and row.get("version")=="v2"
          and row.get("f0")==1 and row.get("sr")=="40k" and conditioner.mode_from(row)=="pitch"
          and cfg==t.pt.CONFIG and row["epoch"]==info["epoch"] and row["steps"]==info["steps"]
          and all(torch.isfinite(p).all() for p in row["weight"].values()),"不是本次训练的 F")
    trunk=SynthesizerTrnMs768NSFsid(*cfg,is_half=False)
    conditioner.attach(trunk,"pitch")
    silk.attach(trunk)
    del trunk.enc_q
    net=t.Voice07(trunk)
    net.load_state_dict(row["weight"],strict=True)
    trunk.remove_weight_norm()
    net=net.eval().requires_grad_(False).to(device)
    hubert=shared[0] if shared is not None else voice.load_hubert(device)
    return hubert,net,40000,voice.Retrieval(t.data07.INDEX)


def dry_f(i):
    import torch
    from training.ablate07 import stamp, save
    from cover import stage06_infer as E
    from cover.voice_body import lift_voice
    from training import thermal
    torch.set_num_threads(6)
    freeze()
    now=monotonic()
    x,row=load(i)
    folder=BASE/str(i)/"dry"
    baseline=read(folder/"E.json")
    device=baseline["device"]
    info=final_weights()
    ref=x.get("ref",x["guide"])
    plan=dict(row["plan"],synthesis_seed=2026)
    meta=dict(plan=plan,device=device,seed=2026,input=digest(folder.parent/"source.json"),
              guide=stamp(ref),pitch=stamp(x["hz"]),model_sha256=info["weights"],index_sha256=info["index"])
    check(all(meta[k]==baseline[k] for k in ("seed","input","pitch","guide")), "与 E 输入不匹配")
    def progress(done,total):
        if device=="cuda":
            thermal.pause_if_hot(block=True)
        print(i,done,total,flush=True)
    raw=E.synthesize(x["x"],x["hz"],row["cuts"],plan,device,.52,ref,progress,loaded=f_bundle(device))
    dry=lift_voice(raw,x["hz"],enabled=True)
    check(dry.shape==(row["n"],) and dry.dtype==np.float32,"F 时标异常")
    save(folder,"F",dry,dict(**meta,seconds=round(monotonic()-now,2),disabled=None))
    print("干声",i,device,stamp(dry)[:12],flush=True)


def stem(i,version,row):
    folder=BASE/str(i)
    name=folder/"dry"/(version+".npy")
    data=read(name.with_suffix(".json"))
    check(data["input"]==digest(folder/"source.json") and data["frames"]==row["n"] and
          data["sha256"]==digest(name) and not data["disabled"] and data["seed"]==2026 and
          data["plan"]["voice_semitones"]==data["plan"]["backing_semitones"]==7,"干声指纹或参数异常")
    if version=="F":
        info=read(HOME/"训练完成.json")
        check(data["model_sha256"]==info["weights"] and data["index_sha256"]==info["index"],
              "干声与 F 权重不匹配")
    return name,data


def mix(i,version):
    from cover import whole,studio_plugins,fusion_vst
    from training.scores07 import mix_check
    from training.mix_ab07 import PLUGINS
    freeze()
    x,row=load(i)
    path,meta=stem(i,version,row)
    y=np.load(path,allow_pickle=False)
    folder=BASE/str(i)/"mix"
    folder.mkdir(exist_ok=True)
    plugins={k:digest(v) for k,v in {**studio_plugins.PATHS,**fusion_vst.FX}.items()}
    check(set(plugins)==PLUGINS and row["back"]["semitones"]==7,"插件或伴奏不匹配")
    print("K",i,version,flush=True)
    master,wet,_,back,metrics=whole.render(x["song"],x["band"],y,x["guide"],x["hz"],7,0.,.08,
                                          compress=True,mode="whole",original_lead=x["lead"])
    prod=metrics["production"]
    check(not prod["fallbacks"] and set(prod["plugins"])==PLUGINS and
          "Pro-C 2 · 总线" in prod["plugin_settings"], "插件异常 "+str(prod["fallbacks"]))
    test=mix_check(master,wet,back,metrics["mix_gain_db"])
    check(test["passed"] and len(master)==row["n"],"混音验收失败 "+str(test))
    target=folder/(version+".npy")
    np.save(target,master,allow_pickle=False)
    write(target.with_suffix(".json"),dict(sha256=digest(target),test=test,voice=meta["sha256"],
        source=meta["input"],band=row["files"]["band"],plugins=plugins,metrics=metrics))
    print("完成",i,version,test,flush=True)

def publish():
    freeze()
    final_weights()
    results={}
    for i in range(2):
        folder=BASE/str(i)
        _,row=load(i)
        dest=AUDITION/str(i)
        dest.mkdir(exist_ok=True,parents=True)
        expected=read(folder/"mix_ab07.json")["inputs"]["vst3"]
        for category in ("dry","mix"):
            data={}
            def samples(path):
                a=np.load(path,allow_pickle=False,mmap_mode="r")
                return np.repeat(a[:,None],2,axis=1) if a.ndim==1 else a
            paths={}
            for v in ("E","F"):
                path,meta=stem(i,v,row)
                if category=="mix":
                    path=folder/"mix"/(v+".npy")
                    info=read(path.with_suffix(".json"))
                    check(info["sha256"]==digest(path) and info["test"]["passed"] and
                          info["voice"]==meta["sha256"] and info["source"]==meta["input"] and
                          info["band"]==row["files"]["band"] and info["plugins"]==expected,"混音指纹异常")
                y=samples(path)
                data[v]=dict(lufs=float(audio.loudness(y)),peak=float(audio.true_peak(y)),input=digest(path))
                paths[v]=path
            target=min(-16.,*(m["lufs"]-m["peak"]-1.25 for m in data.values()))
            for v,m in data.items():
                gain=target-m["lufs"]
                file=dest/(v+"_"+category+".wav")
                tmp=file.with_suffix(".part.wav")
                source=samples(paths[v])
                for _ in range(3):
                    audio.save(tmp,source*np.float32(audio.gain(gain)),final=True)
                    out,sr=sf.read(tmp,dtype="float32",always_2d=True)
                    level=float(audio.loudness(out))
                    if abs(level-target)<.004:
                        break
                    gain+=target-level
                peak=float(audio.true_peak(out))
                check(peak<=-1.1 and sr==44100 and out.shape==(row["n"],2) and
                      sf.info(tmp).subtype=="PCM_24" and abs(level-target)<.005, "交付验收失败")
                tmp.replace(file)
                m.update(gain_db=gain,output_lufs=level,output_peak=peak,frames=len(out),sha256=digest(file))
            spread=abs(data["E"]["output_lufs"]-data["F"]["output_lufs"])
            check(spread<=.01,"响度不匹配")
            results[f"{i}/{category}"]=dict(versions=data,target_lufs=target,spread=spread,seconds=row["seconds"])
            print(i,category,target,spread,flush=True)
    write(AUDITION/"验收.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry",type=int,choices=[0,1])
    group.add_argument("--mix",nargs=2,metavar=("SONG","VOICE"))
    group.add_argument("--publish",action="store_true")
    args=p.parse_args()
    if args.dry is not None:
        dry_f(args.dry)
    elif args.mix:
        i,v=args.mix
        check(i in ("0","1") and v in ("E","F"),"曲目或版本无效")
        mix(int(i),v)
    else:
        publish()
