"""Check E against the archived paired seeds at the three Mandarin and two English regressions."""
import os
import numpy as np
import torch

from cover import audio, stage06_infer
from cover.guide_auto import enhance
from cover.voice_body import lift_voice
from cover.mix_compressor import compress_vocal
from training import onset_ablation as ab, mandarin, thermal
from training.stage06_render import dependencies, BASE, SITE, read, record, CORE, PROFILE, STEP, RATE, SR
from training.phase4_metrics import spikes
from training.verify_ballads import require
from training.sep_render import load_wav


def check_archived(i, y, receipt):
    actual = y[CORE].copy()
    fade = np.sin(np.linspace(0,np.pi/2,round(.075*SR)))**2
    actual[:len(fade)] *= fade
    actual[-len(fade):] *= fade[::-1]
    actual *= np.float32(audio.gain(receipt["gain_db"]["E_dry"]))
    previous = load_wav(SITE/"audio"/str(i)/"E_dry.wav", 16*SR,"PCM_24")[:,0]
    err = float(abs(actual-previous).max())
    require(err<1.e-5, "同种子回放 E 有差异")
    return err


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    os.environ["RVC_THERMAL_GUARD"]="1"
    model,index,_,settings=dependencies()
    session=mandarin.Session(bundle=({},{}))
    loaded=stage06_infer.bundle(model,index,"cuda")
    report=dict(weights=settings["stage"]["weights"],words=[],english=[],replay={})
    for i in (3,7):
        receipt=read(BASE/"work"/str(i)/"metrics.json")
        meta,signals=ab.load(i)
        require(receipt["settings"]==settings and receipt["stems"]==meta["stems"],"E 试听配置变化")
        guide=signals["dry"]
        x,hz,cuts,plan=session.analyze(guide,STEP)
        ref=enhance(guide.copy(),hz,report={})
        if not np.array_equal(ref,guide):
            x,hz,cuts,plan=session.analyze(ref,STEP)
        cache={}
        if i==3:
            archive=read(ab.OUT/"消融数据.json")
            frozen=read(ab.OUT/"架构预览.json")
            require(ab.measure(ref)==archive["guide"]==frozen["guide"],"中文导唱信号变化")
            def ratio(values):
                return [a["bands"][0]-b["bands"][0] for a,b in zip(values,archive["guide"],strict=True)]
        else:
            old=read(ab.OUT/"英文异常复核.json")
            require(meta["title"]==old["title"],"英文曲目不对应")
            def english(values):
                return [a["peak_db"]-b["peak_db"] for a,b in zip(values,old["guide"],strict=True)]
        for seed in (ab.SEEDS if i==3 else ab.SEEDS[:3]):
            thermal.pause_if_hot(block=True)
            cfg=dict(plan,**PROFILE)
            cfg["synthesis_seed"]=seed
            dry=stage06_infer.synthesize(x,hz,cuts,cfg,"cuda",RATE,ref,lambda *_:None,
                                         loaded=loaded,feature_cache=cache)
            y=compress_vocal(lift_voice(dry,hz,enabled=True))
            if seed==2026:
                report["replay"][str(i)]=check_archived(i,y,receipt)
            if i==3:
                def score(data,arm):
                    return next(r["score"] for r in data["runs"] if r["seed"]==seed and r["arm"]==arm)
                values=ab.measure(y)
                item=dict(seed=seed,D=ratio(score(archive,"D")),preview=ratio(score(frozen,"next")),
                          E=ratio(values),centroid_ms=[a["centroid_ms"]-b["centroid_ms"]
                          for a,b in zip(values,archive["guide"],strict=True)])
                report["words"].append(item)
            else:
                def previous(key):
                    return english(next(r["score"] for r in old["rows"] if r["seed"]==seed and r["key"]==key))
                tr=spikes(y[CORE])
                peaks=[dict(peak_db=float(tr[j-4:j+8].max())) for j in old["centers"]]
                item=dict(seed=seed,D=previous("D"),preview=previous("next"),E=english(peaks))
                report["english"].append(item)
            print(i, seed, np.round(item["E"],2),flush=True)
    for field in ("words","english"):
        rows=report[field]
        report[field+"_mean"]={k:np.mean([r[k] for r in rows],axis=0).tolist()
                               for k in rows[0] if k!="seed"}
        print(field,report[field+"_mean"],flush=True)
    record(BASE/"重复种子复核.json",**report)
    return report


if __name__=="__main__":
    run()
