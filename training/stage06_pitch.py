"""Partition pitch misses using the original independent pitch detector and guide mask."""
import numpy as np
from cover import audio
from training import stage06_evaluate as trial
from training.stage06_listen import SITE, BASE, previous
from training.body_inputs import read, record
from training.silk_metrics import _pitch
from training.verify_ballads import require


def run():
    validation=read(trial.OUT)
    rows=[]
    for entry in validation["songs"]:
        i=entry["index"]
        meta,signals=trial.phase4_guide.load(i)
        guide=signals["dry"][trial.old.CORE].mean(1)
        hz=_pitch(guide)
        energy=audio.rms10(guide)
        ref=(hz>75)&(energy>.07*np.percentile(energy,97))
        ref[:10]=ref[-10:]=False
        row=dict(title=meta["title"],frames=int(ref.sum()))
        common=ref.copy()
        errors={}
        for key,home,site in (("D",previous.BASE,previous.SITE),("E",BASE,SITE)):
            receipt=read(home/"work"/str(i)/"metrics.json")
            y=trial.dry(site,i,key,receipt)[0]
            f=_pitch(y)
            common &= f>75
            delta=errors[key]=abs(1200*np.log2(np.maximum(f,1.)/np.maximum(hz,1.))-100*entry["pitch"])
            matched=int(np.sum(ref&(f>75)&(delta<=50)))
            missing=int(np.sum(ref&(f<=75)))
            bad=int(np.sum(ref&(f>75)&(delta>50)))
            original=entry["results"][key]
            require(matched+bad+missing==row["frames"]
                    and round(100*matched/row["frames"],3)==original["within_50_cents_pct"]
                    and missing==round(original["undetected_s"]*100),"音高分母变化")
            row[key]=dict(matched=matched,missing=missing,off_pitch=bad,
                          hit_when_detected=100*matched/(matched+bad))
        for key in "DE":
            row[key]["common_median_cents"]=float(np.median(errors[key][common]))
            row[key]["common_pct"]=float(100*(errors[key][common]<=50).mean())
        row["common"]=int(common.sum())
        rows.append(row)
    stats={}
    for key in "DE":
        counts={k:sum(row[key][k] for row in rows) for k in ("missing","off_pitch","matched")}
        means={k:float(np.mean([row[key][k] for row in rows])) for k in
               ("hit_when_detected","common_pct","common_median_cents")}
        stats[key]=dict(**counts,**means)
    record(BASE/"音高拆分.json",songs=rows,summary=stats,
           note="10 ms 帧。计数按时长累加，命中率与误差逐曲计算后等权平均。未检出可能包含气声、清浊分界和检测不确定性。")
    print(stats)


if __name__=="__main__":
    run()
