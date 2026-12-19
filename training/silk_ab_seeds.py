"""Measure seed sensitivity in voiced frames, without altering the four released tracks."""
import os
import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d
import torch
from training import silk_ab_render as trial, harmonic_metrics as hm
from training.verify_ballads import require

SEEDS = (2026, 2027, 2028)


def compare(guide,takes):
    def pitch(x):
        return hm.praat(trial.audio.resample(x,hm.SR,16000))
    x = guide[hm.CORE].mean(1)
    f0 = pitch(x)
    energy = trial.audio.rms10(x)
    valid = minimum_filter1d((f0>75)&(energy>.08*np.percentile(energy,97)),9)
    valid &= maximum_filter1d(f0,5)<minimum_filter1d(f0,5)*2**(1.5/12)
    valid[:12] = valid[-12:] = False
    spectra = {}
    for k,group in takes.items():
        features = []
        for y in group:
            hz = pitch(y)
            close = abs(1200*np.log2(np.maximum(hz,1)/np.maximum(f0,1))-500) < 60
            valid &= minimum_filter1d(close,5)
            features.append(hm._spectra(y,hz)[0])
        spectra[k] = np.stack(features)
    require(valid.sum()>=150,"缺少匹配的稳定浊音")
    result = {}
    for k,p in spectra.items():
        # Energy-weighted spread of H1-H8 relative levels in dB, over seed repeats.
        variance = np.var(10*np.log10(np.maximum(p,1e-4)),axis=0)
        spread = np.sqrt(np.sum(variance*np.mean(p,axis=0),axis=1))
        result[k] = dict(p50_db=hm._stat(spread,valid),p90_db=hm._stat(spread,valid,90))
    return dict(seconds=float(valid.sum())/100,arms=result)


def run():
    torch.set_num_threads(3)
    os.environ["RVC_THERMAL_GUARD"]="1"
    model,index,info = trial.models()
    require(info["profile"]["synthesis_seed"]==SEEDS[0],"原版随机种子不符")
    session = trial.m.Session(bundle=({"silk":(model,index)},{"silk":info}))
    loaded = trial.silk.load_voice(model,index,"cuda",trial.RATE,"joint")
    rows=[]
    for i,title in enumerate(trial.TITLES):
        path = trial.WORK/str(i)
        meta = trial.read(trial.BASE/"work"/str(i)/"metrics.json")
        data = {k:trial.load_wav(path/(k+".wav"),24*hm.SR,"FLOAT") for k in ("song","lead","dry")}
        require(info==meta["settings"] and meta["stems"]=={k:trial.pcm(v) for k,v in data.items()},
                "对照配置或音源变化")
        takes = {}
        for k in "AB":
            name = k+"_dry"
            target = trial.SITE/"audio"/str(i)/(name+".wav")
            require(trial.digest(target)==meta["checks"]["files"][name]["sha256"],"试听原件变化")
            takes[k] = [trial.load_wav(target,16*hm.SR,"PCM_24")[:,0]]
        for seed in SEEDS[1:]:
            waves,_ = trial.render(data,session,loaded,seed=seed,arms="AB")
            for k in "AB":
                takes[k].append(waves[k+"_dry"][:,0])
        rows.append(dict(title=title,**compare(data["dry"],takes)))
        print(rows[-1],flush=True)
    trial.record(trial.BASE/"随机种子复核.json",settings=info,seeds=SEEDS,songs=rows)


if __name__=="__main__":
    run()
