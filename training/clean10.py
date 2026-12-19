"""Prepare 40 kHz mono RVC targets without throwing out quieter performances."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
import soundfile as sf
import soxr

from assets import ROOT, digest
from training import dry10, register10

HOME = dry10.HOME
META = HOME / "净化"
OUT = HOME / "净化波形"
SR = 40000
SOURCES = [("real",None),("ai",None),("ai",HOME/"AI候选/增补清单.json"),("synthetic",None)]


def candidates():
    seen=set()
    for kind, manifest in SOURCES:
        path = manifest or HOME / dry10.MANIFESTS[kind]
        if not path.is_file():
            continue
        for r in dry10.rows(kind,path):
            if r["id"] in seen:
                raise ValueError("重复编号 "+r["id"])
            seen.add(r["id"])
            yield kind,r


def db(x):
    return float(20*np.log10(max(float(x),1e-10)))


def levels(x):
    return np.sqrt((x.reshape(-1,400).astype("d")**2).mean(1)+1e-16)


def shape(x):
    y = soxr.resample(x,44100,SR,quality="VHQ")
    sos = signal.butter(4, 48, "highpass",fs=SR,output="sos")
    return signal.sosfiltfilt(sos, y).astype("f")


def mono(x):
    mid=x.mean(1)
    sides = np.mean(x.astype("d")**2,axis=0)
    channel = int(np.argmax(sides))
    if np.mean(mid**2) < .065*sides[channel]:
        return x[:, channel].copy(),channel
    return mid,None


def reduce_noise(y, *, mild=False):
    """Bounded soft suppression from lower per-band statistics, no noise gate."""
    _,_,s = signal.stft(y, SR, window="hann", nperseg=1600, noverlap=1200, nfft=1600,
                        boundary="zeros", padded=True)
    power = np.abs(s)**2
    floor, high = np.quantile(power, [.12,.92], axis=1)
    # Conservative cap keeps a sustained note from becoming its own noise print.
    profile = np.minimum(gaussian_filter1d(floor, 1.2)*2.5, .055*high)
    smooth = gaussian_filter(power, (.65,.7))
    ratio = profile[:,None]/(smooth+1e-14)
    rms = np.sqrt(power.sum(axis=0))
    activity = np.clip(rms/(.16*np.percentile(rms,97)+1e-12),0.,1.)
    min_db = (4.5 - 2.9*activity) * (.6 if mild else 1.)
    gain = np.sqrt(np.maximum(10.**(-min_db[None,:]/10), 1.-1.4*ratio))
    gain = gaussian_filter(gain,(1.3,.85))
    _, out = signal.istft(s*gain,SR,window="hann",nperseg=1600,noverlap=1200,nfft=1600,
                          input_onesided=True, boundary=True)
    clean=out[:len(y)].astype("f")
    return clean, dict(profile="q12_capped", mild=bool(mild),
                       max_reduction_db=round(-db(gain.min()),4),
                       removed_relative_db=round(db(np.linalg.norm(clean-y)/(np.linalg.norm(y)+1e-10)),4))


def blend(wet, dry):
    """Protect isolated words, vowels and breath from dry-stem failures."""
    a,b=levels(wet),levels(dry)
    relative = a/max(np.percentile(a,97),1e-6)
    corr = (wet.reshape(-1,400)*dry.reshape(-1,400)).mean(1)/(a*b)
    ratio=b/a
    risk = np.maximum(np.clip((.55-ratio)/.38,0,1),np.clip((.55-corr)/.53,0,1))
    # Preserve transients and low-level words. Still reduce diffuse tails in gaps.
    risk *= np.clip((relative-.035)/.095,0.,1.)
    risk = np.maximum(risk,np.clip((ratio-1.45)/1.,0,1))
    risk = gaussian_filter1d(maximum_filter1d(risk,5),2.2)
    amount = .86-.78*risk
    scale = np.interp(np.arange(len(wet)),np.arange(len(a))*400+199.5, amount).astype("f")
    return (dry-wet)*scale,dict(protected_frames=int(np.count_nonzero(risk>.5)),
                                mean_dry_fraction=round(float(np.mean(amount)),5),
                                raw_dry_ratio_db=round(db(np.linalg.norm(dry)/(np.linalg.norm(wet)+1e-10)),4))


def accepted(before, after, original, y):
    if not np.isfinite(y).all() or np.max(abs(y))<1e-6:
        return False
    # Pitch trackers can move by a frame. Never let short clips or low-volume
    # sustained notes vanish for the sake of a cleaner background.
    if after["voiced_s"] < before["voiced_s"]-max(.10,.10*before["voiced_s"]):
        return False
    if after["clear_c5_s"] < before["clear_c5_s"]-max(.10,.20*before["clear_c5_s"]):
        return False
    if after["falsetto_s"] < before["falsetto_s"]-max(.16,.32*before["falsetto_s"]):
        return False
    a,b = levels(original),levels(y)
    active = a > .12*np.percentile(a,97)
    return not (active & ((b < .38*a) | (b > 1.85*a))).any()


def normalize(y):
    peak=float(np.max(abs(y)))
    if peak < 1e-6 or not np.isfinite(peak):
        raise ValueError("静音或损坏")
    return (y*min(.92/peak,.855/peak+.05)).astype("f")


def process(kind, row):
    uid = row["id"]
    x = dry10.read(row)
    wet,channel = mono(x)
    wet = shape(wet)
    n=len(wet)//400
    if len(wet)!=400*n:
        raise ValueError("帧长异常 "+uid)
    before=register10.analyze(wet,SR)
    prior=bool(row.get("prior_dereverb",False))
    if prior or kind=="synthetic":
        pre=dict(method="verified_pre_dry" if prior else "generated_dry")
        delta=np.zeros_like(wet)
    else:
        if not dry10.cached(row):
            raise ValueError("未找到去混响结果 "+uid)
        dpath = dry10.CACHE/(uid+".wav")
        d,rate=sf.read(dpath,always_2d=True,dtype="float32")
        if rate!=44100 or d.shape!=x.shape or not np.isfinite(d).all():
            raise ValueError("去混响时轴不符 "+uid)
        dry = shape(d.mean(1) if channel is None else d[:,channel])
        delta,pre=blend(wet,dry)
        pre.update(method="MelBandRoFormer", estimate_sha256=digest(dpath))
    for k in (1.,.58,.28,.10):
        intermediate=wet+delta*k
        target,noise=reduce_noise(intermediate,mild=(k<1 or prior or kind=="synthetic"))
        clean=normalize(target)
        after=register10.analyze(clean,SR)
        if accepted(before,after,wet,target):
            break
    else:
        # Keep the take for review even if a pitch detector is uncertain.
        pre["review"]=True
    pre["strength"]=k
    if "mean_dry_fraction" in pre:
        pre["effective_dry_fraction"]=round(pre["mean_dry_fraction"]*k,5)
    a,b=levels(wet),levels(target)
    quiet=a < .10*np.percentile(a,97)
    def attenuation(select):
        return round(db(np.linalg.norm(b[select])/max(np.linalg.norm(a[select]),1e-10)),4) if np.any(select) else None
    signal_stats=dict(quiet_frames=int(quiet.sum()),quiet_db=attenuation(quiet),
                      active_db=attenuation(~quiet),peak=float(np.max(abs(clean))),
                      dry_change_db=round(db(np.linalg.norm(delta*k)/np.linalg.norm(wet)),4),
                      channel=channel, input_peak=float(np.max(abs(wet))),
                      denoise=noise,dereverb=pre)
    dest=OUT/kind/(uid+".wav")
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_suffix(".part.wav")
    sf.write(temp,clean,SR,subtype="FLOAT")
    temp.replace(dest)
    verified,rate=sf.read(dest,dtype="float32")
    if rate!=SR or not np.array_equal(verified,clean):
        raise ValueError("写出校验失败 "+uid)
    record=dict(id=uid,kind=kind,title=row["title"],split="train",frames=n,duration_s=n/100,
                file=dest.relative_to(ROOT).as_posix(),sha256=digest(dest),sr=SR,
                start_s=row.get("start_s",row.get("start")),end_s=row.get("end_s",row.get("end")),
                bvid=row.get("bvid"),url=row.get("url"),source_sha256=row.get("source_sha256"),
                origin={"real":"真人歌曲分轨","ai":"外部AI翻唱","synthetic":"E生成假声风格"}[kind],
                source=row,signal=signal_stats,before=before,after=after,
                processing_sha256=digest(Path(__file__)),register_sha256=digest(Path(register10.__file__)))
    dry10.save_json(META/(uid+".json"),record)
    return record


def run(watch):
    count=0
    while True:
        todo=0
        for kind,row in candidates():
            dest=META/(row["id"]+".json")
            if dest.is_file():
                old=json.loads(dest.read_text("utf8"))
                if old["source"]["sha256"]!=row["sha256"]:
                    raise ValueError("候选发生变化 "+row["id"])
                continue
            if not (kind=="synthetic" or row.get("prior_dereverb") or (dry10.CACHE/(row["id"]+".json")).exists()):
                todo+=1
                continue
            data=process(kind,row)
            count+=1
            if count%10==0 or count==1:
                print(f"{count} {data['id']} {data['after']['voiced_s']}s",flush=True)
        if not watch or (HOME/"结束采集").is_file():
            print("processed",count,"waiting",todo,flush=True)
            return
        time.sleep(4)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--watch",action="store_true")
    run(cli.parse_args().watch)
