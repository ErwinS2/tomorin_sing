"""Vocal and backing production on a single stereo timeline, with a safe native path."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from assets import ROOT
from cover import audio
from cover.studio_plugins import PATHS

SR, HOP = audio.SR, audio.SR//100


def smooth(a, width):
    return gaussian_filter1d(a.astype("f",copy=False),width,mode="nearest")


def filt(x, freq, kind="bandpass"):
    sos = signal.butter(2,freq,btype=kind,fs=SR,output="sos").astype("f")
    return signal.sosfiltfilt(sos,x,axis=0).astype("f")


def db(x):
    return 20*np.log10(np.maximum(x,1e-9))


def apply_frames(x, f):
    out = np.empty_like(x)
    grid = (np.arange(len(f))+.5)*HOP
    for start in range(0,len(x),SR*12):
        scope = slice(start,min(start+SR*12,len(x)))
        g = np.interp(np.arange(scope.start,scope.stop),grid,f).astype("f")
        out[scope] = x[scope] * (g if x.ndim==1 else g[:,None])
    return out


def audible(x):
    power = audio.rms10(x)
    top = max(float(np.percentile(power,98)),.08*float(power.max()),1.e-6)
    return power, top, power>.065*top


def match(x, target, limit=3.):
    diff = audio.loudness(target) - audio.loudness(x)
    if not np.isfinite(diff):
        raise ValueError("没有可测量的人声")
    return x * np.float32(audio.gain(np.clip(diff,-limit,limit)))


def shape(dry,guide,hz,steps,compress,room):
    """Use song statistics for broad tone and dynamics, not a guide spectral copy."""
    lev,top,active = audible(dry)
    pitched = np.asarray(hz)
    voiced = pitched[(pitched>65)&(pitched<1200)]*2**(steps/12)
    low,mid = np.percentile(voiced,[15,50]) if len(voiced) else (160.,300.)
    cutoff = float(np.clip(.41*low,55.,103.))
    x = filt(dry,cutoff,"highpass")
    body = filt(x,(185,525))
    harsh = filt(x,(2350,4750))
    air = filt(x,(5500,14000))
    level_mid = audio.rms10(body)
    level_edge = audio.rms10(harsh)
    hiss = audio.rms10(air)
    mid_ratio = float(np.median(db(level_mid[active]/lev[active])))
    presence = float(np.median(db(level_edge[active]/lev[active])))
    high = float(np.percentile(db(hiss[active]/lev[active]),90))
    body_gain = float(np.clip((-.35*(mid_ratio+6.0)),-1.2,.95))
    edge_gain = float(np.clip(-.25*(presence+16.0),-1.,.50))
    # Back off harsh upper mids only above this singer's normal vowel range.
    edge_ratio = db(level_edge/np.maximum(lev,.04*top))
    excess = np.clip((edge_ratio-max(-12.,presence+4.5))*.37,0,1.8)
    edge_gain_frames = edge_gain - smooth(excess,1.7)
    x = (x + body*np.float32(audio.gain(body_gain)-1)
         + apply_frames(harsh,10**(edge_gain_frames/20)-1))
    del body,harsh,air
    x = match(x,dry)
    level_db = db(lev[active])
    span = float(np.percentile(level_db,90)-np.percentile(level_db,15))
    # Use the analysis guide to choose a plate length and clearance between phrases.
    guide_level,anchor,_ = audible(guide.mean(1))
    notes = smooth(guide_level,3) > .095*anchor
    bounds = np.flatnonzero(np.diff(np.pad(notes,1)))
    length = np.diff(bounds)[::2]
    gap = np.diff(bounds)[1::2]
    spacing = float(np.median(gap)) if len(gap) else 18.
    sustain = float(np.median(length)) if len(length) else 65.
    density = float(np.mean(notes))
    tail = float(np.clip(.93+.0025*sustain+.009*min(50,spacing)+.33*(1.-density),.95,1.95))
    ds_hz = float(np.clip(4800+2.8*mid,5100,6600))
    sibilant = float(np.percentile(db(hiss[active]),93))
    params = dict(threshold_ds=round(float(np.clip(sibilant-4.,-49.,-19.)),1),
                  max_ds=round(float(np.clip(2.7+.14*(high+13.),2.4,4.6)),1),
                  ds_hz=round(ds_hz), threshold_comp=round(float(np.clip(
                      np.percentile(level_db,87)-2.0,-53.,-6.)),1),
                  attack_ms=round(float(np.clip(10+.32*span,10,20)),1),
                  release_ms=round(float(np.clip(80+.63*spacing+.18*sustain,88,155)),1),
                  delay_ms=round(float(np.clip(18.+8*density+.018*sustain,20,34)),1),
                  tail_s=round(tail,1), size=round(78+12*tail,1),
                  room=room, compress=bool(compress))
    measured = dict(low_cut_hz=round(cutoff,2),body_db=round(body_gain,2),
                    presence_db=round(edge_gain,2),deharsh_max_db=round(float(excess.max()),2),
                    voiced_range_db=round(span,2),guide_activity=round(density,3))
    return np.ascontiguousarray(x,dtype="f"),params,measured


def native_inserts(x,p,*,measurement=None):
    hiss = filt(x,(p["ds_hz"],14500))
    level = audio.rms10(hiss)
    amp = audio.rms10(x)
    # Require both absolute energy and significant high-frequency content.
    cut = np.minimum((db(level)-p["threshold_ds"])*.55,
                     (db(level/np.maximum(amp,1e-6))+17)*.45)
    cut = smooth(np.clip(cut,0.,p["max_ds"]),1.)
    y = x + apply_frames(hiss,10**(-cut/20)-1)
    if p["compress"]:
        envelope = db(np.sqrt(smooth(audio.rms10(y)**2,1.25).clip(1.e-12)))
        diff = envelope-p["threshold_comp"]
        knee = p.get("comp_knee", 8.)
        soft = np.where(diff>knee/2,diff,(np.maximum(diff+knee/2,0.)**2)/(2*knee))
        target = np.clip(soft*.5,0.,p.get("comp_limit_db",3.2))
        attack = np.exp(-10/p["attack_ms"])
        release = np.exp(-10/p["release_ms"])
        hold = 0.
        for i,value in enumerate(target):
            blend = attack if value>hold else release
            hold = value+(hold-value)*blend
            target[i] = hold
        original = y
        y = apply_frames(y,10**(-p.get("comp_mix",85.)*.01*target/20))
        if measurement is not None:
            from cover.studio_plugins import reduction_stats
            measurement.update(reduction_stats(original,y))
    return y


def plugin_inserts(x,p):
    """An external plugin can crash its host. Use an independent, time-limited process."""
    if not PATHS["Pro-DS"].is_file():
        raise RuntimeError("未找到 FabFilter Pro-DS")
    with TemporaryDirectory(prefix="studio-",dir=ROOT/".cache") as tmp:
        d=Path(tmp)
        (d/"params.json").write_text(json.dumps(p,allow_nan=False),"utf8")
        sf.write(d/"in.wav",x,SR,subtype="FLOAT")
        result=subprocess.run([sys.executable,"-B","-X","utf8","-m","cover.studio_plugins",tmp],
                              cwd=ROOT,capture_output=True,timeout=45+len(x)/SR*.6,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode or not (d/"result.json").is_file():
            raise RuntimeError("插件宿主未正常完成")
        row=json.loads((d/"result.json").read_text("utf8"))
        if "Pro-DS" not in row["plugins"] or (p["compress"] and "Pro-C 2" not in row["plugins"]):
            raise RuntimeError(" / ".join(row["errors"]) or "插件链不完整")
        def load(key,shape):
            wave,rate=sf.read(d/key,dtype="float32")
            if rate!=SR or wave.shape!=shape or not np.isfinite(wave).all():
                raise ValueError("插件音频格式不符")
            return wave
        dry=load("dry.wav",x.shape)
        plate=load("plate.wav",(len(x),2)) if "ValhallaPlate" in row["plugins"] else None
        return dry,plate,row

def native_plate(x, p):
    """Short asymmetric reflections followed by a damped diffuse stereo tail."""
    rng = np.random.default_rng(1517)
    tail = p["tail_s"]
    t = np.arange(int(SR*tail*1.2))/SR
    out = np.empty((len(x),2),dtype="f")
    for c in range(2):
        ir = rng.normal(size=len(t))*np.exp(-6.91*t/tail)
        ir *= (1.-np.exp(-t/.014))
        ir = filt(ir.astype("f"),(180.,7800.))
        ir /= np.linalg.norm(ir)
        for ms,a in zip((7+3*c,16-4*c,24+c,34+2*c),(.15,-.18,.13,.10)):
            ir[round(ms*SR/1000)] += a
        ir = np.pad(ir,(round(p["delay_ms"]*SR/1000),0))
        out[:,c] = signal.oaconvolve(x,ir)[:len(x)]
    return out


def late_return(x,wet,amount):
    """Shape only the return. Reduce the diffuse tail under active words."""
    wet = filt(wet,(220,7350))
    power, top, _ = audible(x)
    present = np.clip((db(smooth(power,2.5)/top)+29)/21.,0,1)
    duck = smooth(maximum_filter1d(present,7),5.)
    wet = apply_frames(wet,10**(-3.1*duck/20))
    # The same room control has the same approximate RMS meaning on each engine.
    ratio = np.sqrt(np.mean(x*x,dtype=np.float64)/max(np.mean(wet*wet,dtype=np.float64),1.e-14))
    return wet*np.float32(min(ratio,16.)*amount)


def carve(band,solo):
    """Mid-only reduction of spectral masking. Preserve the side signal exactly."""
    mid = band.mean(1)
    center = filt(mid,(980,4250))
    vocal = filt(solo,(980,4250))
    energy,ref,_ = audible(solo)
    overlap = np.sqrt(smooth(audio.rms10(center)**2,5.).clip(1e-14))
    voice = np.sqrt(smooth(audio.rms10(vocal)**2,5.).clip(1e-14))
    active = np.clip((db(energy/ref)+27.)/15.,0.,1.)
    mask = np.clip((db(overlap/np.maximum(voice,ref*.012))+16.)/17.,0.,1.)
    amount = 1.45*smooth(active*mask,4.)
    delta = apply_frames(center,10**(-amount/20.)-1.)
    return band+delta[:,None],dict(max_db=float(amount.max()),mean_db=float(amount.mean()))


def master(song,band,wet):
    """Common, constant bus gain for exact stem reconstruction."""
    mix = wet + band
    source = audio.loudness(song)
    current = audio.loudness(mix)
    peak = float(audio.true_peak(mix))
    if not np.isfinite([source,current,peak]).all():
        raise ValueError("混音响度异常")
    # Maintain quiet material, leave room for the high transient crest of an unmastered mix.
    target = min(source,-12.)
    gain = min(target-current,-1.2-peak)
    mix *= np.float32(audio.gain(gain))
    actual = float(audio.true_peak(mix))
    if actual> -1.1:
        raise ValueError("成品峰值异常")
    return mix,dict(original_lufs=round(source,2),final_lufs=round(audio.loudness(mix),2),
                    mix_gain_db=float(gain),true_peak_dbtp_4x=round(actual,3),
                    target_lufs=round(target,2))


def render(song,band,dry,guide,hz,steps,vocal_db,room,*,compress=False,mode="auto"):
    """Return master and pre-master wet vocal, dry vocal, backing and JSON parameters."""
    if (mode not in ("auto","native") or not 0<=room<=.3 or not -12<=vocal_db<=12
            or len(dry)<SR//2 or dry.ndim!=1
            or not np.isfinite(dry).all() or np.max(abs(dry))<1e-6
            or any(x.shape!=(len(dry),2) or not np.isfinite(x).all() for x in (song,band,guide))
            or hz.ndim!=1 or not np.isfinite(hz).all() or not np.isfinite(steps)):
        raise ValueError("人声、伴奏、导唱或混音参数无效")
    x,params,analysis=shape(dry,guide,hz,steps,compress,room)
    info=dict(plugins=[],fallbacks=[],parameters=params,eq=analysis,plugin_settings={})
    direct=late=None
    if mode=="auto":
        try:
            (ROOT/".cache").mkdir(exist_ok=True)
            direct,late,row=plugin_inserts(x,params)
            info.update(plugins=row["plugins"],plugin_settings=row["settings"])
            info["fallbacks"].extend("混响改用内置处理。"+msg for msg in row["errors"])
        except (RuntimeError,ValueError,OSError,subprocess.TimeoutExpired,KeyError) as exc:
            info["fallbacks"].append("外部插件不可用，已切换内置处理。"+str(exc)[:140])
    if direct is None:
        direct=native_inserts(x,params)
    info["compressor"]=dict(enabled=bool(compress),threshold_db=params["threshold_comp"],
                            attack_ms=params["attack_ms"],release_ms=params["release_ms"],
                            ratio=2.,engine=("Pro-C 2" if "Pro-C 2" in info["plugins"] else
                                            "native" if compress else "off"))
    direct=match(direct,dry)
    # Light global balancing from the median vocal/band relationship, before the user's gain.
    energy,top,active=audible(direct)
    blevel=audio.rms10(np.sqrt(np.mean(band**2,axis=1)))
    valid=active & (blevel > .055*np.percentile(blevel,97)) & (energy>top*.18)
    balance=0.
    if valid.sum()>20:
        ratio=db(energy[valid]/np.maximum(blevel[valid],1.e-7))
        balance=float(np.clip((-.9-np.median(ratio))*.33,-1.45,1.45))
    info["balance_db"]=balance
    direct *= np.float32(audio.gain(balance))
    wet=np.column_stack((direct,direct))
    if room:
        if late is None:
            late=native_plate(direct,params)
        wet += late_return(direct,late,room)
    info["reverb"]=("ValhallaPlate" if "ValhallaPlate" in info["plugins"] else "native" if room else "off")
    factor=np.float32(audio.gain(vocal_db))
    wet *= factor
    band, info["masking"]=carve(band,direct*factor)
    mix,metrics=master(song,band,wet)
    metrics["production"]=info
    return mix,wet,direct,band,metrics
