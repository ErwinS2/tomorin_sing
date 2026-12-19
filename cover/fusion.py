"""H: a reference-guided vocal mix built on the frozen C production path.

Short-term envelopes are for mixing only. Neither the RVC input nor the
transposition engine receives any audio from this module.
"""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from assets import ROOT
from cover import audio, production as p

SR = audio.SR
HOP = p.HOP


def envelope(x, sigma):
    level = audio.rms10(x) if x.ndim == 1 else np.hypot(
        audio.rms10(x[:, 0]), audio.rms10(x[:, 1])) * np.float32(.5**.5)
    return np.sqrt(p.smooth(level**2, sigma).clip(1e-14))


def relative(x, y):
    return p.db(x / np.maximum(y, 1.e-7))


def width(x, env, valid):
    if not np.any(valid):
        return 0.
    return float(np.median((envelope(.5*(x[:,0]-x[:,1]),35)/env)[valid]))


def profile(song, lead, guide, band, direct, room, compress):
    """Measure the original balance in a slow window. Avoid copying syllable accents."""
    v, b, g = (envelope(x,35) for x in (direct,band,guide))
    usable = (v > max(1.e-5, .105*np.percentile(v,97))) & (g > max(1.e-5,.105*np.percentile(g,97)))
    has_band = b > max(1.e-5,.075*np.percentile(b,97))
    active = usable & has_band
    left = np.zeros_like(v)
    ref_center = current = weight = original_width = 0.
    band_width = width(band,b,has_band)
    if lead is not None:
        ref = envelope(lead,35)
        rb = envelope(song-lead,35)
        original_width = width(lead,ref,usable)
        valid = (active & (ref > max(1.e-5,.1*np.percentile(ref,97)))
                 & (rb > max(1.e-5,.075*np.percentile(rb,97))))
        if valid.sum() >= 35:
            # Very wide original leads are often a doubled part, not a good level target.
            weight = .30 if original_width < .38 else .12
            original, now = relative(ref,rb), relative(v,b)
            ref_center = float(np.median(original[valid]))
            current = float(np.median(now[valid]))
            local = np.clip((original-ref_center)-(now-current),-3.6,3.6)
            left = weight * (local + np.clip(ref_center-current,-1.6,1.6)) * valid
    # A second, smaller taste-independent restraint on disproportionately loud phrases.
    level = relative(v,b)
    if active.sum() >= 35:
        extreme = np.clip(level-2.,0,4) - np.clip(-5.-level,0,3)
        left -= active * (.14*extreme)
    ride = p.smooth(left,24).clip(-1.35,1.10)
    # Stereo spread is only a proxy for existing space, not a measured RT60.
    roominess = float(np.clip(.62*min(original_width/.19,1.)+.38*min(band_width/.5,1.),.12,1.))
    spec = dict(room=float(room),compress=bool(compress),width=round(roominess,4),
                decay=round(.35+.28*roominess,2),pre_ms=round(7.5+4*roominess,2),
                early=round(.69+.32*roominess,4),late=round(.84-.10*roominess,4),
                band_send=round(.08-.052*min(band_width/.5,1.),4))
    measured = dict(guide_weight=weight,reference_delta_db=ref_center if weight else None,
                    current_delta_db=current if weight else None,lead_side_ratio=original_width,
                    band_side_ratio=band_width,ride_min_db=float(ride.min()),ride_max_db=float(ride.max()),
                    ride_rms_db=float(np.sqrt(np.mean(ride**2))),active_frames=int(active.sum()))
    return ride,spec,measured


def coordinate(x,band):
    """Only touch the vocal when both voices and instruments occupy a band."""
    b = band.mean(1)
    vref, bref = envelope(x,8),envelope(b,8)
    mask = (np.clip((relative(vref,.12*np.percentile(vref,98))+7.)/10.,0,1) *
            np.clip((relative(bref,.12*np.percentile(bref,98))+7.)/10.,0,1))
    out = x.copy()
    stats = []
    for lo,hi,target,boost,cut in [(270,620,-1.,.28,.6),(820,1550,1.,.38,.48),
                                    (1700,3100,3.,.60,.68),(3100,4800,2.,.25,.92)]:
        voice = p.filt(x,(lo,hi))
        va = envelope(voice,9)
        ba = envelope(p.filt(b,(lo,hi)),9)
        evidence = (np.clip((relative(va,vref)+30.)/14.,0,1) *
                    np.clip((relative(ba,bref)+31.)/15.,0,1))
        change = np.clip(.11*(target-relative(va,ba)),-cut,boost)
        curve = p.smooth(mask*evidence*change,7)
        out += p.apply_frames(voice,10**(curve/20)-1)
        stats.append(dict(hz=[lo,hi],min_db=float(curve.min()),max_db=float(curve.max())))
    return out,stats


def power(x):
    return float(np.mean(x*x,dtype=np.float64))


def normalize_return(wet,src,amount):
    factor = min(12., np.sqrt(power(src)/max(power(wet),1.e-14)))
    return wet*np.float32(factor*amount)


def native_space(x,spec):
    params=dict(tail_s=spec["decay"],delay_ms=spec["pre_ms"])
    if x.ndim==1:
        return p.native_plate(x,params)
    from scipy.signal import oaconvolve
    impulse=np.zeros(int((spec["decay"]*1.2+.05)*SR),dtype="f")
    impulse[0]=1.
    ir=p.native_plate(impulse,params)
    return oaconvolve(x,ir,axes=0)[:len(x)].astype("f")


def print_bus_gain(x,y):
    """Extract the linked Pro-C gain without adding any bus residual to either stem."""
    envelope = np.empty(len(x),dtype="f")
    peak_error = 0.
    for start in range(0,len(x),SR*8):
        sl = slice(start,start+SR*8)
        a,b = x[sl],y[sl]
        power_in = (a*a).sum(1)
        raw = (a*b).sum(1)/power_in.clip(1.e-18)
        good = power_in>1.e-11
        if np.any(good):
            raw[~good] = np.interp(np.flatnonzero(~good),np.flatnonzero(good),raw[good])
        else:
            raw.fill(1.)
        envelope[sl]=raw.clip(.89,1.00001)
        peak_error=max(peak_error,float(np.max(abs(b-a*envelope[sl,None]))))
    if not np.isfinite(envelope).all() or peak_error > 1.e-5+float(np.max(abs(x)))*2.e-4:
        raise ValueError("立体声总线增益不同步")
    return envelope,peak_error


def native_glue(x,threshold):
    rms = p.db(envelope(x,2.8))
    reduction = np.clip((rms-threshold+1.)*.25,0,.90)
    return p.apply_frames(np.ones(len(x),"f"),10**(-p.smooth(reduction,6.)/20))


def finish(direct,plate,band,ride,spec,fx):
    """Keep the C backing dry path. Only parallel sends and a linked master are shared."""
    q = fx.tone(direct)
    low = p.filt(q,2100,"lowpass")
    q += (fx.tape(low)-low)
    del low
    q = p.match(q,direct,limit=1.5)
    direct = p.apply_frames(q,10**(ride/20))
    del q
    factor = np.float32(audio.gain(spec["vocal_db"]))
    wet = np.column_stack((direct,direct))
    backing = band
    room = spec["room"]
    info = dict(room=spec,shared_send=False,glue=False)
    if room:
        # The late tail is the C plate, not a second pass through a plate.
        early = fx.space(direct,spec)
        early = p.late_return(direct,early,room*spec["early"])
        wet += early
        wet += plate * np.float32(spec["late"])
        del early
        # The small instrumental send shares the ambience settings and stays
        # on the music stem, so muting the vocal leaves no ghost vocal behind.
        if power(band)>1.e-10:
            ret = fx.space(band,spec)
            backing = band + normalize_return(p.filt(ret,(230,7400)),band,room*spec["band_send"])
            info["shared_send"]=True
            info["music_return_relative_db"]=float(10*np.log10(
                max(power(backing-band),1e-20)/power(band)))
            del ret
    wet *= factor
    if spec["compress"]:
        bus=wet+backing
        threshold = round(float(np.clip(np.percentile(p.db(envelope(bus,4)),76)-.75,-49.,-5.)),2)
        gain,err = fx.glue(bus,threshold)
        del bus
        if gain.shape!=(len(wet),) or not np.isfinite(gain).all() or gain.min()<.889 or gain.max()>1.001:
            raise ValueError("总线增益无效")
        wet *= gain[:,None]
        direct *= gain
        backing = backing*gain[:,None]
        info["glue"]=dict(threshold_db=threshold,peak_fit_error=err,
                           reduction_db_p50_p95_max=[float(z) for z in np.percentile(-p.db(gain),[50,95,100])])
    return direct,wet,backing,info


class Native:
    def tone(self,x):
        return x-.038*p.filt(x,(2950,4300))

    def tape(self,x):
        # Oversample only the low-passed nonlinear branch.
        from scipy.signal import resample_poly
        high = resample_poly(x,2,1)
        delta = np.tanh(1.6*high)/1.6-high
        return x+.3*resample_poly(delta,1,2)[:len(x)]

    def space(self,x,spec):
        return native_space(x,spec)

    def glue(self,x,threshold):
        return native_glue(x,threshold),None

def isolated(direct,plate,band,ride,spec):
    with TemporaryDirectory(prefix="fusion-",dir=ROOT/".cache") as tmp:
        folder=Path(tmp)
        for name,signal in (("v",direct),("late",plate),("music",band),("ride",ride)):
            np.save(folder/(name+".npy"),signal,allow_pickle=False)
        (folder/"cfg.json").write_text(json.dumps(spec,allow_nan=False),"utf8")
        result=subprocess.run([sys.executable,"-B","-X","utf8","-m","cover.fusion_vst",tmp],
            cwd=ROOT,capture_output=True,timeout=68+len(direct)/SR*.9,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if result.returncode or not (folder/"result.json").is_file():
            raise RuntimeError("融合插件宿主未完成 "+result.stderr.decode("utf8","replace")[-130:])
        row=json.loads((folder/"result.json").read_text("utf8"))
        outputs=[]
        for key,shape in (("direct",direct.shape),("wet",band.shape),("back",band.shape)):
            x=np.load(folder/(key+".npy"),allow_pickle=False)
            if x.dtype!=np.float32 or x.shape!=shape or not np.isfinite(x).all():
                raise ValueError("融合插件输出无效")
            outputs.append(x)
        if not .45 < power(outputs[0])/max(power(direct),1.e-20) < 2.:
            raise ValueError("融合插件人声电平异常")
        return (*outputs,row)


def render(song,band,dry,guide,hz,steps,vocal_db,room,*,compress=False,
           mode="fusion",original_lead=None,baseline_check=None):
    if mode!="fusion" or (original_lead is not None and (
            original_lead.shape!=song.shape or not np.isfinite(original_lead).all())):
        raise ValueError("无效的融合模式或原主唱")
    # Original and H use the very same C preprocessing, center carve and plate.
    c_mix,c_wet,direct,base,metrics=p.render(song,band,dry,guide,hz,steps,vocal_db,room,
                                            compress=compress,mode="auto")
    if baseline_check is not None:
        baseline_check(c_mix,base,metrics)
    del c_mix
    plate=c_wet/np.float32(audio.gain(vocal_db))-direct[:,None]
    del c_wet
    ride,spec,ref=profile(song,original_lead,guide,base,direct,room,compress)
    spec.update(vocal_db=float(vocal_db))
    aligned,coord=coordinate(direct,base)
    prod=metrics["production"]
    try:
        if "Pro-DS" not in prod["plugins"]:
            raise RuntimeError("基础插件宿主不可用")
        direct,wet,back,result=isolated(aligned,plate,base,ride,spec)
    except (RuntimeError,ValueError,OSError,KeyError,subprocess.TimeoutExpired) as exc:
        prod["fallbacks"].append("融合处理切换至内置效果。"+str(exc)[:160])
        direct,wet,back,result=finish(aligned,plate,base,ride,spec,Native())
        result.update(plugins=[],settings={},errors=[])
    prod["fallbacks"].extend(result.pop("errors"))
    prod["plugin_settings"].update(result.pop("settings"))
    for name in result.pop("plugins"):
        if name not in prod["plugins"]:
            prod["plugins"].append(name)
    result.update(reference=ref,coordination=coord)
    prod["fusion"]=result
    mix,final=p.master(song,back,wet)
    final["production"]=prod
    return mix,wet,direct,back,final
