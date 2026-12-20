"""Part-aware backing transposition. Use HDemucs once as a soft guide, never as a replacement mix."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from cover import audio,backing,part_mask as masks,part_shift as shift,part_sources,pitch_choices

SR=audio.SR
HOP=SR//100


def db(value):
    return float(10.*np.log10(max(1.e-15,value)))


def _width(x):
    # Slow side / mid ratio. Ignore isolated, near-silent or nearly antiphase sections.
    def level(v):
        return gaussian_filter1d(audio.rms10(v)**2,6.,mode="nearest")
    mid=level(.5*(x[:,0]+x[:,1]))
    side=level(.5*(x[:,0]-x[:,1]))
    floor=max(1.e-12,float(np.percentile(mid+side,98))*.0002)
    ratio=10.*np.log10((side+floor)/(mid+floor))
    active=(np.minimum(mid,side)>floor)
    return ratio,active


def restore_image(x,y):
    if np.array_equal(x[:,0],x[:,1]):
        return np.repeat(y.mean(1,keepdims=True),2,axis=1),0.
    ref,a=_width(x)
    actual,b=_width(y)
    change=gaussian_filter1d(np.clip((ref-actual)*.72,-1.25,1.25)*(a&b),3.)
    out=y.copy()
    times=(np.arange(len(change))+.5)*HOP
    gain=10.**(change/20.)-1.
    for i in range(0,len(y),SR*12):
        end=min(len(y),i+SR*12)
        g=np.interp(np.arange(i,end),times,gain).astype("f")
        delta=.5*(y[i:end,0]-y[i:end,1])*g
        out[i:end,0]+=delta
        out[i:end,1]-=delta
    return out,float(np.max(abs(change)))


def _match(x,y):
    gain=float(np.clip(db(masks.power(x)/max(masks.power(y),1.e-15)),-2.,2.))
    return y*np.float32(audio.gain(gain)),gain


def transpose(x,semitones,*,device="cpu",mode="parts",report=None,model=None,progress=None,sources=None,
              engine=pitch_choices.DEFAULT):
    if engine not in pitch_choices.CHOICES:
        raise ValueError("请选择 A、E 或 C 伴奏移调版本")
    if mode!="parts" or not np.isfinite(semitones) or abs(semitones)>12:
        raise ValueError("无效的分声部移调参数")
    if not isinstance(x,np.ndarray) or x.ndim!=2 or x.shape[1]!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("伴奏必须为有效立体声")
    info=report if report is not None else {}
    info.update(mode=mode,semitones=float(semitones),fallbacks=[],analysis_passes=0,pitch_engine=engine)
    if not semitones or not np.any(x):
        info["engine"]="bypass"
        return x
    data=np.ascontiguousarray(x,dtype="f")
    cached=sources is not None
    if not cached:
        try:
            sources=part_sources.estimates(data,device,model=model,progress=progress)
            info["analysis_passes"]=1
        except (OSError,ImportError,ValueError,RuntimeError) as exc:
            info["fallbacks"].append("多声部估计失败，改用立体声瞬态保护。"+str(exc)[:96])
    if sources is not None:
        protect,bass,vocal,music=masks.partition(data,sources)
        info.update(drums="HDemucs",weights=backing.SHA,analysis_cache=cached,
                    sources=list(part_sources.NAMES))
        del sources
    else:
        from cover.beat_mask import percussion
        protect=percussion(data)
        bass=np.zeros_like(data)
        vocal=bass
        music=data-protect
        info.update(drums="spectral",analysis_cache=False)
    residual=music+vocal
    err=float(np.max(abs(data-(protect+bass+residual))))
    if err>max(1.e-6,float(abs(data).max())*1.e-6):
        raise ValueError("伴奏分声部重建误差异常")
    bass_on=bool(np.any(bass))
    formants=bool(np.any(vocal))
    energy=max(masks.power(data),1e-15)
    info.update(reconstruction_peak=err,bass_active=bass_on,harmony_envelope=formants,
                relative_db={k:db(masks.power(v)/energy) for k,v in (
                    ("protected",protect),("bass",bass),("harmony",vocal),("music",music))})
    try:
        # Bass and music use independent analysis durations. Backing singers and
        # instruments stay together, preventing phase conflicts on ambiguous bins.
        low,low_db=_match(bass,shift.warp(bass,semitones,9216,1152)) if bass_on else (bass,0.)
        details={}
        band=pitch_choices.transpose(residual,semitones,engine,details)
        if band.shape!=residual.shape or band.dtype!=np.float32 or not np.isfinite(band).all():
            raise ValueError("乐器移调输出的时长、声道或数值异常")
        if formants:
            band=shift.keep_envelope(vocal,music,band,semitones)
        band,gain=_match(residual,band)
        info.update(engine=details.get("engine",pitch_choices.LABELS[engine]),pitch_details=details,
                    bass_gain_db=low_db,instrument_gain_db=gain,music_window=details.get("window"),
                    bass_window=9216 if bass_on else None)
        y=protect+low+band
    except (OSError,ImportError,ValueError,RuntimeError) as exc:
        if engine != pitch_choices.DEFAULT:
            raise RuntimeError(f"{pitch_choices.LABELS[engine]} 移调失败，未替换版本。{exc}") from exc
        # Never feed a rendered track into another separation or pitch model.
        info["fallbacks"].append("分声部移调引擎不可用，改用原始余量轨移调。"+str(exc)[:96])
        remaining=data-protect
        pitched,gain=_match(remaining,audio.shift_stereo(remaining,semitones))
        y=protect+pitched
        info.update(engine="Rubber Band",bass_active=False,harmony_envelope=False,instrument_gain_db=gain)
    y=shift.attacks(data,y,1.05)
    y,info["side_adjustment_max_db"]=restore_image(data,y)
    if y.shape!=data.shape or not np.isfinite(y).all() or masks.power(y)<energy*1.e-5:
        raise ValueError("分声部移调输出无效")
    return y
