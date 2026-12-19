"""G inference. Syllable support before the shared E/G vowel lift and studio processing."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import sosfiltfilt
from cover import performance_infer as perf, onset_guard as guard
from cover.articulated_infer import Binding
from cover.articulation import AttackRetrieval
from cover.performance import Controls
from cover.stage06_infer import refine_pitch
from cover.stage11 import Voice11

HOP=147


def support(y,guide,hz):
    """Measure local support in dB. No reference audio, spectra or phase enters the output."""
    full,high,share=guard._levels(y)
    base,treble,colour=guard._levels(guide)
    n=len(full)
    voiced=np.repeat(np.asarray(hz)>0,3)
    voiced=np.pad(voiced[:n],(0,max(n-len(voiced),0)))
    # Adjacent unvoiced lead-ins and the first part of a voiced syllable.
    rise=guard._rise(base)>6.
    start=voiced & (~np.r_[False,voiced[:-1]] | rise)
    context=maximum_filter1d(start,87,origin=11)
    nearby=maximum_filter1d(voiced,71)
    bright=(colour>-24.) & (treble>-39.)
    alive=(full>-45.) & (base>-34.) & nearby
    def ramp(x):
        return np.clip(x,0.,1.)
    def crest(x):
        return maximum_filter1d(gaussian_filter1d(x,2),7)
    # Do not align to an instantaneous sample. Allow a short phonetic offset.
    deficit=crest(base)-crest(full)
    quiet=ramp((-full-5.)/6.) * ramp((full+45.)/9.)
    # A short F0 dropout still has acoustic support. Require full-band energy
    # and low HF share in both signals, in the neighbourhood of a voiced note.
    gap=(~voiced)*nearby*ramp((base+29.)/8.)*ramp((-colour-13.)/9.)*ramp((deficit-6.)/5.)
    vowel=alive*np.maximum(voiced*context,gap)*ramp((-share-3.)/10.)
    boost=np.clip(.55*(deficit-4.5),0.,4.2)*quiet*vowel
    # HF-only help for an under-represented consonant with energy on both sides.
    # A new loud sibilant, empty rest or a sustained bright note is ineligible.
    hiss=crest(treble)-crest(high)
    fricative=alive*bright*(context|rise)*ramp((-high-12.)/9.)*ramp((high+55.)/10.)
    band=np.clip(.64*(hiss-3.5),0.,3.4)*fricative
    def smooth(x):
        return gaussian_filter1d(gaussian_filter1d(maximum_filter1d(x,5),2)*alive,1.5)
    boost=smooth(boost)
    band=np.minimum(smooth(band),4.2-boost)
    peak=maximum_filter1d(np.max(np.abs(np.pad(y,(0,n*HOP-len(y))).reshape(n,HOP)),axis=1),9)
    headroom=np.maximum(0.,20*np.log10(.90/(peak+1.e-9)))
    boost=np.minimum(boost,headroom)
    band=np.minimum(band,np.maximum(headroom-boost,0.))
    # Process only local runs including a filter halo. Controls are interpolated per sample.
    out=y.copy()
    live=maximum_filter1d((boost+band)>.01,3)
    boundaries=np.flatnonzero(np.diff(np.r_[False,live,False])).reshape(-1,2)
    for l,r in boundaries:
        a,b=l*HOP,min(len(y),r*HOP)
        t=np.arange(a,b)/HOP-.5
        def curve(x):
            return np.expm1(np.interp(t,np.arange(l,r),x[l:r])*(np.log(10)/20))
        part=y[a:b].astype(float)
        if band[l:r].max()>.01:
            lo,hi=max(0,a-12*HOP),min(len(y),b+12*HOP)
            highpass=sosfiltfilt(guard._HP,y[lo:hi])[a-lo:b-lo]
            part+=curve(band)*highpass
        out[a:b]=part*(1.+curve(boost))
    return out,dict(regions=len(boundaries),vowel_peak_db=float(boost.max()),hf_peak_db=float(band.max()),
                    vowel_s=float((boost>.1).sum()/300),consonant_s=float((band>.1).sum()/300))


def synthesize(x,pitch,cuts,plan,device,rate,guide,progress,*,loaded,feature_cache=None):
    if (plan.get("phrasing") or not isinstance(loaded[1],Voice11) or loaded[2]!=40000 or rate!=.52):
        raise ValueError("G 需要 40k 独立声源、内置乐句和 52% 真人检索")
    hz,plan["f0_repair"]=refine_pitch(x,pitch)
    binding=Binding(loaded[1],guide,hz,cuts,plan["rvc_semitones"],device)
    adapter=AttackRetrieval(loaded[3],x,hz,cuts)
    controls=Controls()
    raw=perf.convert(x,hz,cuts,plan,device,rate,len(guide),progress,
                     loaded=(loaded[0],binding,40000,adapter),controls=controls,feature_cache=feature_cache)
    if binding.calls!=len(cuts)-1:
        raise ValueError("G 跨段音高或咬字丢失")
    plan["articulation"]=adapter.finish()
    y=perf.ride(guide,raw,controls)
    # Detect the same isolated HF spikes as E, with a soft upper bound of 1.52 dB.
    shaped,events=guard.process(y,guide,hz)
    y=y+.32*(shaped-y)
    for ev in events["events"]:
        ev["attenuation_db"]=round(-20*np.log10(.68+.32*10**(-ev["attenuation_db"]/20)),3)
    events["peak_attenuation_db"]=max((e["attenuation_db"] for e in events["events"]),default=0.)
    plan["onset_guard"]=events
    y,plan["weak_support"]=support(y,guide,hz)
    if not np.isfinite(y).all(): raise FloatingPointError("非有限歌声")
    return y
