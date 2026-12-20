"""Optional pre-compression dynamics on the unmodified full-range voice."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from cover import body24 as m
from assets import ROOT

PROFILE=ROOT/"训练记录/力度24/训练/正式校准.json"


def restore(dry,direct,cues,guide):
    """Recover sustained level reduction only. Do not undo transient protection."""
    from cover import fusion as h
    before,after=h.envelope(dry,7.),h.envelope(direct,7.)
    live=cues["voiced"]*cues["word"]*(1.-cues["keep"])*(1.-cues["onset"])
    active=(live>.5)&(before>np.max(before)*.06)
    if active.sum()<25:return np.zeros_like(before)
    loss=h.relative(before,after)-cues["ride"]
    # A quieter voiced quartile estimates the underlying trim. Use the slower
    # guide contour to avoid boosting soft lines already lifted by compression.
    loss=loss-np.percentile(loss[active],25)
    ref=h.envelope(guide,7.)
    crest=h.relative(ref,np.percentile(ref[active],90))
    sustain=m.ramp((crest+8.)/6.)*live
    return (blur(np.clip(loss*.80,0.,1.35)*sustain,4.)*cues["voiced"]).astype("f")


def enhance(x,ref,hz,steps,profile=None,*,strength=1.,support=1.):
    if not 0<=strength<=1.2 or x.ndim!=1 or len(ref)!=len(x) or not np.isfinite(x).all():
        raise ValueError("力度或音轨无效")
    if not np.isfinite(hz).all() or not np.isfinite(ref).all() or not np.isfinite(steps):
        raise ValueError("导唱或音高无效")
    if strength==0 or np.sum((hz>85)&(hz*2**(steps/12)>105)&(hz*2**(steps/12)<1350))<12 or not np.any(x):
        return x.copy(),dict(bypass=True)
    if profile is None:profile=json.loads(PROFILE.read_text("utf8"))
    ref_db=profile["thickness"]
    # Upper bounds limit the effect of separately recorded performance levels.
    amount=min(.402*profile["contrast"],1.88)
    base=min(.60*profile["relative"],1.05)
    first,target,gate,source,pred=m.plan(x,ref,hz,steps)
    n=len(target)
    def energy(y):
        z=np.pad(y,(0,n*441-len(y))).reshape(n,441)
        return blur(np.mean(z*z,1),2.)
    full=energy(x)
    share=m.power_db(energy(first)/full.clip(1e-12))
    thin=m.ramp((-share-.2*ref_db)/(1.55*ref_db))
    # The rise is tied to sustained guide energy, not a transient peak.
    drive=m.ramp((source+6.)/5.5)*(.58+.42*m.ramp((blur(pred,4.)+16.)/14.))
    level=m.relative(full,target>100.)
    high=m.ramp((target-640.)/160.)
    dip=m.ramp((source-level-2.5)/5.)
    drive+=high*dip*1.3
    # Lift softer vowel fundamentals where global level matching would
    # otherwise make the voice thinner. All controls precede vocal compression.
    voiced=(gate>.6)&(source>-20)
    lower,upper=np.percentile(source[voiced],[23,57]) if voiced.any() else (-10.,-5.)
    soft=1.-m.ramp((source-lower)/max(upper-lower,3.))
    anchor=min(.65*ref_db,1.5)*support
    root=np.minimum(thin*base+soft*anchor*(.81+.19*thin),2.65)
    y=m.apply_env(x,first,gate,drive,amount*strength,root*strength)
    return y,dict(controller="h1",strength=strength,soft_support=support,amount=amount,base=base,
                  anchor=anchor,h1_support_p90=float(np.percentile(gate*root,90)),profile=profile)
