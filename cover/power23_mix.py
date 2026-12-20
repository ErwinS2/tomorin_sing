"""Phase-aligned parallel compression. The main fader and all sends follow it."""
import numpy as np
from cover import audio,production as p, fusion as h

def blend(x,cues):
    level=h.envelope(x,1.1)
    anchor=np.percentile(level,96)
    rated=p.db(level/max(float(anchor),1e-6))
    # 4:1 branch, soft knee, conservative make-up. Quiet breaths stay out.
    over=rated+10.
    request=np.minimum(8.,.75*np.where(over>2.,over,np.maximum(over+2.,0.)**2/8.))
    prev=0.
    for i,q in enumerate(request):
        prev=q+(prev-q)*(.31 if q>prev else .90)
        request[i]=prev
    live=p.smooth(cues["voiced"]*cues["word"]*(1.-cues["keep"])*(1.-.68*cues["onset"]),3.)
    weight=.21*live*np.clip((p.smooth(rated,14.)+27.)/17.,0.,1.)
    compressed=p.apply_frames(x,10**((5.5-request)/20.))
    low=p.filt(compressed,2450.,"lowpass")
    # Oversample just the soft saturation residual.
    from scipy.signal import resample_poly
    up=resample_poly(low,2,1)
    compressed+=.32*resample_poly(np.tanh(1.8*up)/1.8-up,1,2)[:len(x)]
    y=p.match(x+p.apply_frames(compressed-x,weight),x,limit=.8)
    return y,dict(ratio=4.,max_wet=float(weight.max()),max_reduction_db=float(request.max()),
                  effect_rms=float(np.sqrt(np.mean((y-x)**2))))
