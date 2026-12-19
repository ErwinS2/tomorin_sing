"""Optional G onset noise control. No gain riding, reference mixing or phase transfer."""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from cover.onset_guard import _rise

SR, HOP, SIZE = 44100, 147, 1176
FREQ = np.fft.rfftfreq(SIZE,1/SR)
WINDOW = np.hanning(SIZE+1)[:-1].astype("f")
ANCHORS = np.array([0.,2700.,3800.,5600.,7800.,10200.,13000.,15500.,22050.])
EDGES = (3000.,4650.,6700.,9000.,11600.,14700.)


def frames(x):
    padded = np.pad(x,(SIZE//2,SIZE//2))
    return np.lib.stride_tricks.sliding_window_view(padded,SIZE)[:len(x):HOP]


def bands(x):
    out = []
    for start in range(0,len(x),1024):
        power = np.abs(rfft(x[start:start+1024]*WINDOW))**2
        energy = [power[:,(FREQ>=140)&(FREQ<15000)].sum(1)]
        for a,b in zip(EDGES,EDGES[1:]):
            energy.append(power[:,(FREQ>=a)&(FREQ<b)].sum(1))
        out.append(10*np.log10(np.stack(energy,axis=1)+1.e-12))
    db = np.concatenate(out)
    return db-np.percentile(db[:,0],95)


def ramps(x):
    return np.clip(x,0.,1.)


def control(wet,ref,pitch):
    # 3.33 ms grid. Also include pre-voicing edges where stable F0 is unavailable.
    voiced = pitch>0
    onset = (voiced & ~np.r_[False,voiced[:-1]]) | (_rise(ref[:,0])>7.)
    near = maximum_filter1d(onset,51,origin=7)&maximum_filter1d(voiced,65)
    live = near*ramps((ref[:,0]+42.)/12.)*ramps((wet[:,0]+40.)/12.)
    # Per-band reference maxima protect natural sibilants with a small time offset.
    level = wet[:,1:]-maximum_filter1d(ref[:,1:],7,axis=0)
    colour = wet[:,1:]-wet[:,:1]-maximum_filter1d(ref[:,1:]-ref[:,:1],7,axis=0)
    # Reject broadband level changes and low-level residue. Never amplify a bin.
    budget = np.minimum(level+.26*colour,colour+.24*level)-1.
    evidence = ramps(level/2.)*ramps(colour/2.)*ramps((wet[:,1:]+45.)/12.)
    excess = np.clip(budget,0.,8.)*evidence
    # Keep the consonant when it is already soft against the nearby vowel.
    later = lambda a: maximum_filter1d(a,46,origin=-22,axis=0)
    hf = lambda db: 10*np.log10(np.sum(10**(.1*db[:,2:]),axis=1)+1.e-15)
    balance = hf(wet)-later(wet[:,0])-maximum_filter1d(hf(ref)-later(ref[:,0]),7)
    headroom = np.clip(balance,0.,8.)
    cut = np.minimum(excess,headroom[:,None])*live[:,None]
    cut[:,0]*=.52
    # Allow the generated frication tail to finish a few ms after the reference.
    return gaussian_filter1d(maximum_filter1d(cut,5,axis=0),1.5,axis=0)


def reduce(y,guide,hz,shift=7):
    """Return the original samples plus a local overlap-add residual."""
    if y.ndim!=1 or guide.shape!=(len(y),2) or abs(len(hz)*441-len(y))>882:
        raise ValueError("导唱、音高和干声不在同一时间轴")
    if not np.isfinite(y).all() or not np.isfinite(guide).all() or not np.isfinite(hz).all():
        raise ValueError("音频含非有限值")
    if not np.any(y) or not np.any(guide):
        return y.copy(),dict(active_s=0.,peak_cut_db=0.,active_without_f0_s=0.)
    source = frames(y)
    pitch = np.pad(np.repeat(hz,3),(1,9))[:len(source)]*2**(shift/12)
    cut = control(bands(source),bands(frames(guide.mean(1))),pitch)
    active = np.flatnonzero(cut.max(1)>.005)
    curves = np.array([np.interp(FREQ,ANCHORS,a) for a in np.eye(len(ANCHORS))[2:7]])
    residual = np.zeros(len(y)+SIZE,dtype="f")
    for j in range(0,len(active),512):
        ix = active[j:j+512]
        spec = rfft(source[ix]*WINDOW)
        f0 = pitch[ix,None].clip(min=75.)
        distance = abs(FREQ-np.round(FREQ/f0)*f0)
        # Stay outside the pitch ridges. Protect low-frequency body and consonant timing.
        between = ramps((distance-np.maximum(52.,.11*f0))/np.maximum(42.,.12*f0))
        # An F0 label may slightly precede the actual periodic sound. Only give
        # a harmonic full protection when there is a ridge in the generated frame.
        power = np.abs(spec)**2
        ridge = (power*(between<.15)).sum(1,keepdims=True)/(power.sum(1,keepdims=True)+1.e-14)
        trust = ramps((ridge-.2)/.47)
        mask = np.where(pitch[ix,None]>0,1.-trust*(1.-between),1.)
        db = (cut[ix]@curves)*mask
        delta = irfft(spec*np.expm1(-db*(np.log(10)/20)).astype("f"))*(WINDOW/3)
        # Eight shifts of squared periodic Hann sum to three.
        for k,part in zip(ix,delta):
            residual[k*HOP:k*HOP+SIZE] += part
    out = y+residual[SIZE//2:SIZE//2+len(y)]
    return out,dict(active_s=len(active)/300,peak_cut_db=float(cut.max()),
                    active_without_f0_s=float((pitch[active]==0).sum()/300))
