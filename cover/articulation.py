"""Per-utterance consonant protection for learned RVC voices. Does not copy guide audio."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from cover import phrasing


def boundaries(x,pitch):
    """Identify candidate attacks on the 100 Hz unshifted guide, not on any test output."""
    frames,f0,rms,anchor=phrasing._frames(x,pitch)
    v=f0>0
    # Use a preceding short-term level estimate. No implicit silence at chunk boundaries.
    power=gaussian_filter1d(rms**2,1.)
    db=10*np.log10(power+(anchor*.008)**2)
    rise=(db-np.pad(db,(4,0),mode="edge")[:-4]-3.)/9.
    ringing=(maximum_filter1d(v.astype("f"),13)>0)
    transition=v & ~np.r_[v[0],v[:-1]]
    active=np.clip((rms/anchor-.015)/.095,0.,1.)
    score=np.maximum(transition,np.clip(rise,0.,1.))*active*ringing
    points=find_peaks(np.pad(score,(1,1)),height=.38,distance=9)[0]-1
    curve=np.zeros(len(f0),dtype="f")
    # Hold back retrieval through the first voiced frames and fade back over 70 ms.
    for t in points:
        a,b=max(0,t-3),min(len(f0),t+8)
        distance=np.arange(a,b)-t
        envelope=np.exp(-.5*(distance/np.where(distance<0,1.35,3.2))**2)*score[t]
        curve[a:b]=np.maximum(curve[a:b],envelope)
    # Preserve place-of-articulation cues in consonants. Original retriever already
    # reduces the search strength to 28% in unvoiced frames.
    attenuation=np.maximum(1-phrasing.protect(x,pitch),curve*np.where(v,.53,.20))
    keep=(1.-gaussian_filter1d(attenuation,.8)).astype("f")
    return np.clip(keep,.47,1.),points


class AttackRetrieval:
    """A fresh object per song, using the same source, index, retrieval and timestamps."""
    def __init__(self,base,x,pitch,cuts):
        if (base is None or len(cuts)<2 or cuts[0]!=0 or cuts[-1]!=len(pitch)
                or any(a>=b for a,b in zip(cuts,cuts[1:]))):
            raise ValueError("字头保护需要原检索器和连续的切分时标")
        self.base=base
        keep,points=boundaries(x,pitch)
        self.stats=dict(points=points.tolist(),reduced_frames=int((keep<.95).sum()),
                        min_multiplier=float(keep.min()))
        self.keep=np.pad(keep,150,mode="reflect")
        self.v=np.pad(pitch>0,150,mode="reflect")
        self.spans=[(max(0,a-4),min(len(pitch),b+4)+300) for a,b in zip(cuts,cuts[1:])]
        self.count=0

    def blend(self,features,hz,rate):
        if self.count>=len(self.spans):
            raise ValueError("多余的检索分块")
        a,end=self.spans[self.count]
        n=2*features.shape[1]
        if (features.shape[0]!=1 or len(hz)!=n or not 0<=end-a-n<=4 or
                not np.array_equal(hz>0,self.v[a:a+n])):
            raise ValueError("字头保护的清浊时标与分块错位")
        self.count+=1
        matched=self.base.blend(features,hz,rate)
        keep=self.keep[a:a+n].reshape(-1,2).mean(1)
        change=torch.from_numpy(1.-keep)[None,:,None].to(features)
        return matched+(features-matched)*change

    def finish(self):
        if self.count!=len(self.spans):
            raise ValueError("字头保护遗漏分块")
        return self.stats
