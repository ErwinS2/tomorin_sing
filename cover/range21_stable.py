"""Keep the upper partial floor only where the estimated harmonic ridge is reliable."""
import torch
from torch.nn import functional as F
from cover import air14 as a
from cover.range21_dual import Paired
from cover.range21_detail import Articulate
from cover.range21_bank import smooth

class Stable(Articulate):
    def shape(self,hz,x,desc,p,bands,hiss,top):
        base,routes=Paired.shape(self,hz,x,desc,p,bands,hiss,top)
        detail,_=super().shape(hz,x,desc,p,bands,hiss,top)
        # A discontinuity moves several high-order partials across a filter
        # in one 10 ms hop. Use the conservative expert during those crossings.
        notes=hz[:,None].clamp_min(85.).log2()
        span=F.max_pool1d(notes,5,1,2)+F.max_pool1d(-notes,5,1,2)
        move=smooth((span-.025)/.15)
        relative=desc[:,-2:-1]
        noise=smooth((relative+39.)/16.)
        burst=smooth((relative-a.avg(relative,9)-.6)/4.5)
        uncertainty=torch.maximum(move,.48*noise+.52*burst)
        confidence=.78-.66*a.avg(uncertainty,3)
        f=25.*torch.arange(p.size(1),device=p.device)[None,:,None]
        keep=1.-smooth((f-1980.)/1420.)*(1.-confidence)
        db=base+(detail-base)*keep
        den=p.sum(1,keepdim=True).clamp_min(1e-6)
        gain=a.db(((2*a.LOG*db).exp()*p).sum(1,keepdim=True).clamp_min(1e-6)/den)
        return (db-gain).clamp(-6.8,3.6),routes

