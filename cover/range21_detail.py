"""A local floor for *periodic* upper partials in the paired vocal tract."""
import torch
from cover import air14 as a
from cover.range21_dual import Paired
from cover.range21_bank import smooth,mask

class Articulate(Paired):
    def shape(self,hz,x,desc,p,bands,hiss,top):
        db,routes=super().shape(hz,x,desc,p,bands,hiss,top)
        f=torch.arange(p.size(1),device=p.device)[None,:,None]*25.
        # Raise only bins on a voiced harmonic ridge. Neighbouring noise remains suppressed.
        funda=hz[:,None].clamp_min(85.)
        distance=(f-(f/funda).round()*funda).abs()
        # Stay on the ridge rather than widening the mask in the upper octave.
        width=(.155*funda).clamp(50.,88.)
        periodic=smooth((width+9.-distance)/23.)
        active=x[:,1:2]*mask(hz)
        upper=smooth((f-1980.)/1400.)*smooth((14600.-f)/3000.)
        # The floor acts on the *change* from the synthesized tone, never the tone level.
        amount=.28+1.25*smooth((f-3750.)/1450.)
        presence=(amount-db).clamp(0.,4.1)*upper*periodic
        h1,h23,h46=bands
        # Limit growth of partials 4-6 at the expense of H1-3 on a thin low note.
        # Rebalance weak partials only. Do not inflate an already dominant H1.
        deficit=smooth((-desc[:,18:20]-3.)/13.)
        extra=((.33+1.35*deficit[:,:1])*h1+(.33+1.55*deficit[:,1:2])*h23-.26*h46)
        extra=extra*smooth((hz[:,None]-105.)/70.)*smooth((578.-hz[:,None])/180.)
        vowel=1.-smooth((x[:,3:4]-.18)/.56)
        db=db+active*(presence*(.32+.68*vowel)+extra*vowel*(1.-.25*x[:,4:5]))
        den=p.sum(1,keepdim=True).clamp_min(1e-6)
        gain=a.db(((2*a.LOG*db).exp()*p).sum(1,keepdim=True).clamp_min(1e-6)/den)
        return (db-gain).clamp(-6.8,3.6),routes

