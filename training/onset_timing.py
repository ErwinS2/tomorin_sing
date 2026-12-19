"""Intervene on feature timing, index strength, pitch and segment boundaries independently."""
import numpy as np
from torch.nn import functional as F
from training import onset_ablation as ab
from training import thermal
from cover.performance import Performance
from torch import nn


class Features(Performance):
    def __init__(self,trunk,mode):
        nn.Module.__init__(self)
        self.trunk,self.mode=trunk,mode

    def infer(self,phone,*args,**kwargs):
        if self.mode=="delay10":
            phone=F.pad(phone.transpose(1,2),(1,0),mode="replicate")[:,:,:-1].transpose(1,2)
        if self.mode=="advance10":
            phone=F.pad(phone.transpose(1,2),(0,1),mode="replicate")[:,:,1:].transpose(1,2)
        if self.mode=="linear":
            phone=F.interpolate(phone[:,::2].transpose(1,2),size=phone.shape[1],
                                mode="linear",align_corners=False).transpose(1,2)
        return self.trunk.infer(phone,*args,**kwargs)


def run():
    net,base,_,_,meta,_=ab.init()
    guide,x,hz,cuts,plan=base
    cache={}
    g=ab.measure(guide)
    rows=[]
    for seed in (2026,2027,2028):
        for mode in ("D","linear","delay10","advance10","one_chunk","no_voiced_cond","joint"):
            thermal.pause_if_hot(block=True)
            current=base
            if mode=="one_chunk":current=guide,x,hz,[0,len(hz)],plan
            if mode=="no_voiced_cond":
                # Zero the learned pitch residual only. Keep the F0 and the NSF input intact.
                h=net[1].trunk.enc_p.acoustic.pitch.register_forward_hook(lambda m,a,z:z*0.)
            try:
                if mode=="joint":
                    # Set latent noise to zero and independently switch off retrieval.
                    current_net=(*net[:3],None)
                    from unittest.mock import patch
                    with patch.object(ab,"RATE",0.):
                        stages,_=ab.run_one(current_net,current,cache,"no_latent",seed)
                else:
                    stages,_=ab.run_one(net,current,cache,"D",seed,Features(net[1],mode))
            finally:
                if mode=="no_voiced_cond":h.remove()
            if mode=="D" and seed==2026:ab.verify(stages["final"],"D",meta)
            score=ab.measure(stages["final"])
            rows.append(dict(arm=mode,seed=seed,score=score))
            print(seed,mode,[round(float(q["bands"][0]-r["bands"][0]),2) for q,r in zip(score,g)],flush=True)
            ab.record(ab.OUT/"时序消融.json",weights=meta["settings"]["trained"],guide=g,runs=rows,
                      code=ab.digest(ab.Path(__file__)))


if __name__=="__main__":
    run()
