"""Voicing-aware anti-imaging filters in the two upper-rate RVC synthesis banks."""
from contextvars import ContextVar
from functools import partial
import torch
import torch.nn.functional as F

def smooth(x):
    x=x.clamp(0.,1.)
    return x*x*(3.-2.*x)

def mask(hz):
    # A high note vetoes the residual even in its neighbouring context.
    a=smooth((hz[:,None]-85.)/65.)
    high=F.max_pool1d(hz[:,None],13,1,6)
    return a*smooth((760.-high)/125.)

def attach(net, expert=None, aa=True):
    """Per-instance state. Work before the learned air and balance networks."""
    if hasattr(net,"range21_context"):
        raise ValueError("音域适配器已加载")
    scope=ContextVar("range21_target")
    net.range21_context=scope
    prior=net.decode_detail
    def decode(z,hz,phone,lengths,*args,**kwargs):
        target=hz*(torch.arange(hz.size(-1),device=hz.device)[None]<lengths[:,None])
        token=scope.set((target,mask(target)))
        try:
            return prior(z,hz,phone,lengths,*args,**kwargs)
        finally:
            scope.reset(token)
    net.decode_detail=decode
    def anti_image(amount,layer,inputs,y):
        if not net.range21_aa:
            return y
        _,valid=scope.get()
        # [ -1,4,10,4,-1 ]/16. Unity DC, zero Nyquist, zero second moment.
        q=F.pad(y,(2,2),mode="replicate")
        delta=(4*(q[:,:,1:-3]+q[:,:,3:-1])-q[:,:,:-4]-q[:,:,4:]-6*y)/16.
        gate=F.interpolate(valid,size=y.shape[-1],mode="linear",align_corners=False)
        return y+amount*delta*gate
    net.range21_aa=aa
    for layer,amount in zip(net.trunk.dec.base.ups[-2:],(.16,.24)):
        layer.register_forward_hook(partial(anti_image,amount))
    if expert is not None:
        tract=net.phones.forward
        net.range21=expert
        def forward(raw,segment,fine):
            y,curves=tract(raw,segment,fine)
            return expert(y,scope.get()[0],fine[:,:9]),curves
        net.phones.forward=forward
    return net

