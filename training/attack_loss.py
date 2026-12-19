"""Supervise the start of a syllable from the target singer, never the guide timbre."""
import torch
from torch.nn import functional as F
from training.spectral import _window


def bands(wave):
    # 12.8 ms windows at 5 ms offsets distinguish a transient from a held fricative.
    z=torch.stft(wave[:,0].float(),512,hop_length=200,center=True,
                 window=_window(512,wave.device),normalized=True,return_complex=True)
    power=z.abs().square()[...,:-1]
    cuts=(1,9,22,42,73,112,164)
    return .5*torch.log(torch.stack([power[:,a:b].mean(1) for a,b in zip(cuts,cuts[1:])],1)+1.e-6)


def weights(ref,hz):
    # Changes of voicing alone miss consonants between two voiced syllables.
    # Also detect rapid energy rises and place extra support on the ensuing attack.
    voiced=(hz>0).float()[:,None].repeat_interleave(2,-1)
    start=F.relu(voiced-F.pad(voiced[...,:-1],(1,0),mode="replicate"))
    lag=F.pad(ref[...,:-4],(4,0),mode="replicate")
    flux=((ref-lag).relu().mean(1,keepdim=True)-.28).div(.78).clamp(0.,1.)
    active=((ref.amax(1,keepdim=True)+6.15)/1.9).clamp(0.,1.)
    peaks=torch.maximum(start,flux)*active
    # The 10 ms before the event also captures the release of a stop.
    mask=F.max_pool1d(F.pad(peaks,(10,2)),13,1)
    return F.avg_pool1d(mask,5,1,2)*active


def articulation(fake,real,hz):
    """Penalize blurred consonants and unsupported short high-frequency overshoots."""
    ref=bands(real.detach())
    est=bands(fake)
    mask=weights(ref,hz)
    def err(x,y,weight):
        e=F.smooth_l1_loss(x,y,reduction="none",beta=.25)
        return (e*weight).sum()/weight.expand_as(e).sum().clamp_min(1.)
    color=err(est,ref,mask)
    slope=err(est.diff(dim=2),ref.diff(dim=2),mask[...,1:])
    def excess(x):
        return x[:,3:]-F.avg_pool1d(x[:,3:],7,1,3,count_include_pad=False)
    # No absolute brightness ceiling. A sharp stop in the target remains sharp.
    spike=(excess(est)-excess(ref).clamp_min(0.)-.15).relu()
    burst=err(spike,torch.zeros_like(spike),mask)
    return color,slope,burst,mask.mean()
