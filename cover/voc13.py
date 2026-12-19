"""Isolated inference path for G. Change only the specified upsampling sublayer."""
import torch
from torch.nn import functional as F
from cover.stage07 import aa_relu
from cover.articulated import stft5,istft5,envelope

STRIDES=(10,10,2,2)
RATES=(1000,10000,20000,40000)


def texture(x,stage):
    """Estimate the repeating component of the upsampler over about 50 ms.

    The sum over all phases in one input period is zero. Source conditioning is
    never part of this estimate. Use prefix sums for the two highest rates.
    """
    stride=STRIDES[stage]
    parts=x.unflatten(-1,(-1,stride))
    ac=parts-parts.mean(-1,keepdim=True)
    radius=round(.025*RATES[stage]/stride)
    n=parts.shape[2]
    grid=torch.arange(n,device=x.device)
    a=(grid-radius).clamp_min(0)
    b=(grid+radius+1).clamp_max(n)
    integ=F.pad(ac.cumsum(2),(0,0,1,0))
    return ((integ.index_select(2,b)-integ.index_select(2,a))/(b-a)[None,None,:,None]).flatten(2)


def residual(block,x):
    for c1,c2 in zip(block.convs1,block.convs2,strict=True):
        x=c2(aa_relu(c1(aa_relu(x,block.lrelu_slope)),block.lrelu_slope))+x
    return x


def stage_step(dec,i,up,source,aa=False):
    x=up+source
    k=i*dec.num_kernels
    def run(j):
        block=dec.resblocks[k+j]
        return residual(block,x) if aa else block(x)
    acc=run(0)
    for j in range(1,dec.num_kernels):
        acc=acc+run(j)
    return acc/dec.num_kernels


def forward(dec,z,film,speaker,osc,switch,*,variant="G"):
    if variant not in ("G","U","D1","D2","D3","D4","A1","A2","A3","A4"):
        raise ValueError("无此消融条件")
    if not switch.antialias or tuple(u.stride[0] for u in dec.ups)!=STRIDES:
        raise ValueError("需要 G 版 40k 四级上采样")
    x=dec.conv_pre(z*(1.+film))+dec.cond(speaker)
    for i,(up,conv) in enumerate(zip(dec.ups,dec.noise_convs,strict=True)):
        lifted=up(aa_relu(x,dec.lrelu_slope))
        source=conv(osc)
        if variant=="D"+str(i+1):
            lifted=lifted-texture(lifted,i)
        elif variant=="U" and i<2:
            lifted=lifted-(.90 if i==0 else 1.)*texture(lifted,i)
        x=stage_step(dec,i,lifted,source,aa=variant=="A"+str(i+1))
    return dec.conv_post(aa_relu(x,.01))


def protected(original,balanced,detail):
    """Bound the two-stage change inside the decoder, before any vocal EQ.

    Compare the high bands with the local vowel, on the existing 5 ms feature
    grid. Never use reference waveform samples, note locations or a song ID.
    """
    voiced=detail[:,:1]
    original_spec=stft5(original)
    levels,_,_=envelope(original_spec,voiced)
    def loudness(db):
        power=torch.exp(db*(2.302585093/10.)).sum(1,keepdim=True)
        return (10./2.302585093)*F.avg_pool1d(power,23,1,11).clamp_min(1.e-11).log()
    margin=loudness(levels[:,3:])-loudness(detail[:,7:9]*60.)
    # An offset between consonant and vowel may span several 5 ms frames.
    # Keep the energy floor active on both sides of an uncertain transition.
    risk=F.max_pool1d(((2.5-margin)/1.5).clamp(0.,1.),35,1,17)
    risk=F.avg_pool1d(risk,5,1,2,count_include_pad=False)
    # Estimate a broad, short-time energy floor. Do not mix two phase-shifted
    # waveforms in ordinary voiced regions: this can reintroduce a comb.
    def energy(spec):
        p=spec.abs().square()
        both=torch.cat((p[:,:51].sum(1,keepdim=True),p[:,51:180].sum(1,keepdim=True)),1)
        return 4.342945*F.avg_pool1d(both,3,1,1).clamp_min(1.e-9).log()
    spec=stft5(balanced)
    diff=energy(original_spec)-energy(spec)
    severe=((diff[:,:1].abs()-2.5)/2.).clamp(0.,1.)
    bypass=F.max_pool1d(severe,5,1,2)
    rescue=F.avg_pool1d(bypass,5,1,2,count_include_pad=False)
    # Preserve broad consonant levels on already weak or uncertain inputs.
    low=diff[:,:1]-diff[:,:1].clamp(-.14,.14)
    room=(1.-risk)*3.2
    # Avoid any change in the identity case.
    high=diff[:,1:]-diff[:,1:].clamp_min(0.).minimum(room)
    # Small allowance for analysis/synthesis cancellation in unsteady frication.
    motion=F.avg_pool1d(diff[:,1:].abs(),7,1,3)
    high=high+.55*risk*motion.clamp_max(1.)
    ramp=((torch.arange(spec.size(1),device=spec.device)-42)/15.).clamp(0.,1.)[None,:,None]
    adjustment=torch.lerp(low.clamp(-2.5,2.5),high.clamp(-4.,7.),ramp)
    corrected=balanced+istft5(spec*torch.expm1(adjustment*(2.302585093/20)))
    # Recheck the actual overlap-add result where the correction removed
    # considerable consonant energy. The allowance only restores a deficit.
    result=stft5(corrected)
    deficit=(energy(original_spec)-energy(result))[:,1:].clamp(0.,1.5)
    need=F.avg_pool1d((motion-1.).clamp(0.,1.)*risk,5,1,2)
    corrected=corrected+istft5(result*torch.expm1(ramp*need*deficit*(2.302585093/20)))
    return torch.lerp(corrected,original,F.interpolate(rescue,scale_factor=200,mode="linear",align_corners=False))


def decode(dec,z,film,speaker,osc,switch,detail):
    """V inference on an already loaded G decoder. Same excitation for both paths."""
    args=dec,z,film,speaker,osc,switch
    return protected(forward(*args),forward(*args,variant="U"),detail)
