"""Assign complementary residual heads before any waveform is reconstructed."""
import torch
from torch import nn
from cover.range21 import N, Experts
from cover.range21_bank import smooth

class Paired(nn.Module):
    shape=Experts.shape
    forward=Experts.forward

    def __init__(self,control,mix):
        super().__init__()
        self.control=control
        self.mix=mix
        self.off=frozenset()
        self.amount=1.

    def predict(self,x,hz):
        clear,route=self.control.predict(x,hz)
        full,_=self.mix.predict(x,hz)
        # Synthetic low-register terms contribute to vowels, not to sibilants.
        dry=1.-smooth((x[:,3:4]-.15)/.55)
        tone=dry*(1.-.35*x[:,4:5])*smooth((655.-hz[:,None])/200.)
        core=torch.lerp(clear[:,N:N+3],full[:,N:N+3],tone)
        # Gently favour the first three harmonics of a thin voiced vowel.
        ratios=x[:,9+N:9+N+2]*22.-23.
        thin=smooth((-ratios-2.)/10.)
        boost=(.22+.50*thin)*tone
        first=(core[:,:2]+boost).clamp(-1.,1.)
        # Both heads must agree before increasing the gain of an inter-harmonic bin.
        gap=torch.maximum(clear[:,N+3:N+4],full[:,N+3:N+4])
        gap=(gap+.22*dry).clamp(-1.,1.)
        return torch.cat((clear[:,:N],first,core[:,2:3],gap,clear[:,N+4:]),1),route

