"""Whole-phrase objectives evaluated without any user or pretrained model files."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from training import performance_train as pt
from training.performance_probe import evaluate


def losses(pad=0, *, air=False, voiced=True):
    n=pt.SEGMENT+22
    hz=torch.full((1,n),245. if voiced else 0.)
    hz[:,18:21]=0.
    wave=torch.ones(1,n*pt.e.HOP)*.08
    marks=torch.zeros(1,n,2)
    if air:
        marks[:,8:16,0]=1.
        marks[:,14:24,1]=1.
    spec=torch.zeros(1,pt.e.FFT//2+1,n)
    spec[:,round(490*pt.e.FFT/pt.e.SR),:]=1.
    b=SimpleNamespace(hz=F.pad(hz,(0,pad)),wave=F.pad(wave,(0,pad*pt.e.HOP)),
                      marks=F.pad(marks,(0,0,0,pad)),lengths=torch.tensor([n]),
                      spec=F.pad(spec,(0,pad)))
    state=torch.full((1,3,n+pad),.02,requires_grad=True)
    path=SimpleNamespace(state=state,cues=torch.zeros(1,n+pad,4))
    pred=torch.ones(1,pt.e.FFT//2+1,pt.SEGMENT,requires_grad=True)
    values=pt.state_loss(b,path,torch.tensor([22]),pred)
    sum(values).backward()
    assert torch.isfinite(state.grad).all() and torch.isfinite(pred.grad).all()
    assert not state.grad[:,:,n:].any()
    return torch.stack(values).detach()


def test_training_does_not_learn_a_release_from_padding():
    torch.testing.assert_close(losses(),losses(100))


def test_breath_labels_only_supervise_voiced_segments():
    assert losses(air=True)[1]>losses()[1]
    assert not losses(air=True,voiced=False).any()


def test_no_unknown_singer_target(tmp_path):
    corpus=pt.Corpus.__new__(pt.Corpus)
    corpus.rows={}
    with pytest.raises(ValueError,match="拒绝"):
        corpus.example(tmp_path/"candidate.npz")


def test_diagnostic_reports_pitch_only_and_preserves_rests():
    info=evaluate("probe",np.r_[np.zeros(24),np.full(122,213.),np.zeros(30)])
    assert info["low_frames"]==122 and info["unvoiced"]==54
    assert info["low_weight"]>.8 and 0<info["max_cents"]<=18.01
