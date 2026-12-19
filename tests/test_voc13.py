import numpy as np
import pytest
import torch
from cover.voc13 import texture,protected,STRIDES
from training.voc13_probe import stats,fft


@pytest.mark.parametrize("i",range(4))
def test_phase_ripple_is_removed_without_changing_frame_mean(i):
    s=STRIDES[i]
    pattern=torch.arange(s,dtype=torch.float32).repeat(1,2,52)
    base=torch.arange(52,dtype=torch.float32)[None,None].repeat_interleave(s,dim=2)
    x=base+pattern
    fixed=x-texture(x,i)
    torch.testing.assert_close(fixed,(base+pattern.mean()).expand_as(x))
    torch.testing.assert_close(texture(base,i),torch.zeros_like(base))


def test_protect_silent_and_matching_wave():
    original=torch.randn(1,1,20000)*.2
    detail=torch.ones(1,9,100)
    assert torch.equal(protected(original,original,detail),original)
    assert torch.isfinite(protected(original*0,original*0,detail)).all()
    assert torch.equal(protected(original,original*.02,detail),original)


def test_phase_score_has_no_gain_bias_and_separates_random_phase():
    rng=np.random.default_rng(124)
    frames=rng.normal(size=(300,1600))
    same=np.broadcast_to(frames[:1],frames.shape)
    m=np.ones(len(frames),dtype=bool)
    assert stats(fft(same),m)["grid"]>.999
    assert abs(stats(fft(frames),m)["grid"])<.01
    assert stats(fft(same),m)["grid"]==pytest.approx(stats(fft(same*.1),m)["grid"])
