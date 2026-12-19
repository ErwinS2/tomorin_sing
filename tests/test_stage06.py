"""Checks for E independent training, pitch evidence and rendering."""
import numpy as np
import pytest
import torch

from cover.articulated import details, Switches
from cover.performance import register_mix
from cover.stage06 import RegisterPhones
from cover.stage06_infer import load_trained, refine_pitch
from training.stage06_loss import periodicity, vocal_targets


def test_pitch_repairs_require_guide_period_evidence():
    x = np.sin(np.arange(40*160)*2*np.pi*250/16000).astype("f")
    hz = np.full(40, 250., dtype="f")
    hz[12:14] = 500.
    hz[25] = 500.
    y, changes = refine_pitch(x, hz)
    np.testing.assert_allclose(y, 250., rtol=1e-6)
    assert len(changes) == 2 and (hz == 500).sum() == 3
    assert changes[0]["start"] == 12 and changes[0]["end"] == 14
    # No waveform support, no repair.
    unchanged, changes = refine_pitch(x*0, hz)
    assert not changes and np.array_equal(unchanged, hz)
    hz[12:14] = 0.
    y, changes = refine_pitch(x, hz)
    assert len(changes) == 1 and np.array_equal(hz>0, y>0)


def test_glides_and_sustained_jumps_are_protected():
    f = np.hstack((np.geomspace(125., 500., 60), np.full(12, 240.))).astype("f")
    x = np.sin(np.arange(len(f)*160)*2*np.pi*250/16000).astype("f")
    out, fixes = refine_pitch(x, f)
    assert np.array_equal(f, out) and not fixes
    with pytest.raises(ValueError):
        refine_pitch(x[1:], f)
    with pytest.raises(ValueError):
        refine_pitch(x, f*np.nan)


def test_confidence_is_relative_to_supplied_f0_and_not_loudness():
    hz = torch.full((1, 80), 250.)
    x = torch.sin(torch.arange(32000)*2*torch.pi/160)[None,None]
    good = periodicity(x, hz)
    assert good[:, :, 1:-1].min() > .999
    assert periodicity(x, hz*2)[:, :, 1:-1].max() < -.999
    assert torch.isfinite(periodicity(x*0, hz)).all()
    assert not periodicity(x, hz*0).count_nonzero()
    torch.testing.assert_close(good, periodicity(x*.1, hz), atol=1e-5, rtol=1e-5)


def test_voiced_losses_update_prior_and_confidence_without_changing_target():
    x = torch.randn(2, 1, 32000)
    y = torch.randn_like(x, requires_grad=True)
    hz = torch.full((2, 80), 230.)
    hz[0, 60:] = 590.
    hz[1] = 0
    scores = torch.full((2, 1, 80), .7, requires_grad=True)
    loss = vocal_targets(x, y, details(x, hz), hz, scores)
    assert set(loss) == {"period_fit", "pitch_confidence", "register_balance"}
    assert all(torch.isfinite(v) and v>0 for v in loss.values())
    sum(loss.values()).backward()
    for tensor in (scores, y):
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad[0].count_nonzero() and not tensor.grad[1].count_nonzero()


def test_register_banks_smoothly_control_voiced_interior_only():
    x = torch.randn(3, 1, 32000)
    z = torch.randn(3, 192, 80)
    hz = torch.tensor([180., 680., 0.])[:, None].expand(-1,80)
    v = torch.zeros(3, 9, 160)
    v[:2,:2] = 1.
    d = torch.cat((v, register_mix(hz).repeat_interleave(2,-1)),1)
    module = RegisterPhones()
    out, controls = module(x,z,d,Switches())
    assert torch.equal(out[2],x[2])
    assert controls[0,0,60] > controls[1,0,60]
    assert controls[1,-1,60] < controls[0,-1,60]
    out.mean().backward()
    assert module.register.weight.grad.abs().sum() > 0
    assert torch.equal(x,module(x,z,d,Switches(resonance=False))[0])


def test_loader_rejects_unrelated_model_before_allocating_trunk(tmp_path):
    path = tmp_path/"old.pth"
    torch.save({"performance_version": 1, "version":"v2"},path)
    with pytest.raises(ValueError, match="E 版"):
        load_trained(path,"cpu")
