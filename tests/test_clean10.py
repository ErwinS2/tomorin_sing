"""The audio pass preserves take boundaries and is independent from model training."""
import numpy as np
import pytest

from training import clean10 as c, dry10, assemble10 as a


def tone(n=80000):
    t = np.arange(n)/40000
    return (.17*np.sin(2*np.pi*430*t)+.018*np.sin(2*np.pi*860*t)).astype("f")


@pytest.mark.parametrize("n",[40000, 41200, 92800,172000])
def test_denoise_is_aligned_and_preserves_stationary_voice(n):
    x=tone(n)
    y,stats=c.reduce_noise(x)
    assert y.shape == x.shape and np.isfinite(y).all() and y.dtype==np.float32
    assert np.corrcoef(x,y)[0,1] > .999
    assert .9 < np.linalg.norm(y)/np.linalg.norm(x) < 1.005
    assert stats["max_reduction_db"] <= 4.501


def test_noise_is_reduced_in_quiet_intervals():
    x=tone()
    x[:32000]=0.
    x+=np.random.default_rng(12).normal(0,.002,x.size)
    y,_=c.reduce_noise(x)
    assert .5 < np.linalg.norm(y[2000:29000])/np.linalg.norm(x[2000:29000]) < .94
    assert np.corrcoef(x[40000:],y[40000:])[0,1] > .999
    assert np.max(abs(c.normalize(y)))<=.921


def test_reverb_separation_cannot_remove_entire_vowel():
    x=tone()
    bad=x.copy()
    bad[18000:55000]=0
    change, note=c.blend(x,bad)
    out=x+change
    assert note["protected_frames"]>=80
    assert np.linalg.norm(out[20000:53000])>.85*np.linalg.norm(x[20000:53000])
    np.testing.assert_array_equal(out[:9000],x[:9000])


def test_recover_cancelled_mid_without_changing_source():
    x=tone()
    pair=np.column_stack([x,-x])
    mid,ch=c.mono(pair)
    assert ch==0 and np.array_equal(x,mid)
    assert np.array_equal(pair[:,1],-x)
    z,p=dry10.padded(pair)
    assert np.array_equal(z[p:-p],pair)


def test_classification_does_not_equate_synthetic_or_high_with_falsetto():
    row=dict(kind="synthetic",id="S1",title="unseen",
             after=dict(high_candidate=True,falsetto_candidate=False,voiced_s=1.1))
    t={"S1":dict(hit_pct=92.)}
    assert a.classify(row,t)==("高音",None)
    row["after"].update(high_candidate=False, falsetto_candidate=True)
    assert a.classify(row,t)==("假声倾向",None)
    row.update(kind="real",after={})
    assert a.classify(row,t)==("真人全量",None)


def test_weak_note_kept_even_when_high_f0_not_present():
    x=tone()
    before=dict(voiced_s=1.,clear_c5_s=0.,falsetto_s=0.)
    assert c.accepted(before,before,x,x)
    assert not c.accepted(before,before,x,x*.1)
    assert not c.accepted(before,dict(before,voiced_s=.3),x,x)


def test_source_overlap_and_duplicate_protection():
    r=dict(bvid="BV1234567890",title="音源",id="T001",sha256="a"*64,source_sha256="b"*64,
           start_s=0.,end_s=1.,frames=100)
    x=dict(r,id="S002",sha256="c"*64)
    with pytest.raises(ValueError,match="重叠"):
        a.validate_groups([r,x],[])
    x.update(start_s=1.,end_s=2.)
    a.validate_groups([r,x],[])
    with pytest.raises(ValueError,match="留出"):
        a.validate_groups([r],[x])
