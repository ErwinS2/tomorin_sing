"""Small deterministic probes for phase-one retrieval, independent of the singer."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

from cover import retrieval
from sing import args_for


def test_pitch_resorts_and_is_bounded():
    # A nearby same-pitch reference may win, an unrelated one must not.
    d = np.array([[1., 1.08, 1.5, 1.6, 2., 2.1, 3., 4., 5.]] * 3, dtype='f')
    ids = np.tile(np.arange(9), (3, 1))
    hz = np.array([220, 440, 0], dtype='f')
    ref = np.array([110, 220, 440] + [220]*6, dtype='f')
    ix, w = retrieval.rerank(d, ids, hz, ref)
    assert ix[0, 0] == 1 and ix[1, 0] != 2
    np.testing.assert_array_equal(ix[2], np.arange(8))
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)


def test_gate_uses_absolute_distance_and_ref_scale():
    ids = np.tile(np.arange(8), (4, 1))
    ids[-1, :] = -1
    d = np.ones((4,8), dtype='f') * np.array([.2, 1, 2, 3], dtype='f')[:, None]
    c = retrieval.confidence(d, ids, np.ones(8, dtype='f'))
    assert c[0] == 1 and c[0] > c[1] > c[2] > c[3] == 0
    np.testing.assert_allclose(c, retrieval.confidence(d*3, ids, 3*np.ones(8)))


def test_smoothing_preserves_boundaries_and_constant_correction():
    x = np.zeros((7,2), dtype='f')
    delta = x.copy()
    delta[1] = 1
    delta[4] = 2
    hz = np.array([330.,330,330,0,330,660,660])
    out = retrieval.continuous(delta, x, hz, np.full(7, 30.))
    assert 0 < out[0,0] < out[1,0] < delta[1,0]
    assert out[3,0] == 0 and out[5,0] < 1e-6
    np.testing.assert_allclose(out.sum(0), delta.sum(0), atol=1e-6)
    constant = np.ones_like(x)
    np.testing.assert_array_equal(retrieval.continuous(constant,x,hz,np.ones(7)), constant)


def test_missing_rows_and_unvoiced_fallback():
    features = torch.full((1,3,768), .5)
    ids = np.tile(np.arange(32), (3,1))
    ids[1] = -1
    d = np.zeros((3,32), dtype='f')
    source = SimpleNamespace(idx=SimpleNamespace(search=lambda q,n:(d,ids)),
                             vectors=np.ones((32,768), dtype='f'))
    bank = dict(scale=np.ones(32, dtype='f'), f0=np.full(32, 440, dtype='f'))
    for mode in ("pitch","adaptive","smooth"):
        r = retrieval.GuidedRetrieval(source, bank, mode)
        pitch = np.array([440., 0, 220, 0, 0, 0])
        assert r.blend(features,pitch,0) is features
        out = r.blend(features,pitch,.5)
        np.testing.assert_allclose(out[0,:,0].numpy(), [.75,.5,.57], atol=1e-6)
        with pytest.raises(ValueError):
            r.blend(features,pitch[:1],.5)


def test_cli_keeps_baseline_and_requires_compatible_index(tmp_path):
    f = tmp_path/"guide.wav"
    f.touch()
    assert args_for([str(f)]).retrieval == "base"
    with pytest.raises(SystemExit):
        args_for([str(f),"--voice","pure20","--retrieval","smooth"])
    for setup in ([], ["--voice","pure20","--index-rate","0"]):
        with pytest.raises(SystemExit):
            args_for([str(f),*setup,"--retrieval","adaptive"])
