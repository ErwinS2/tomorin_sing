"""Numerical safety checks for the optional FP32 path. All operations run on CPU."""
import random

import numpy as np
import pytest
import torch

from training import engine as e
from training import benchmark_engine as bench


def _clips(tmp_path):
    rng = np.random.default_rng(42)
    paths = []
    for i, frames in enumerate((120, 319, 350)):
        path = tmp_path / f"{i}.npz"
        np.savez(path, audio=rng.uniform(-.1, .1, frames * e.HOP).astype("f"),
                 f0=rng.uniform(85, 700, frames).astype("f"),
                 phone=rng.normal(size=(frames, 768)).astype("f"))
        paths.append(path)
    return paths


def test_cache_bounds_validation_and_fresh_crops(tmp_path, monkeypatch):
    paths = _clips(tmp_path)
    read = e._read_clip
    calls = []

    def spy(p):
        calls.append(p)
        return read(p)

    monkeypatch.setattr(e, "_read_clip", spy)
    cache = e._ClipCache(1)
    for path in paths * 2:
        cache.get(path)
    assert calls == paths + paths[1:]
    assert cache.nbytes == 120 * (1 + e.HOP + 768) * 4 <= 2**20
    assert all(not a.flags.writeable for a in cache.get(paths[0]))
    assert e._ClipCache(0).get(paths[0])[1].size == 120
    with pytest.raises(ValueError):
        e._ClipCache(-1)
    # One cache per run. The next invocation revalidates every file.
    a = _clips(tmp_path)
    np.savez(a[0], audio=np.zeros(120 * e.HOP, "f"), f0=np.full(120, np.nan, "f"),
             phone=np.zeros((120, 768), "f"))
    with pytest.raises(ValueError, match="特征"):
        e._ClipCache(32).get(a[0])


def test_batch_seed_and_unpaired_last_example(tmp_path):
    paths = _clips(tmp_path)
    cache = e._ClipCache(8)
    crops = []
    for seed in (7, 18):
        chunks = bench._chunks(paths, seed, 2)
        assert len(chunks[-1]) == 1
        assert bench._cpu_cycle(chunks, cache, seed, True) == bench._cpu_cycle(chunks, None, seed, True)
        rng1 = random.Random(seed)
        rng2 = random.Random(seed)
        a = e._batch(paths[1:], torch.device("cpu"), rng1)
        b = e._batch(paths[1:], torch.device("cpu"), rng2, cache)
        assert rng1.getstate() == rng2.getstate()
        assert all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))
        assert b[0].shape == (2, e.HOP * e.MAX_FRAMES)
        crops.append(b[0])
    assert not torch.equal(*crops)


@pytest.mark.parametrize("channels,size", [(1, 12800), (125, 32)])
def test_batched_reference_crops_at_edges(channels, size):
    x = torch.randn(3, size + 12, channels).transpose(1, 2)
    ids = torch.tensor([0, 3, 12])
    assert torch.equal(e.slice_segments(x, ids, size), e._gather_segments(x, ids, size))


class _Generator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.33))

    def forward(self, phones, lengths, pitch, f0, spectrum, lens, speakers):
        ids = lengths - e.SEGMENT
        fake = torch.sin(torch.arange(e.SEGMENT * e.HOP) * .072)[None, None]
        fake = fake.expand(len(ids), 1, -1) * self.weight
        z = f0[:, None] * .003
        mask = torch.ones_like(z)
        return fake, ids, None, mask, (z, z, z * self.weight, z * .1, z, z * .1)


class _Discriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.27))

    def forward(self, real, fake):
        r, f = real * self.weight, fake * self.weight
        return [r], [f], [[r]], [[f]]


def test_fp32_steps_match_gradients_moments_and_log_reduction(tmp_path):
    paths = _clips(tmp_path)
    filt = torch.rand(125, e.FFT // 2 + 1)
    window = torch.hann_window(e.FFT)

    def trial(fast):
        g, d = _Generator(), _Discriminator()
        opts = [torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(.8, .99), eps=1e-9, foreach=False)
                for net in (g, d)]
        cache = e._ClipCache(8) if fast else None
        losses = []
        for i, chunk in enumerate((paths[:2], paths[2:])):
            batch = e._batch(chunk, torch.device("cpu"), random.Random(i), cache)
            out = e._step(g, d, *opts, batch, window, filt, fast)
            assert d.weight.requires_grad
            if fast:
                assert out.grad_fn is None and not out.requires_grad
            losses.append(out)
        states = [g.weight, d.weight]
        for opt in opts:
            for state in opt.state.values():
                states.extend((state["step"], state["exp_avg"], state["exp_avg_sq"]))
        return e._loss_array(losses), bench._hash_tensors(states)

    baseline, before = trial(False)
    optimized, after = trial(True)
    assert before == after
    assert np.array_equal(baseline, optimized)
    assert np.array_equal(np.mean(baseline, axis=0), optimized.mean(axis=0))
    assert np.isfinite(baseline).all()


def test_invalid_mode_fails_before_creating_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv("RVC_ENGINE_MODE", "unknown")
    with pytest.raises(ValueError, match="RVC_ENGINE_MODE"):
        e.train(tmp_path, tmp_path / "bad", None, None, epochs=1, batch_size=1,
                save_every=1, device="cpu")
    assert not (tmp_path / "bad").exists()


def test_partial_epoch_resume_with_fast_path_matches_uninterrupted_compat(tmp_path, monkeypatch):
    data = tmp_path / "features"
    (data / "train").mkdir(parents=True)
    _clips(data / "train")
    monkeypatch.setattr(e, "SynthesizerTrnMs768NSFsid", lambda *a, **kw: _Generator())
    monkeypatch.setattr(e, "MultiPeriodDiscriminatorV2", _Discriminator)
    monkeypatch.setattr(e, "_load_base", lambda *a: None)
    kwargs = dict(device="cpu", epochs=2, batch_size=2, save_every=2, seed=2026)
    ref, other = tmp_path / "baseline", tmp_path / "continued"
    monkeypatch.setenv("RVC_ENGINE_MODE", "compat")
    e.train(data, ref, None, None, **kwargs)
    e.train(data, other, None, None, max_steps=1, **kwargs)
    part = torch.load(other / "resume.pt", map_location="cpu", weights_only=True)
    assert (part["epoch"], part["steps"], part["offset"]) == (0, 1, 2)
    monkeypatch.setenv("RVC_ENGINE_MODE", "fast")
    monkeypatch.setenv("RVC_CACHE_MIB", "8")
    e.train(data, other, None, None, resume=True, **kwargs)
    a, b = [torch.load(p / "resume.pt", map_location="cpu", weights_only=True) for p in (ref, other)]
    assert (b["epoch"], b["steps"], b["offset"]) == (2, 4, 0)
    assert a.keys() == b.keys()
    for key in ("rng", "g", "d"):
        torch.testing.assert_close(a.pop(key), b.pop(key), rtol=0, atol=0)
    for key in ("opt_g", "opt_d"):
        torch.testing.assert_close(a[key].pop("state"), b[key].pop("state"), rtol=0, atol=0)
    assert a == b


def test_coverage_and_spectral_resume_are_reproducible(tmp_path,monkeypatch):
    class DrawGenerator(_Generator):
        def forward(self,phones,lengths,*args,segment_selector):
            fake,_,none,mask,latent=super().forward(phones,lengths,*args)
            ids=segment_selector(torch.rand(len(lengths)),lengths-e.SEGMENT+1)
            return fake,ids,none,mask,latent
    monkeypatch.setattr(e,"SynthesizerTrnMs768NSFsid",lambda *a,**k:DrawGenerator())
    monkeypatch.setattr(e,"MultiPeriodDiscriminatorV2",_Discriminator)
    monkeypatch.setattr(e,"_load_base",lambda *args:None)
    monkeypatch.setenv("RVC_SEGMENT_POLICY","coverage")
    data=tmp_path/"data"
    (data/"train").mkdir(parents=True)
    _clips(data/"train")
    ref,trial=tmp_path/"ref",tmp_path/"trial"
    options=dict(device="cpu",epochs=3,batch_size=2,save_every=3,seed=2026,spectral_weight=1.)
    e.train(data,ref,None,None,**options)
    e.train(data,trial,None,None,max_steps=3,**options)
    with pytest.raises(ValueError,match="频谱损失"):
        e.train(data,trial,None,None,resume=True,**dict(options,spectral_weight=.1))
    e.train(data,trial,None,None,resume=True,**options)
    a,b=[torch.load(p/"resume.pt",weights_only=True,map_location="cpu") for p in (ref,trial)]
    assert (a["steps"],a["epoch"],len(a["window_history"]))==(6,3,3)
    for k in ("g","d","opt_g","opt_d","window_history","rng"):
        torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
