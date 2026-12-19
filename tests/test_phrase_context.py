"""CPU-only fixtures. No real voice, GPU, network or model weights are required."""
import json

import numpy as np
import pytest

from cover.phrase_plan import plan
from training import phrase_context as pc


def fixture_cut(tmp_path, monkeypatch, *, offset=5, outside=True, radius=600, cache=False):
    target = tmp_path / "train" / "voice.npz"
    target.parent.mkdir(exist_ok=True)
    hz = np.full(100, 240., dtype="f")
    hz[30:35] = 0
    np.savez(target, f0=hz, audio=np.ones(len(hz)*400, dtype="f"))
    cut = pc._Cut(target.name, offset, offset+len(hz), pc.digest(target))
    track = tmp_path / "track.wav" if outside else None
    monkeypatch.setattr(pc, "_inventory", lambda folder: {(track, "a"*64): [cut]})
    ctx = pc.PhraseContext(tmp_path, radius=radius, cache=cache)
    return target, ctx, hz


def test_same_source_before_crop_preserves_training_f0(tmp_path, monkeypatch):
    p, ctx, f0 = fixture_cut(tmp_path, monkeypatch)
    track = np.full(215, 200., dtype="f")
    track[5:105] = 500.
    monkeypatch.setattr(ctx, "_track", lambda *args: track)
    actual = ctx.get(p)
    expected = plan(np.r_[track[:5],f0,track[105:]], vibrato=0.)[1][5:105]
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32 and actual.shape == (100,4)
    assert not actual[30:35].any()
    assert np.all(track[5:105] == 500)
    assert actual[-1,0] < .6 and actual[-1,2] < plan(f0,vibrato=0.)[1][-1,2]
    ctx.get(p)
    summary=ctx.summary()
    assert (summary["clips"],summary["left_frames"],summary["right_frames"]) == (1,5,110)


@pytest.mark.parametrize("outside,radius", [(False,600),(True,0)])
def test_missing_source_or_disabled_context_keeps_whole_clip(tmp_path, monkeypatch, outside, radius):
    p, ctx, f0 = fixture_cut(tmp_path, monkeypatch, outside=outside, radius=radius)
    monkeypatch.setattr(ctx, "_track", lambda *a: pytest.fail("context must not be inferred"))
    np.testing.assert_array_equal(ctx.get(p), plan(f0,vibrato=0.)[1])
    assert ctx.summary()["local"] == 1 and not ctx.summary()["extended"]
    assert not (tmp_path / "cache").exists()


def test_radius_on_both_sides_and_no_unknown_candidates(tmp_path, monkeypatch):
    p, ctx, f0 = fixture_cut(tmp_path, monkeypatch, offset=40, radius=15)
    track = np.linspace(190,300,180,dtype="f")
    monkeypatch.setattr(ctx, "_track", lambda *args: track)
    with pytest.raises(ValueError):
        ctx.get(tmp_path / p.name)
    with pytest.raises(ValueError):
        ctx.get(p.with_name("L001.npz"))
    expected = plan(np.r_[track[25:40], f0, track[140:155]], vibrato=0.)[1][15:-15]
    np.testing.assert_array_equal(ctx.get(p), expected)
    assert ctx.extents[p.name] == (15,15)


def test_source_windows_and_sample_alignment():
    cuts=[pc._Cut("a",10,100,"a"),pc._Cut("b",120,130,"b"),pc._Cut("c",180,190,"c")]
    assert pc._windows(cuts[::-1],15)==[[0,145],[165,205]]
    x=np.random.default_rng(17).normal(size=210*400).astype("f")
    y=x[120*400:130*400]*.4
    pc._aligned(x,cuts[1],y)
    with pytest.raises(ValueError):
        pc._aligned(x,cuts[1],np.roll(y,400))
    with pytest.raises(ValueError):
        pc._aligned(x[:125*400],cuts[1],y)


def test_source_requires_exact_part_hash_and_enclosing_time(tmp_path, monkeypatch):
    monkeypatch.setattr(pc,"MATERIALS",tmp_path)
    stems=tmp_path / "真人新候选/分轨"
    stems.mkdir(parents=True)
    q=dict(metadata={},source_sha256="source",bvid="BV123",offset_s=41.,source_end_s=44.,url="video?p=2")
    meta=dict(source="source",sha256="stem",start=39,end=48,url=q["url"])
    for i,bad in enumerate([dict(url="video?p=1"),dict(source="other"),dict(start=42),dict(end=43)]):
        (stems/f"BV123_{i}.json").write_text(json.dumps({**meta,**bad}),encoding="utf8")
    assert pc._source(q)==(None,None,0)
    ok=stems/"BV123_4.json"
    ok.write_text(json.dumps(meta),encoding="utf8")
    assert pc._source(q)==(ok.with_suffix(".wav"),"stem",3900)


def test_cache_is_pitch_only_validated_and_immutable_across_calls(tmp_path, monkeypatch):
    cache=tmp_path / "cache"
    monkeypatch.setattr(pc,"CACHE",cache)
    p, ctx, f0=fixture_cut(tmp_path,monkeypatch,cache=True)
    # Exercise the complete lazy cache path with a small stand-in for RMVPE.
    monkeypatch.setattr(pc.audio,"decode",lambda *args:np.ones((150*441,2),dtype="f"))
    monkeypatch.setattr(pc.audio,"resample",lambda *args:np.ones(150*400,dtype="f"))
    monkeypatch.setattr(pc.signal,"sosfiltfilt",lambda sos,x:x)
    monkeypatch.setattr(pc.voice,"analyze",lambda x,*a,**kw:(None,np.full(len(x)//441,230.,dtype="f")))
    ctx._model=object()
    cues=ctx.get(p)
    file,=cache.glob("*.npz")
    with np.load(file,allow_pickle=False) as item:
        assert sorted(item.files)==["checksum","f0"]
        assert item["f0"].shape==(150,)
        check=item["checksum"]
    monkeypatch.setattr(pc.audio,"decode",lambda *args:pytest.fail("must use valid cache"))
    clone=pc.PhraseContext(tmp_path,cache=True)
    np.testing.assert_array_equal(clone.get(p),cues)
    np.savez(file, f0=np.zeros(150,dtype="f"),checksum=check)
    with pytest.raises(ValueError,match="缓存"):
        pc.PhraseContext(tmp_path,cache=True).get(p)


def test_modified_training_feature_fails_closed(tmp_path, monkeypatch):
    p,ctx,_=fixture_cut(tmp_path,monkeypatch,outside=False)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError,match="特征"):
        ctx.get(p)
