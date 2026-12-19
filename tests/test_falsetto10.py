"""Checks for synthetic register controls without running E or changing an index."""
from dataclasses import dataclass
import numpy as np
import pytest
import torch

from training import falsetto10 as f


@dataclass
class Delivery:
    state: torch.Tensor
    gains: torch.Tensor
    gain_db: torch.Tensor


def test_light_controls_are_silent_outside_voiced_high_frames():
    hz = torch.tensor([[0., 220., 290., 510., 600., 610., 680., 690., 690., 690., 0.]])
    gate = (hz > 0).float()[:, None]
    gain = torch.zeros(1, 9, hz.size(1))
    local = (None, torch.ones_like(gain), None, None, gate)
    path = Delivery(torch.full((1, 3, hz.size(1)), .35),gain,gate*0)
    replacement, light = f.color(local,path,hz,.9)
    protected = (hz[0] <= 345.)
    for name in ("state","gains","gain_db"):
        assert torch.equal(getattr(path,name)[...,protected],getattr(light,name)[...,protected])
    assert torch.equal(local[1][...,protected],replacement[1][...,protected])
    assert torch.equal(path.state[:,0],light.state[:,0])
    assert torch.equal(path.gains[:,8],light.gains[:,8])
    assert light.state[0,1,6] > path.state[0,1,6] and light.state[0,2,6] < path.state[0,2,6]
    assert light.gains[0,0,6] > 0 and light.gains[0,1:8,6].max() < 0
    assert light.gain_db[0,0,6] < 0 and not path.gains.count_nonzero()


def test_key_selection_respects_upper_register():
    with pytest.raises(ValueError):
        f.semitones(np.zeros(300))
    assert 7 <= f.semitones(np.full(200, 330.)) <= 11
    assert f.semitones(np.r_[np.full(180,300.),np.full(20,720.)]) <= 1
    assert f.semitones(np.full(200,820.)) == 0


def test_touching_clips_and_distinct_sources_are_not_overlaps():
    a = dict(source_sha256="same",start=8.,end=10.)
    b = dict(source_sha256="same",start=10.,end=14.)
    assert not f.conflicts(a,[b])
    assert f.conflicts(a,[dict(b,start=9.99)])
    assert not f.conflicts(a,[dict(b,start=9.,source_sha256="other")])


def test_audit_pitch_track_uses_original_grid_and_skips_silence():
    t=np.arange(44100)/44100
    y=(.15*np.sin(2*np.pi*550.*t)).astype("f")
    y[:8820]=0
    pitch=f.track(y,44100,100)
    assert pitch.shape==(100,) and not pitch[:18].any()
    assert abs(np.median(pitch[30:90])-550)<1.


def test_actual_guide_pool_is_reviewed_disjoint_and_reserved_sources_absent():
    if not f.F_RECORD.is_file():
        pytest.skip("local-only corpus")
    rows = list(f.sources())
    assert len(rows)>=27 and len({r["sha256"] for r in rows})==len(rows)
    refs = f.read(f.F_RECORD)
    titles = {f.p0.song_key(r["title"]) for r in refs["references"]+refs["comparison"]}
    for n, r in enumerate(rows):
        assert r["bvid"] not in {"BV1Ti42197N8","BV1xzcuewEKT"}
        assert r["原听评"] and f.p0.song_key(r["title"]) not in titles
        assert not f.conflicts(r,rows[:n])
        assert r["id"][0] in ("W", "S")
