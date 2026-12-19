"""Corpus G invariants verified on synthetic features, without access to project recordings."""
from collections import Counter
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import audit_data11 as audit, data11 as d


def mocked_rows(only_real):
    rows = {}
    for kind,n in zip(d.KINDS,(174,53,26),strict=True):
        if only_real and kind!="real":
            continue
        for i in range(n):
            rows[Path(kind+str(i))] = dict(kind=kind,before={"voiced_s":1.0},after={"voiced_s":1.},
                                         signal={"active_db":-1 if i==0 else -.2})
    return rows


@pytest.mark.parametrize("only_real",[False,True])
def test_replay_quotas_and_total_steps(only_real):
    rows = mocked_rows(only_real)
    old = random.getstate()
    plan = d.schedule(rows,only_real)
    assert plan==d.schedule(rows,only_real)
    assert random.getstate()==old
    assert len(plan)==30 and all(len(order)==255 for order in plan)
    for epoch, order in enumerate(plan,1):
        actual = Counter(rows[p]["kind"] for p in order)
        assert tuple(actual[k] for k in d.KINDS)==d.quotas(epoch,only_real)
        assert all(len(set(order[i:i+3]))==3 for i in range(0,len(order),3))
    exposures = Counter(p for order in plan for p in order)
    assert exposures.keys()==rows.keys() and min(exposures.values())>=20
    if not only_real:
        for k in ("ai","synthetic"):
            assert exposures[Path(k+"0")]<exposures[Path(k+"1")]
        for start,end,goals in d.STAGES:
            counts = Counter(rows[p]["kind"] for order in plan[start-1:end] for p in order)
            for k,t in zip(d.KINDS,goals,strict=True):
                assert abs(counts[k]-counts.total()*t/100)<=1


def test_light_masks_are_local_soft_and_positive_only():
    row = dict(after={"falsetto_confidence":"moderate_proxy"},
               light_spans=[dict(start_s=.01,end_s=.05,duration_s=.04,evidence_s=.02,median_hz=420)])
    hz = np.array([420,0,391,420,505,420],np.float32)
    mask = d.light_evidence(row,hz)
    np.testing.assert_allclose(mask,[0,0,0,.425,0,0])
    data = SimpleNamespace(_light={0:torch.tensor(mask),1:torch.tensor(mask[:4])})
    hints = d.Corpus.falsetto(data,[0,1],SimpleNamespace(hz=torch.zeros(2,6)))
    assert hints.shape==(2,6) and hints[0].equal(hints[1])
    with pytest.raises(ValueError,match="假声标注越界"):
        d.light_evidence(row,hz[:4])


def test_neighbors_exclude_ai_song_aliases_bv_and_same_recordings():
    def row(i):
        return dict(frames=16, kind="real", title=f"take{i}",
                    bvid=f"BV{i:010d}", source_sha256=f"{i:064x}")
    rows = {i:row(i) for i in range(6)}
    rows[1]["title"]="take0 (live)"
    rows[2]["bvid"]=rows[0]["bvid"]
    rows[3]["source_sha256"]=rows[0]["source_sha256"]
    rows[5].update(kind="synthetic",source=dict(row(5),guide_sha256=rows[0]["source_sha256"]))
    _,owner,allowed = d._layout(rows)
    assert np.flatnonzero(allowed[0]).tolist()==[4]
    assert not allowed[:,5].any() and not allowed[5,0] and not allowed.diagonal().any()
    bank = np.random.default_rng(44).normal(size=(48,4)).astype("f")
    ids = d._neighbors(bank,owner,allowed,40)
    assert ids.shape==(48,8) and ids.max()<40 and np.all(owner[ids[:8]]==4)
    assert np.isfinite(d.data07._match(bank,ids,owner,allowed)).all()
    ids[0,0]=0
    with pytest.raises(ValueError,match="同源邻居"):
        d.data07._match(bank,ids,owner,allowed)
    with pytest.raises(ValueError,match="检索库不足"):
        d._neighbors(bank,owner,allowed,32)


def test_sampler_state_and_events():
    p = Path("T1.npz")
    wave = np.zeros(120*400,dtype=np.float32)
    hz = np.full(120,440,dtype=np.float32)
    row = dict(kind="real",split="train",clip=p.name,spots=[],high_spans=[],
               light_spans=[dict(start_s=.03,end_s=.21)])
    data = SimpleNamespace(files=[p],rows={p:row},real_only=False,
                           clips=SimpleNamespace(get=lambda path:(wave,hz,None)))
    h = d.AttackSampler(data)
    for epoch in range(1,31):
        h.start_batch()
        h.register(p,120,0,120)
        h.select(torch.tensor([.06]),torch.tensor([41]))
        if epoch==11:
            h = d.AttackSampler(data,h.state())
    result = d.summarize(h,h)
    assert result["draws"]==30 and result["covered"]==120
    assert result["events"]["假声倾向"]["target_met"]==1


def test_holdout_scan_matches_reference():
    rng = np.random.default_rng(2)
    song = rng.normal(size=3*d.p0.SR)
    query = rng.normal(size=d.p0.SR+23)
    assert audit.recording_scan({"a":query},song)["value"]==pytest.approx(d.p0.correlation(query,song))
    start = 1384
    out = audit.recording_scan({"a":-song[start:start+d.p0.SR]},song)
    assert out["value"]==pytest.approx(1) and out["song_s"]==start/d.p0.SR


def test_holdout_scan_does_not_flag_near_silent_fadeout():
    rng = np.random.default_rng(33)
    query = rng.normal(size=d.p0.SR)
    song = np.r_[rng.normal(size=3*d.p0.SR),1.e-7*query]
    scan = audit.recording_scan({"a":query},song)
    assert scan["skipped_lags"]>0 and scan["value"]<.2
    with pytest.raises(ValueError,match="全静音"):
        audit.recording_scan({"a":query},song*1.e-7)
