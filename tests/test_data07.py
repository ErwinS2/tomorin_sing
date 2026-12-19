"""CPU-only regression tests for the F07 corpus and retrieval rehearsal."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import data07 as d


def candidate():
    metrics = dict(speaker=.45, side_db=-14., harmonic_peak=.013, weak=.10,
                   periodicity=.90, flags=[], reject=False)
    return dict(metrics=metrics, normalized_check=metrics.copy(),
                duplicates_flagged=False, near_copy={"part_peak": .79})


@pytest.mark.parametrize("group, key, value", [
    ("metrics", "flags", ["voice"]),
    ("metrics", "periodicity", .899),
    ("metrics", "side_db", -13.99),
    ("metrics", "speaker", .449),
    ("normalized_check", "reject", True),
    ("normalized_check", "speaker", .449),
    ("normalized_check", "harmonic_peak", .014),
    ("normalized_check", "weak", .101),
    ("near_copy", "part_peak", .8),
])
def test_screening_requires_all_checks(group, key, value):
    row = candidate()
    assert not d.screening(row)
    row[group][key] = value
    assert d.screening(row)


def test_marks_do_not_assume_soft_means_airy_or_overrun_the_window():
    note = ["P02", "", ["轻", 0, .25], ["实转气", .4, 1.88], ["吸", 2., 2.3]]
    marks = d.annotation(note, 181)
    assert [m["label"] for m in marks] == ["轻声", "气实转换", "气实转换", "气实转换"]
    assert marks[1]["start"] == .4 and marks[-1]["end"] == 1.81
    assert all(0 < round(100*(m["end"]-m["start"])) <= 70 for m in marks)
    assert all(a["end"] == b["start"] for a,b in zip(marks[1:], marks[2:]))
    assert d.annotation(["P04", *note[1:]], 181)[0]["label"] == "带音高气声"


def test_wave_check_rejects_offset_and_sign_inverted_copies():
    rng = np.random.default_rng(2026)
    query = rng.normal(size=d.p0.SR * 2)
    duplicate = np.r_[rng.normal(size=143), -2 * query + 1.]
    other = rng.normal(size=len(duplicate))
    assert d.nearest(query, {"other": other})["peak"] < .2
    with pytest.raises(ValueError, match="重复波形"):
        d.nearest(query, {"other": other, "copy": duplicate})


def examples(monkeypatch):
    # Clips 1, 2, 3 share the first clip's title, BV page group and hash respectively.
    keys = [("song", 1, 1), ("【LIVE】Song · 现场", 2, 2), ("third", 1, 3),
            ("fourth", 4, 1), ("fifth", 5, 5), ("sixth", 6, 6)]
    rows, clips = {}, {}
    rng = np.random.default_rng(2026)
    for i, (title, bv, h) in enumerate(keys):
        path = Path(f"clip{i}.npz")
        rows[path] = dict(title=title, song_source=f"BV{bv:010d}?p={i}", source_sha256=f"{h:064x}")
        hz = np.full(9, 195., dtype="f")
        hz[0] = 0.
        phone = rng.normal(size=(len(hz), 16)).astype("f")
        clips[path] = np.ones(len(hz)*400, dtype="f"), hz, phone
    monkeypatch.setattr(d.articulation, "boundaries", lambda x, hz: (np.ones_like(hz), []))
    return d._layout(list(rows), rows, clips)


def test_retrieval_masks_before_topk_and_matches_the_weighted_average(monkeypatch):
    bank, strength, spans, owner, ok = examples(monkeypatch)
    assert ok[0].tolist() == [False, False, False, False, True, True]
    assert np.array_equal(ok, ok.T)
    assert bank.shape == (30, 16)
    assert spans[Path("clip0.npz")] == slice(0, 5)
    np.testing.assert_allclose(strength[:5], [d.RATE*.28] + [d.RATE]*4)
    ids = d._neighbors(bank, owner, ok)
    assert ids.shape == (len(bank), 8)
    dist = np.square(bank[:,None,:]-bank[None,:,:]).sum(-1)
    dist[~ok[owner[:,None], owner[None,:]]] = np.inf
    expected = np.argsort(dist, axis=1)[:,:8]
    np.testing.assert_array_equal(ids, expected)
    w = np.take_along_axis(dist, expected, axis=1)**-2
    result = np.einsum("nk,nkd->nd", w/w.sum(1, keepdims=True), bank[expected])
    np.testing.assert_allclose(bank+d._match(bank, ids, owner, ok), result, atol=1e-6)
    for invalid in (0, ids[0,1], -1, len(bank)):
        bad = ids.copy()
        bad[0,0] = invalid
        with pytest.raises(ValueError, match="同源邻居"):
            d._match(bank, bad, owner, ok)
    with pytest.raises(ValueError, match="检索库不足"):
        d._neighbors(bank, owner, np.zeros_like(ok))


def test_augmentation_restarts_cleanly_keeps_padding_and_supervision():
    paths = [Path("a.npz"), Path("b.npz")]
    delta = {p:torch.arange(1, k+1).float()[:,None] for p,k in zip(paths, (3,2))}
    source = SimpleNamespace(delta=delta)
    lengths = torch.tensor([5,3])
    phone = torch.zeros(2,5,1)
    sentinel = torch.ones(1)
    batch = d.pt.Batch(sentinel, sentinel, phone, sentinel, lengths, sentinel, sentinel,
                       sentinel, sentinel, sentinel)
    rng = torch.random.get_rng_state()
    step = next(i for i in range(200) if d._bypass(paths[0].name,i) and not d._bypass(paths[1].name,i))
    a = d.augment(batch, paths, source, step)
    b = d.augment(batch, paths, source, step+1)
    c = d.augment(batch, paths, source, step)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert a.phone[:,:,0].tolist() == [[0]*5, [1,1,2,0,0]]
    assert torch.equal(a.phone, c.phone) and not torch.any(batch.phone)
    for out in a,b,c:
        assert out.marks is batch.marks and out.wave is batch.wave and out.cues is batch.cues
        assert out.lengths is lengths
    with pytest.raises(ValueError, match="批次无效"):
        d.augment(batch, paths, source, -1)
    with pytest.raises(ValueError, match="批次无效"):
        d.augment(batch, paths[:1], source, 2)
