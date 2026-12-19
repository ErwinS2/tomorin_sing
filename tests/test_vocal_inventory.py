"""The provenance ledger must stay separate from any acoustic classifications."""
from collections import Counter

import pytest

from training import vocal_inventory as inv


def _sample(key, group, start=0., end=2., sha="wav"):
    return dict(id=key, group=group, source_sha256="recording", input_sha256=sha,
                start=start, end=end, duplicate_of="", song_source="")


def test_duplicate_detection_requires_same_bounds_and_input():
    trained = _sample("T001", "train")
    existing = _sample("S101", "selected")
    adjacent = _sample("S102", "selected", 2., 4., "next")
    inv._duplicates([trained, existing, adjacent])
    assert existing["duplicate_of"] == "T001"
    assert not adjacent["duplicate_of"]
    for suspect in [_sample("S103", "selected", 1., 3.),
                    _sample("S104", "selected", sha="other")]:
        with pytest.raises(ValueError, match="同源重叠"):
            inv._duplicates([trained, suspect])


def test_window_union_keeps_different_source_audio_separate():
    spans = [("x", 5, 51), ("x", 4, 16), ("x", 51, 58), ("y", 4, 58), ("x", 5, 51)]
    assert inv._coverage(spans) == (2, 1.08)


@pytest.mark.skipif(not inv.UNREVIEWED.is_file(), reason="requires the local vocal stems")
def test_windows_reproduce_stem_slices_and_cover_every_matching_source_interval():
    previous = inv._read(inv.OUTPUT)+inv._read(inv.HISTORY)+inv._read(inv.LEGACY)
    rows = inv.windows(previous, check=True)
    assert rows == inv._read(inv.UNREVIEWED)
    assert [r["id"] for r in rows] == [f"U{i:03}" for i in range(1, 41)]
    assert all(r["group"] == "pending" and not r["duplicate_of"] for r in rows)
    assert sum(len(r["prior_windows"]) for r in rows) == 42
    assert sum(r["end"]-r["start"] for r in rows) == pytest.approx(118.33)
    assert [(r["start"], r["end"]) for r in rows if len(r["prior_windows"]) > 1] == [
        (243.1, 245.1), (10.61, 13.76)]


@pytest.mark.skipif(not inv.LEGACY.is_file(), reason="requires the original stem clips")
def test_local_legacy_file_headers_hashes_and_automatic_windows():
    import soundfile as sf
    rows = inv._read(inv.LEGACY)
    assert [r["id"] for r in rows] == [f"R{i:03}" for i in range(1, 95)]
    for row in rows:
        path = inv.ROOT / row["path"]
        inv._check(path, row["sha256"])
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.subtype) == (44100, 2, "FLOAT")
        assert info.frames == round((row["end"]-row["start"])*44100)
        assert row["group"] == "pending" and row["prior_reasons"]
    all_rows = inv._read(inv.OUTPUT)+inv._read(inv.HISTORY)+rows
    assert inv.window_report(all_rows) == inv.WINDOWS.read_text(encoding="utf-8")


@pytest.mark.skipif(not inv.OUTPUT.is_file(), reason="requires the local audio collection")
def test_local_inventory_and_history_have_stable_order_and_disjoint_sources():
    rows = inv.build()
    prior = inv.history(rows)
    assert rows == inv._read(inv.OUTPUT)
    assert prior == inv._read(inv.HISTORY)
    assert [v["id"] for v in rows] == ([f"T{i:03}" for i in range(1, 164)]
        + [f"{prefix}{i:02}" for prefix, n in (("S1", 16), ("S2", 19), ("S3", 12),
                                                ("Q2", 4), ("Q3", 1)) for i in range(1, n+1)])
    assert [v["id"] for v in prior] == [f"H{i:03}" for i in range(1, 60)]
    assert all(v["group"] == "pending" and v["prior_reasons"] for v in prior)
    assert Counter(v["group"] for v in rows if v["duplicate_of"]) == {"selected": 10}
    assert not {v["input_file"] for v in rows} & {v["input_file"] for v in prior}
    assert all(v["start"] < v["end"] and v["note"] and "\\" not in v["path"] for v in rows+prior)
