"""CPU-only checks for the new evaluation split and sample-level backing sync."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from training import compare163 as c


def test_new_dev_song_keeps_previous_stems_for_selection_render_and_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(c.models5, "WORK", tmp_path)
    monkeypatch.setattr(c, "WORK", tmp_path)
    monkeypatch.setattr(c, "OUT", tmp_path / "out")
    monkeypatch.setattr(c.m, "WINDOW", 1)
    vox, bed = np.random.default_rng(4).normal(0, .02, (2, c.m.SR, 2)).astype("f")
    pcm = c.fingerprints(vox, bed)
    title = "可惜没如果"
    titles = ["安静", "搁浅", title, *[f"曲{i}" for i in range(39)], "茜"]
    catalog = [dict(title=t, artist="林俊杰", start=93, source=str(i), file=f"{t}.m4a",
                    collection="开发" if t in ("安静", "搁浅", "茜") else "慢情歌对照")
               for i, t in enumerate(titles)]
    original = deepcopy(catalog)
    refs = [dict(r, duration=c.m.LENGTH, pitch=5, rate=c.m.RATE, room=.08,
                 guide={"pitch_plan": c.PLAN}, pcm_sha256=pcm, praat={"solo": {}})
            for r in catalog]
    c.atomic(tmp_path / "实测.json", refs)
    monkeypatch.setattr(c.models5, "catalog", lambda: iter(catalog))
    pairs = list(c.tracks())
    assert [r for r, _ in pairs] == [dict(r, collection="开发") if r["title"] == title else r
                                    for r in original]
    assert catalog == original and [ref for _, ref in pairs] == refs
    record, ref = pairs[2]

    lookups = []

    def sources(row):
        if row["title"] == title:
            assert row == refs[2] and row["collection"] == "慢情歌对照"
            lookups.append(row["start"])
        return vox, bed

    def convert(guide, backing, step, **kwargs):
        assert guide is vox and backing is bed and step == 5
        return [bed] * len(c.KEYS), ref["praat"], ref["guide"]

    monkeypatch.setattr(c.models5, "sources", sources)
    monkeypatch.setattr(c.m, "yield_to_studio", lambda: None)
    monkeypatch.setattr(c.thermal, "pause_if_hot", lambda block: None)
    monkeypatch.setattr(c.m, "match_loudness", lambda _: -14.)
    monkeypatch.setattr(c, "verify", lambda *_: dict(spread_lu=0., peak_dbtp=-2.))
    assert [r["title"] for r, _, _ in c.sel.reference()] == ["安静", "搁浅", title, "茜"]
    args = (record, ref, {}, {}, None, "selection")
    rendered = c.process(SimpleNamespace(convert=convert), *args, audit=False)
    assert rendered["collection"] == "开发" and rendered["pcm_sha256"] == pcm
    assert c.process(None, *args, audit=True) == rendered
    assert lookups == [93, 93, 93]
    assert c.read(tmp_path / "实测.json") == refs


@pytest.mark.parametrize("late", [None, *c.KEYS])
def test_pure_backing_resolves_reflections_but_rejects_one_sample_lag(tmp_path, monkeypatch, late):
    rng = np.random.default_rng(163)
    bed, shifted = rng.normal(0, .02, (2, 12000, 2)).astype("f")
    core = slice(300, -300)
    monkeypatch.setattr(c.m, "CORE", core)
    calls = []

    def shift(x, semitones):
        assert x is bed
        calls.append(semitones)
        return shifted

    monkeypatch.setattr(c.audio, "shift_stereo", shift)
    pure = shifted[core]
    # Opposite side reflections weaken inter-mix correlation. Each mix still
    # has a strong, unambiguous peak against the shared room-free backing.
    reflection = rng.normal(0, .024, pure.shape).astype("f")
    for key in c.KEYS:
        wave = pure + (reflection if key == "solo" else -reflection)
        if key == late:
            wave = np.roll(wave, 1, axis=0)
        c.audio.save(tmp_path / f"{key}.wav", wave)

    if late is None:
        result = c.check_sync(tmp_path, bed)
        assert result["alignment_ref"] == "shifted_bed"
        assert set(result["alignment"]) == set(c.KEYS)
        assert all(x["lag_samples"] == 0 and x["side_correlation"] > .5
                   for x in result["alignment"].values())
    else:
        with pytest.raises(ValueError, match="延迟 1 采样"):
            c.check_sync(tmp_path, bed)
    assert calls == [5]
