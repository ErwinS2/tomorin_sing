"""Exercise the architecture comparison without CUDA or local recordings."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import arch_eval as a


def measurements(hit=85., c5=.5):
    return {scope: dict(source_threshold_hz=440 * 2 ** (-2/12) if scope == "target_c5" else 75.,
                        source_seconds=c5 if scope == "target_c5" else 1., detected_pct=95.,
                        within_50_cents_pct=hit) for scope in a.SCOPES}


def test_summary_separates_development_and_c5_and_preserves_pairs():
    rows = [dict(title=str(i), pitch=5, collection="开发" if i == 0 else "华语对照",
                 praat={k: measurements(i*10+j, .49 if i == 1 else .5) for j,k in enumerate(a.KEYS)},
                 speaker=dict.fromkeys(a.KEYS, .1*i), checks=dict(spread_lu=.00001, peak_dbtp=-2.))
            for i in range(3)]
    result = a.report(rows)
    score = result["groups"]["evaluation"]
    assert score["n"] == 2 and score["pitch"]["target_c5"]["n"] == 1
    assert score["pitch"]["all"]["means"]["A"] == 15
    assert score["pitch"]["all"]["pairs"]["D-A"]["ci"] == [3, 3]
    assert score["speaker"]["C"] == pytest.approx(.15)
    assert result["groups"]["development"]["pitch"]["all"]["means"]["A"] == 0
    assert "独立对照曲" in a.markdown(result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_model_mode_and_retrieval_index_guard(tmp_path, monkeypatch):
    home = tmp_path / "旧实验"
    home.mkdir()
    idx = home / "voice.index"
    idx.write_bytes(b"index")
    a.atomic(home / "训练配置.json", {"index": a.digest(idx)})
    monkeypatch.setattr(a.select163, "HOME", home)
    monkeypatch.setattr(a.select163, "INDEX", idx)
    for k, mode in a.MODES.items():
        (tmp_path/k).mkdir()
        torch.save({"conditioning": mode, "condition_version": a.conditioner.VERSION}
                   if k != "A" else {}, tmp_path/k/"voice.pth")
    paths, ids = a.bundle(tmp_path)
    assert all(index == idx for model,index in paths.values())
    assert [v["conditioning"] for v in ids.values()] == list(a.MODES.values())
    a.atomic(tmp_path / "训练配置.json", {"index": a.digest(idx), "arms": a.MODES})
    with pytest.raises(ValueError, match="尚未训练完成"):
        a.bundle(tmp_path)
    done = {k: dict(result=dict(weights=ids[k]["model"], mode=mode, windows="same", steps=164))
            for k, mode in a.MODES.items()}
    a.atomic(tmp_path / "训练完成.json", done)
    assert a.bundle(tmp_path)[1] == ids
    done["D"]["result"]["steps"] = 82
    a.atomic(tmp_path / "训练完成.json", done)
    with pytest.raises(ValueError, match="步数"):
        a.bundle(tmp_path)
    torch.save({"conditioning":"energy", "condition_version": a.conditioner.VERSION}, tmp_path/"B"/"voice.pth")
    with pytest.raises(ValueError, match="pitch"):
        a.bundle(tmp_path)
    idx.write_bytes(b"other")
    with pytest.raises(ValueError, match="索引"):
        a.bundle(tmp_path)


def test_render_resume_audit_and_detect_corruption(tmp_path, monkeypatch):
    track = dict(title="可惜没如果", artist="林俊杰", source="ab"*32, collection="开发", start=93, focus="起音")
    ref = dict(track, collection="慢情歌对照", guide={"pitch_plan": a.compare163.PLAN},
               pcm_sha256={}, praat={"solo": measurements()})
    ids = {k: dict(model=k, index="idx") for k in a.KEYS}
    rng = np.random.default_rng(163)
    wav = rng.normal(0, .02, (16*a.m.SR, 2)).astype("f")
    mono = rng.normal(0, .01, len(wav)).astype("f")
    monkeypatch.setattr(a.models5, "sources", lambda old: (wav, wav) if old is ref else None)
    monkeypatch.setattr(a, "fingerprints", lambda *args: {})
    monkeypatch.setattr(a.thermal, "pause_if_hot", lambda **kw: None)
    monkeypatch.setattr(a.m, "yield_to_studio", lambda: None)

    def convert(vox, bed, semitones, *, keys, dry_out, profiles, inference_out):
        assert vox is wav and bed is wav and semitones == 5 and keys == a.KEYS
        assert all(p == {"noise_scale":.66666, "phrasing":False, "synthesis_seed":2026}
                   for p in profiles.values())
        dry_out.update(dict.fromkeys(keys, mono))
        inference_out.update(profiles)
        return ([wav + i*mono[:, None] for i in range(4)],
                {k: measurements() for k in keys}, ref["guide"])

    params = (tmp_path, track, ref, ids, {})
    row = a.process(*params, SimpleNamespace(convert=convert), lambda y:.75, False)
    item, = a.listening_rows([row])
    assert item["title"] == track["title"] and len(item["versions"]) == 4
    assert all((tmp_path/v["file"]).is_file() and len(v["file"].split("/")[-1]) == 20
               for v in item["versions"])
    assert row["checks"]["spread_lu"] < .025 and row["checks"]["peak_dbtp"] < -1
    assert a.process(*params, None, None, False) == row
    assert a.process(*params, None, None, True) == row
    altered = deepcopy(ids)
    altered["A"]["model"] = "changed"
    with pytest.raises(ValueError, match="权重"):
        a.process(tmp_path, track, ref, altered, {}, None, None, False)
    (tmp_path / item["versions"][0]["file"]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="校验失败"):
        a.process(*params, None, None, False)
