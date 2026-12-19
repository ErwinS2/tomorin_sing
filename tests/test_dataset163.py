"""Small synthetic inputs exercise new corpus checks without touching live training."""
import json

import numpy as np
import pytest

from assets import digest
from train import index_features
from training import dataset163 as ds


def _save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
    return digest(path)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    material = tmp_path / "训练素材"
    raw = material / ds.RAW
    raw.mkdir(parents=True)
    work = tmp_path / "记录"
    work.mkdir()
    for name, folder in dict(ROOT=tmp_path, MATERIALS=material, DEST=work,
                             OUT=work, PLAN=work / "首试10段.json").items():
        monkeypatch.setattr(ds, name, folder)
    bv = "BV1000000000"
    stem = tmp_path / "分轨.wav"
    original = raw / (bv + ".m4a")
    stem.write_bytes(b"track")
    original.write_bytes(b"source")
    cuts, audited = [], []
    for i in range(10):
        wav = material / f"片段{i}.wav"
        wav.write_bytes(bytes([i]))
        row = dict(title="测试录音", file=wav.name, bvid=bv, sha256=digest(wav),
                   offset_s=i*3, source_end_s=i*3+2, seconds=2, url="/" + bv,
                   source_sha256=digest(original), stem_file=stem.name, stem_sha256=digest(stem))
        cuts.append(row)
        audited.append(dict(row, group=ds.FIRST, overlap_s=0, review="单人",
                            raw_metrics={"reject":[]}, normalized={"reject":[]}, c5=.2, e5=0, f5=0))
    report = work / "预审.json"

    def publish():
        sha = _save(report, dict(inputs={}, clips=audited))
        plan = dict(new_clips=cuts, audit_path=report.relative_to(tmp_path).as_posix(),
                    audit_sha256=sha)
        monkeypatch.setattr(ds, "FROZEN", _save(ds.PLAN, plan))
    publish()
    return cuts, audited, publish


def test_selection_and_relative_extraction_paths(frozen):
    items = ds.selection()
    assert len(items) == 10
    assert all(q["origin"] == "真人歌曲分轨" and q["split"] == "train" for q in items)
    for a, b in zip(items, ds.stage_plan(items), strict=True):
        assert a["regions"] == [[0,2]]
        assert (ds.OUT / b["file"]).resolve() == ds.MATERIALS / a["file"]
    (ds.MATERIALS / items[0]["file"]).write_bytes(b"swapped")
    with pytest.raises(ValueError, match="摘要"):
        ds.selection()


@pytest.mark.parametrize("change", [dict(group="待核"), dict(normalized={"reject":["合唱"]}),
                                    dict(overlap_s=.01), dict(sha256="a"*64), dict(seconds=2.1)])
def test_selected_record_must_still_match_approved_source(frozen, change):
    _, audited, publish = frozen
    audited[0].update(change)
    publish()
    with pytest.raises(ValueError):
        ds.selection()


def test_readonly_plan_and_path_safety(frozen):
    with pytest.raises(FileExistsError):
        ds.write(ds.PLAN, [])
    with pytest.raises(ValueError, match="路径"):
        ds.checked(ds.DEST, ds.PLAN, ds.FROZEN)
    ds.PLAN.write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="摘要"):
        ds.selection()


def test_index_is_exact_and_uses_only_training_vectors(tmp_path):
    train = tmp_path / "train"
    holdout = tmp_path / "holdout"
    train.mkdir()
    holdout.mkdir()
    x = np.arange(17*768, dtype="f").reshape(-1,768)
    np.savez(train / "a.npz", phone=x)
    np.savez(holdout / "x.npz", phone=-x)
    index_features(tmp_path, tmp_path)
    path = tmp_path / "voice.index"
    assert ds.verify_index(tmp_path, path) == 9
    np.savez(train / "a.npz", phone=-x)
    with pytest.raises(ValueError, match="不一致"):
        ds.verify_index(tmp_path, path)
    np.savez(train / "a.npz", phone=x[:-2])
    with pytest.raises(ValueError, match="多出"):
        ds.verify_index(tmp_path, path)
