"""Build small isolated receipts, with no real source song, GPU or model."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from training import score_arms07 as batch, sources07 as source


def test_frozen_rules_are_specific_to_their_edition(tmp_path, monkeypatch):
    public, digest = batch.score._rule_file(tmp_path)
    public.parent.mkdir()
    original = (Path(__file__).resolve().parents[1] / "docs" / "scoring-07.md").read_bytes()
    public.write_bytes(original)
    monkeypatch.setattr(batch.score, "RULES", public)
    monkeypatch.setattr(batch, "RULE_DIGEST", digest)
    assert batch._engine()["rules"] == sha256(original).hexdigest()
    public.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="评分规则与冻结版本不一致"):
        batch._engine()

    # Even an exact copy of the public rules cannot replace the original archive.
    archive = tmp_path / "训练记录" / "架构07" / "评分标准.md"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(original)
    selected, digest = batch.score._rule_file(tmp_path)
    assert selected == archive
    monkeypatch.setattr(batch.score, "RULES", selected)
    monkeypatch.setattr(batch, "RULE_DIGEST", digest)
    with pytest.raises(ValueError, match="评分规则与冻结版本不一致"):
        batch._engine()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    from training import ablate07
    monkeypatch.setattr(ablate07, "ARMS", ("E", "guide"))
    monkeypatch.setattr(source, "BASE", tmp_path)
    monkeypatch.setattr(source, "freeze", lambda: None)
    source.write(tmp_path/"基准.json", dict(test=True))
    arrays = {}
    def inputs(i):
        f = tmp_path/str(i)/"source.json"
        return arrays[i], source.read(f), source.digest(f)
    monkeypatch.setattr(batch, "_inputs", inputs)

    def install(i, f=False):
        directory = tmp_path/str(i)
        dry = directory/"dry"
        dry.mkdir(exist_ok=True, parents=True)
        t = np.arange(44100)/44100
        g = (.12*np.sin(2*np.pi*(200+i*20)*t)).astype("f")
        arrays[i] = dict(guide=np.column_stack((g, g)), hz=np.full(100, 200+i*20))
        plan = dict(voice_semitones=7, rvc_semitones=7, vocal_post_semitones=0, backing_semitones=7)
        src = directory/"source.json"
        source.write(src, dict(plan=plan, n=len(g), files={}, source="tiny"))
        if not f:
            y = (.1*np.sin(2*np.pi*(200+i*20)*t*2**(7/12))).astype("f")
            path = dry/"E.npy"
            np.save(path, y)
            record = dict(input=source.digest(src), frames=len(y), pcm=sha256(y).hexdigest(),
                          sha256=source.digest(path), seed=2026, device="cpu", plan=plan)
            source.write(dry/"E.json", record)
            source.write(dry/"guide.json", dict(record, identity="E"))
        else:
            y = .9*np.load(dry/"E.npy", allow_pickle=False)
            path = dry/"F.npy"
            np.save(path, y)
            record = source.read(dry/"E.json")
            record.update(pcm=sha256(y).hexdigest(), sha256=source.digest(path))
            source.write(dry/"F.json", record)
        return dry
    return install


def test_incremental_alias_and_recheck(studio, monkeypatch, tmp_path):
    fresh = batch.score.evaluate_prepared
    calls = []
    def count(*args):
        calls.append(1)
        return fresh(*args)
    monkeypatch.setattr(batch.score, "evaluate_prepared", count)
    assert not batch.run()["complete"]
    studio(0)
    first = batch.run()
    assert len(calls) == 1 and not first["overall"]
    assert first["songs"]["0"]["arms"]["guide"]["pair"]["delta"] == 0.
    assert batch.run() == first and len(calls) == 1
    with pytest.raises(ValueError, match="未齐全"):
        batch.run(complete=True)
    assert source.read(tmp_path/"配对评分.json") == first
    studio(0, f=True)
    studio(1)
    partial = batch.run()
    assert len(calls) == 3 and "guide" in partial["overall"] and "F" not in partial["overall"]
    studio(1, f=True)
    full = batch.run(complete=True)
    assert full["complete"] and not full["overall"]["F"]["passed"] and len(calls) == 4
    assert batch.run(recheck=True) == full and len(calls) == 8
    assert "未触发" in (tmp_path/"消融与候选验收.md").read_text("utf8")
    assert "未通过" in batch.markdown(full)


@pytest.mark.parametrize("change", ["seed", "input", "alias", "pcm", "file", "device", "plan"])
def test_recheck_source_even_with_cached_metrics(studio, change):
    dry = studio(0)
    studio(0, f=True)
    batch.run()
    path = dry/("guide.json" if change == "alias" else "F.json")
    data = source.read(path)
    if change in ("pcm", "input", "device", "seed"):
        data[change] = "modified"
    elif change == "alias":
        data["pcm"] = "modified"
    elif change == "file":
        (dry/"F.npy").write_bytes(b"corrupted")
    else:
        data["plan"]["backing_semitones"] = -5
    source.write(path, data)
    with pytest.raises(ValueError):
        batch.run()
