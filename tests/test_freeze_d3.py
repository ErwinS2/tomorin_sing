"""Tiny offline archive fixtures. No rendering, assets or live project data required."""
import hashlib
import json

import pytest

from training import freeze_d3 as d3


@pytest.fixture
def archive(tmp_path, monkeypatch):
    source, folder = tmp_path / "source", tmp_path / "reference"
    source.mkdir()
    files = {}

    def add(name, value):
        p = source / str(len(files))
        p.write_bytes(json.dumps(value).encode())
        files[name] = p
        return d3.sha(p)

    monkeypatch.setattr(d3, "CODE", ["cover/silk_ab.py"])
    adapter = add("推理/cover/silk_ab.py", "gaps")
    monkeypatch.setattr(d3, "CODE_SHA", hashlib.sha256(adapter.encode()).hexdigest())
    add("校验.py", "standalone")
    model = dict(weights=add("模型/voice.pth", "weights"), index=add("模型/voice.index", "index"),
                 config_sha=add("记录/训练配置.json", "joint"))
    done = add("记录/训练完成.json", model)
    monkeypatch.setattr(d3, "ACCEPT_SHA", add("记录/权重验收.json", dict(done_sha=done)))
    settings = dict(silk=model, adapter=adapter, modes={"C": "gaps"}, gap_db=6, step=5, rate=.52, room=.08)
    audit = []
    for i, title in enumerate(d3.TITLES):
        checks = {key: dict(sha256=add(d3.track(i, key), [i, key])) for key in ("C_dry", "C_mix")}
        row = dict(artist="artist", title=title, source="source", start=i, duration=16, margin=4,
                   settings=settings, stems={}, chain={}, cuts=[], plan={}, guide_stats={}, target_lufs=-16,
                   gain_db={"C_mix": 1, "C_dry": 2}, checks=dict(files=checks))
        audit.append(dict(title=title, start=i, metrics_sha256=add(f"记录/{i}_metrics.json", row)))
    monkeypatch.setattr(d3, "AUDIT_SHA", add("记录/长音复核.json", dict(songs=audit)))
    config = dict(recipe=d3.recipe(d3.identity(files)), dependencies=dict(models=dict.fromkeys(d3.BASE_MODELS)))
    monkeypatch.setattr(d3, "collect", lambda: (files, config))
    digest = d3.freeze(folder)
    monkeypatch.setattr(d3, "collect", lambda: pytest.fail("已有基准不应重新读取工作目录"))
    return files, folder, digest


def test_independent_archive_and_idempotence(archive):
    files, folder, digest = archive
    for name, path in files.items():
        assert not (folder / name).samefile(path)
        path.write_bytes(b"later experiment")
    assert d3.check(folder) == d3.freeze(folder) == digest
    recipe = d3.read(folder / "推理配置.json")["recipe"]
    assert (recipe["decoder"], recipe["arm"], recipe["variant"]) == ("joint", "C", "gaps")
    assert all(set(song["tracks"]) == {"C_dry", "C_mix"} for song in recipe["songs"])


@pytest.mark.parametrize("name", ["模型/voice.pth", "模型/voice.index", "推理/cover/silk_ab.py",
                                  "记录/1_metrics.json", d3.track(0, "C_dry"), d3.track(3, "C_mix")])
def test_original_d3_is_pinned_even_if_manifest_rebuilt(archive, name):
    _, folder, _ = archive
    (folder / name).write_bytes(b"other variant")
    with pytest.raises(ValueError, match="SHA256"):
        d3.freeze(folder)
    (folder / d3.SUMS).write_bytes(d3.manifest(d3.inventory(folder)))
    with pytest.raises(ValueError):
        d3.check(folder)


def test_incomplete_archive_is_never_overwritten(tmp_path):
    note = tmp_path / "已有记录"
    note.write_bytes(b"keep")
    with pytest.raises(ValueError, match="拒绝覆盖"):
        d3.freeze(tmp_path)
    assert note.read_bytes() == b"keep"
