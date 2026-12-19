"""Use synthetic feature bytes only. Do not mutate the project or historical arrays."""
import hashlib
import importlib.util
import json
import os

import pytest

from training import cleanup08 as c


def make_link(src, dst):
    try:
        os.link(src, dst)
    except (PermissionError, NotImplementedError) as exc:
        pytest.skip(f"test workspace cannot make hard links: {exc}")


@pytest.fixture
def history(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    runs = ("A/特征", "B/特征", "C/提取")
    monkeypatch.setattr(c, "DATASETS", runs)
    total = hashlib.sha256()
    paths = []
    for i, name in enumerate(runs):
        folder = root/"训练记录"/name
        (folder/"train").mkdir(parents=True)
        p = folder/"train"/f"clip{i}.npz"
        p.write_bytes(b"same-content")
        paths.append(p)
        audit = folder/"audit.json"
        audit.write_text(json.dumps([dict(split="train", fragments=[dict(clip=p.name)])]), "utf8")
        (folder/"READY").write_text(c.sha(audit), "ascii")
        signature = hashlib.sha256()
        signature.update(p.name.encode("utf8"))
        signature.update(bytes.fromhex(c.sha(p)))
        total.update(name.encode("utf8"))
        total.update(signature.digest())
    monkeypatch.setattr(c, "FROZEN", total.hexdigest())
    return root, paths


def test_idempotent_keep_all_paths_and_count_real_duplicates(history):
    root, (a, b, c1) = history
    c1.unlink()
    make_link(b, c1)
    expected = c.run(root)
    assert expected["copies"] == 1 and not a.samefile(b)
    assert expected["feature_bytes"] == len(a.read_bytes())
    assert not (root/"训练记录"/"工作室08").exists()
    stats = c.run(root, apply=True)
    assert stats["feature_bytes"] == expected["feature_bytes"]
    assert stats["replaced_paths"] == 1 and b.samefile(a) and b.samefile(c1)
    assert c1.read_bytes() == b"same-content"
    assert c.run(root, audit=True) == c.run(root, apply=True) == stats["verified"]
    assert c.run(root)["copies"] == 0


@pytest.mark.parametrize("changed", ("feature", "ready", "audit", "extra"))
def test_refuses_changed_dataset_before_mutating(history, changed):
    root, (p, b, c1) = history
    if changed == "feature":
        p.write_bytes(b"not-same-now")
    if changed == "ready":
        (p.parent.parent/"READY").write_bytes(b"stale")
    if changed == "audit":
        (p.parent.parent/"audit.json").write_bytes(b"[]")
    if changed == "extra":
        (p.parent/"unlisted.npz").write_bytes(b"new feature")
    with pytest.raises(ValueError):
        c.run(root, apply=True)
    assert not b.samefile(c1)


def test_uncatalogued_link_aborts(history):
    root, (a, b, c1) = history
    make_link(a, root/"foreign.npz")
    with pytest.raises(ValueError, match="范围外"):
        c.run(root, apply=True)
    assert not b.samefile(c1)


def test_recheck_rejects_changed_features(history):
    root, (a, _, _) = history
    if os.name == "nt":
        make_link(a, root/"trial")
        (root/"trial").unlink()
    c.run(root, apply=True)
    tmp = root/"other"
    tmp.write_bytes(b"changed")
    tmp.replace(a)
    with pytest.raises(ValueError, match="变更"):
        c.run(root, audit=True)


def test_no_replacement_if_link_fails(history, monkeypatch):
    root, paths = history
    def denied(*_):
        raise PermissionError
    monkeypatch.setattr(os, "link", denied)
    with pytest.raises(PermissionError):
        c.run(root, apply=True)
    assert all(p.read_bytes() == b"same-content" for p in paths)
    assert len({p.stat().st_ino for p in paths}) == 3


def test_only_reconstructible_cache_types(history):
    root, _ = history
    folder = root/"cover"/"__pycache__"
    folder.mkdir(parents=True)
    script = folder.parent/"api.py"
    script.write_text("pass\n", "utf8")
    generated = c.Path(importlib.util.cache_from_source(str(script)))
    generated.write_bytes(importlib.util.MAGIC_NUMBER+b"0"*30)
    src_missing = generated.with_name("missing."+generated.name.split(".", 1)[1])
    src_missing.write_bytes(generated.read_bytes())
    bogus = folder/"user.wav"
    bogus.write_bytes(b"user file")
    unrelated = root/"mv_penguin"/"__pycache__"
    unrelated.mkdir(parents=True)
    (unrelated.parent/"api.py").write_bytes(script.read_bytes())
    (unrelated/generated.name).write_bytes(generated.read_bytes())
    numba = root/c.NUMBA
    numba.mkdir(parents=True)
    cached_jit = numba/"symbol.py312.1.nbc"
    cached_jit.write_bytes(b"compiled")
    (numba/"unknown.nbc").write_bytes(b"other")
    assert set(c.caches(root)) == {generated, cached_jit}


def test_hardlink_bypass_symlink_is_rejected(history):
    root, paths = history
    q = root/"link"
    try:
        q.symlink_to(paths[0])
    except (NotImplementedError, PermissionError, OSError):
        # Windows non-privileged environments may prohibit symlink creation.
        with pytest.raises(ValueError):
            c.checked(root, root/".."/"other")
    else:
        with pytest.raises(ValueError):
            c.checked(root, q)
