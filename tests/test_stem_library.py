"""Read-only replay of frozen historical stems, independent of model weights."""
import hashlib
import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from assets import BS, MEL, KARA, digest
from cover import audio, stem_library as lib, separate


@pytest.fixture
def example(monkeypatch, tmp_path):
    source = tmp_path/"sample.wav"
    x = np.random.default_rng(15).normal(size=(6*44100+153, 2)).astype("f")/10
    sf.write(source, x, 44100, subtype="FLOAT")
    monkeypatch.setattr(lib, "HOME", tmp_path/"分轨库")
    for name, size in ((BS,35280), (MEL,48510), (KARA,35280)):
        monkeypatch.setitem(lib.SIZES, name, size)
    return source, x


def archive(path, x):
    """Write a synthetic archive in the old signed-block format."""
    folder = lib.HOME / digest(path) / lib.recipe()
    folder.mkdir(parents=True)
    refs = []
    for name in (BS, MEL):
        size = lib.SIZES[name]
        starts = iter(separate.grid(len(x), size, 4))

        def predict(chunk):
            # This depends on the exact original context and window grid.
            out = np.roll(chunk, 397, axis=0) * np.float32(.7 if name == BS else .4)
            raw = out.astype("<f4", copy=False).tobytes()
            target = folder / f"{lib.NAMES[name]}-{next(starts)}.blk"
            target.write_bytes(hashlib.sha256(raw).digest() + raw)
            return out

        refs.append(separate.overlap_add(x, size, 4, predict, lambda *_: None))
    return folder, .5*(refs[0]+refs[1])


def get(path, start=0, duration=None, lead=False):
    return lib.extract(path, start, duration, lead, "cpu", lambda *_: None, cache_only=True)


def test_archived_cache_missing_stays_missing(example):
    path, _ = example
    assert not hasattr(separate, "load") and not hasattr(separate, "separate")
    with pytest.raises(FileNotFoundError):
        get(path, 1, 2)
    with pytest.raises(ValueError):
        lib.extract(path, 0, None, False, "cpu", lambda *_:None, cache_only=False)
    assert not lib.HOME.exists()


def test_archive_preserves_sample_grid_and_does_not_compact(example):
    path, x = example
    folder, ref = archive(path, x)
    before = {p.name: digest(p) for p in folder.iterdir()}
    preview = get(path, 1.03, 2.22)
    assert preview[3]["hit"] and not preview[3]["computed"]
    lo = round(1.03*44100)
    np.testing.assert_array_equal(ref[lo:lo+len(preview[1])], preview[1])
    whole = get(path)
    np.testing.assert_array_equal(whole[1], ref)
    assert whole[3]["reused"] == len(before)
    assert {p.name: digest(p) for p in folder.iterdir()} == before


def test_archive_damaged_block_never_overwritten(example):
    path, x = example
    folder, _ = archive(path, x)
    damaged = next(folder.glob("*.blk"))
    damaged.write_bytes(b"bad")
    with pytest.raises(FileNotFoundError):
        get(path)
    assert damaged.read_bytes() == b"bad"


def test_full_track_hash_and_optional_lead(example):
    path, x = example
    folder = lib.HOME / digest(path) / lib.recipe()
    folder.mkdir(parents=True)
    vox = x * .5
    lib.commit(folder, digest(path), vox, masks=[[0, .3]])
    renamed = path.with_name("another.wav")
    shutil.copyfile(path, renamed)
    first = get(renamed)
    assert first[3]["full_hit"] and first[3]["masks"] == [[0, .3]]
    first[1][:] = 0
    np.testing.assert_array_equal(get(renamed)[1], vox)
    with pytest.raises(FileNotFoundError):
        get(renamed, lead=True)
    vkey = hashlib.sha256(vox).hexdigest()
    lead_folder = folder / (lib.recipe((KARA,)) + "-" + vkey[:20])
    lead_folder.mkdir()
    lib.commit(lead_folder, vkey, vox*.8)
    np.testing.assert_array_equal(get(renamed, 2, 1, lead=True)[2], (vox*.8)[88200:132300])
    info = json.loads((folder/"记录.json").read_text("utf8"))
    info["sha256"] = "wrong"
    (folder/"记录.json").write_text(json.dumps(info), "utf8")
    with pytest.raises(FileNotFoundError):
        get(path)
