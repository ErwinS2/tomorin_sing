import numpy as np
import pytest
import soundfile as sf

from training import retrieval_similarity as rs


def test_groups_match_and_bootstrap_by_song():
    rows = []
    for i, title in enumerate([str(j) for j in range(20)] +
                              [str(j) + " · 升八度" for j in range(7)] + ["茜"]):
        scores = {key: .2 + i * .01 + j * .001 for j, key in enumerate(rs.ARMS)}
        rows.append(dict(group=rs.classify(title), title=title, scores=scores))
    result = rs.summarize(rows)
    assert result["常规"]["pairs"]["smooth-base"]["ci"] == pytest.approx([.003, .003])
    assert result["升八度"]["pairs"]["smooth-adaptive"]["higher"] == 7
    assert result["茜"]["pairs"]["smooth-base"]["ci"] is None
    assert "173 条真人参考" in rs.markdown(rows, result)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="不同曲目"):
        rs.summarize(rows)


def test_dry_identity_and_format(tmp_path):
    folder = tmp_path / "演唱 - 歌名"
    folder.mkdir()
    paths = {k: folder / f"{k}.wav" for k in rs.ARMS}
    for i, path in enumerate(paths.values()):
        sf.write(path, np.full(44100 * 16, .01 * (i + 1), dtype="f"), 44100)
    row = dict(title="歌名", artist="演唱", duration=16, pitch=5, start=1,
               dry_hashes={k: rs.digest(p) for k, p in paths.items()})
    measured = rs.measure(folder, row, lambda y: float(y.mean()))
    assert measured["scores"]["pitch"] == pytest.approx(.02, abs=.00005)
    sf.write(paths["pitch"], np.ones(44100, dtype="f"), 44100)
    with pytest.raises(ValueError, match="原始记录"):
        rs.measure(folder, row, np.mean)
    row["dry_hashes"]["pitch"] = rs.digest(paths["pitch"])
    with pytest.raises(ValueError, match="单声道"):
        rs.measure(folder, row, np.mean)
