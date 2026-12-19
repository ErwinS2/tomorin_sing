import json
import re

import numpy as np
import soundfile as sf

from cover import audio
from training import body_listen as player


def test_room_preview_preserves_8_percent_and_matches_other_settings(tmp_path):
    paths = {}
    rng = np.random.default_rng(8)
    for i, key in enumerate(player.LABELS):
        whole = rng.normal(0, .06, (audio.SR, 2)).astype("float32")
        whole *= audio.gain(-19 - audio.loudness(whole))
        wet = rng.normal(0, .01 * (i+1), whole.shape).astype("float32")
        wet[4000] = .4
        for stem, wave in (("mix", whole), ("room", wet)):
            name = key + "_" + stem
            paths[name] = tmp_path / (name + ".wav")
            sf.write(paths[name], wave, audio.SR, subtype="PCM_24")
    table = player.room_table(paths)
    levels = []
    for key in player.LABELS:
        assert len(table[key]) == 31
        assert table[key][8] == 1
        m, w = [sf.read(paths[key + stem], dtype="float32")[0] for stem in ("_mix", "_room")]
        variants = [(m + w * (p / 8 - 1)) * gain for p, gain in enumerate(table[key])]
        assert np.array_equal(variants[8], m)
        assert all(audio.true_peak(x) < -1 for x in variants)
        levels.append([audio.loudness(x) for x in variants])
    assert np.ptp(levels, axis=0).max() < .025


def test_offline_pack_has_only_the_allowlisted_media(tmp_path, monkeypatch):
    monkeypatch.setattr(player, "SITE", tmp_path)
    monkeypatch.setattr(player, "OUT", tmp_path / "offline.html")
    monkeypatch.setattr(player, "song", lambda i: {"title": f"曲目 {i}</script>"})
    for mime, path in player.routes().values():
        if mime == "audio/wav":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"RIFF")
    (tmp_path / "extra.wav").write_bytes(b"secret")
    player.pack()
    page = player.OUT.read_text("utf8")
    data = re.search(r'id="manifest">(.+?)</script>', page, re.S).group(1)
    assert json.loads(data)["songs"] == [player.song(i) for i in range(4)]
    assert 'src="./' not in page and 'href="./' not in page
    assert page.count('id="audio/') == 52
    assert "extra.wav" not in page
