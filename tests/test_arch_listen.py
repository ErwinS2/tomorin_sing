import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from training.arch_listen import write_page


def quartet(folder, title="安静"):
    versions = []
    for i in range(4):
        name = f"原始 # {i}.wav"
        x = .03 * np.sin(np.arange(44100 * 4) * (.05 + i * .002))
        sf.write(folder / name, np.column_stack((x, x)), 44100, subtype="PCM_24")
        versions.append(dict(file=name, name=f"盲听模型{i}"))
    return dict(title=title, artist="歌手", start=48, versions=versions)


def read_songs(page):
    return json.loads(re.search(r'id="songs">(.*?)</script>', page).group(1))


def test_standalone_page_keys_escaping_and_incremental_votes(tmp_path):
    row = quartet(tmp_path, "</script>试验")
    path = write_page(tmp_path, [row], title="<盲听>")
    page = path.read_text("utf-8")
    assert "fetch(" not in page and 'src="/' not in page and 'href="/' not in page
    assert "data:audio" not in page and len(page) < 150000
    assert "&lt;盲听&gt;" in page and "</script>试验" not in page
    song, = read_songs(page)
    assert len(song["peaks"]) == 256 and song["seconds"] == 4
    assert all("%20%23%20" in track["src"] for track in song["tracks"].values())
    row["versions"].reverse()
    more = write_page(tmp_path, [dict(row, title="新曲"), row])
    assert read_songs(more.read_text("utf8"))[1]["id"] == song["id"]
    sf.write(tmp_path / row["versions"][0]["file"], np.zeros((44100 * 4, 2)), 44100)
    assert read_songs(write_page(tmp_path, [row]).read_text("utf8"))[0]["id"] != song["id"]


def test_reject_incomplete_or_misaligned_audio(tmp_path):
    row = quartet(tmp_path)
    first = write_page(tmp_path, [row])
    data = first.read_bytes()
    with pytest.raises(ValueError):
        write_page(tmp_path, [dict(row, versions=row["versions"][:3])])
    sf.write(tmp_path / row["versions"][0]["file"], np.zeros((44100 * 4 - 1, 2)), 44100)
    with pytest.raises(ValueError):
        write_page(tmp_path, [row])
    assert first.read_bytes() == data


@pytest.mark.skipif(not os.environ.get("ARCH_BROWSER"), reason="optional headless browser test")
def test_file_playback_controls_and_storage(tmp_path):
    row = quartet(tmp_path)
    path = write_page(tmp_path, [row, dict(row, title="第二首")])
    subprocess.run(["node", str(Path(__file__).with_name("arch_listen_browser.js")), path.as_uri()],
                   check=True, timeout=60)
