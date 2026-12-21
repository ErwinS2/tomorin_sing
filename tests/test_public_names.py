"""User-facing names, legacy project inputs and public documentation."""
from pathlib import Path
import re

import pytest

import ddsp_pack
import sing
import voicepack


@pytest.mark.parametrize("name, stored, label", [
    ("adaptive", "stage15", "常规版"),
    ("regular", "stage15", "常规版"),
    ("range", "stage21", "全音域增强版"),
    ("high", "stage20", "高音特化版"),
    ("airflow", "stage14", "基础气声"),
    ("articulation", "stage11", "咬字与声区"),
    ("resonance", "stage06", "咬字与共鸣"),
])
def test_descriptive_voice_matches_saved_preset(name, stored, label, tmp_path):
    source = tmp_path / "sample.wav"
    source.touch()
    new = sing.args_for([str(source), "--voice", name])
    saved = sing.args_for([str(source), "--voice", stored])
    assert vars(new) == vars(saved)
    assert sing.VOICE_LABELS[new.voice] == label
    assert (new.index_rate, new.backing_mode, new.mix_mode) == (.52, "parts", "ensemble")


def test_help_uses_features(capsys):
    with pytest.raises(SystemExit) as exit_info:
        sing.args_for(["--help"])
    assert exit_info.value.code == 0
    output = re.sub(r"\s+", "", capsys.readouterr().out)
    for text in ("全音域增强版", "常规版", "本色力度", "分声部移调"):
        assert text in output
    assert "stage15" not in output and "stage14" not in output


def test_public_docs_and_release_are_in_sync():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text("utf8")
    url, sha256 = ddsp_pack.SOURCES[ddsp_pack.SINGER]
    assert url in readme and sha256 in readme
    assert voicepack.URL in readme and voicepack.SHA256 in readme
    for filename in voicepack.ARCHIVE_NAMES.values():
        if filename.startswith("weights/"):
            assert filename in readme
    for file in ("README.md", "CHANGELOG.md", "完整分离安装.md", "docs/scoring-07.md"):
        raw = (root / file).read_text("utf8")
        assert not re.search(r"(?<![A-Za-z])[XWGKJ](?![A-Za-z0-9])|--voice stage\d+", raw)
        for link in re.findall(r"\]\(([^)]+)\)", raw):
            if not link.startswith(("https://", "http://", "#")):
                name, _, fragment = link.partition("#")
                dest = (root / file).parent / name
                assert dest.exists(), link
                if fragment:
                    heads = re.findall(r"^#{1,6}\s+(.+)$", dest.read_text("utf8"), re.M)
                    assert fragment in {h.lower().replace(" ", "-") for h in heads}, link
