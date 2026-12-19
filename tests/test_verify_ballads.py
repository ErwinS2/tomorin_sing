import json

import numpy as np
import pytest
import soundfile as sf

from training import verify_ballads as audit


def sample_row(c5, scores):
    data = {}
    for key, score in zip(audit.KEYS, scores):
        data[key] = {}
        for scope, (seconds, hz) in {
            "all": (1, 75), "upper_decile": (.1, 450), "target_c5": (c5, 440 * 2 ** (3 / 12))
        }.items():
            data[key][scope] = dict(source_seconds=seconds, source_threshold_hz=hz,
                                    detected_pct=100 if seconds else None,
                                    within_50_cents_pct=score if seconds else None)
    return dict(praat=data, pitch=0, start=0, artist="测试", title="同一首歌")


def test_song_level_pairs_and_c5_cutoff():
    rows = [sample_row(0, (45, 47, 40, 45)), sample_row(.49, (50, 49, 40, 49)),
            sample_row(.50, (60, 63, 61, 65)), sample_row(.91, (80, 84, 82, 87))]
    stats = audit.summarize(rows)
    assert stats["all"]["pairs"]["pure20", "selected"]["counts"] == (2, 1, 1)
    assert stats["upper_decile"]["n"] == 4
    high = stats["target_c5"]
    assert high["n"] == 2
    assert high["means"]["selected"] == 70
    assert high["pairs"]["pure20", "selected"]["mean"] == 6
    assert high["pairs"]["pure20", "selected"]["ci"] == [5, 7]
    assert high["pairs"]["pure20", "control"]["mean"] == 2.5
    assert audit.summarize(rows[:2])["target_c5"]["n"] == 0
    assert audit.summarize(rows[2:3])["target_c5"]["pairs"]["tuned", "selected"]["ci"] is None


def test_mismatched_denominators_and_invalid_percentages_fail():
    row = sample_row(.5, (50, 51, 52, 53))
    row["praat"]["control"]["target_c5"]["source_seconds"] = .49
    with pytest.raises(ValueError, match="源时长"):
        audit.summarize([row])
    row["praat"]["control"]["all"]["within_50_cents_pct"] = float("nan")
    with pytest.raises(ValueError, match="统计"):
        audit.summarize([row])


def test_empty_partial_writes_waiting_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit.sys, "argv", ["verify_ballads", "--partial"])
    audit.main()
    report = tmp_path / "训练记录" / audit.SET / "验收.md"
    assert "等待" in report.read_text(encoding="utf-8")


def test_partial_end_to_end_and_tampering(tmp_path, monkeypatch):
    # Short fixture exercises the real PCM, loudness and oversampled true-peak checks.
    monkeypatch.setattr(audit, "SECONDS", 1)
    for name in ("精训", "纯净微调"):
        folder = tmp_path / "训练记录" / name / "模型"
        folder.mkdir(parents=True)
        for file in ("best.pth", "voice.index"):
            (folder / file).write_bytes((name + file).encode())
    first = tmp_path / "训练记录" / "精训" / "模型"
    monkeypatch.setattr(audit, "BASELINE", (audit.digest(first / "best.pth"), audit.digest(first / "voice.index")))
    grid = audit.model_grid(tmp_path)
    assert grid["control"] == (grid["selected"][0], grid["pure20"][1])
    assert grid["tuned"] == (grid["pure20"][0], grid["selected"][1])
    inputs = tmp_path / "输入" / audit.SET
    outputs = tmp_path / "输出" / audit.SET / "song"
    inputs.mkdir(parents=True)
    outputs.mkdir(parents=True)
    src = inputs / "song.m4a"
    src.write_bytes(b"source")
    row = sample_row(0, (65, 64, 66, 67))
    item = dict(artist=row["artist"], title=row["title"], sha256=audit.digest(src), file=src.name, duration=5)
    (inputs / "曲目.json").write_text(json.dumps([item]), encoding="utf-8")
    row.update(source=item["sha256"], duration=1, models={}, hashes={}, target_lufs=-18)
    sr = audit.audio.SR
    for i, key in enumerate(audit.KEYS):
        y = np.sin(2 * np.pi * (280 + 30 * i) * np.arange(sr) / sr)
        wav = np.column_stack((y, y)).astype("float32")
        wav *= audit.audio.gain(-18 - audit.audio.loudness(wav))
        path = outputs / (key + ".wav")
        sf.write(path, wav, sr, subtype="PCM_24")
        row["hashes"][key] = audit.digest(path)
        model, index = grid[key]
        row["models"][key] = dict(model=model, index=index)
    (outputs / "对照.json").write_text(json.dumps(row), encoding="utf-8")
    report = audit.audit(tmp_path, partial=True)
    assert "1/20" in report and "不能证明音色" in report and "同一首歌" in report
    with pytest.raises(ValueError, match="数量"):
        audit.audit(tmp_path)
    row["models"]["control"]["index"] = grid["selected"][1]
    with pytest.raises(ValueError, match="权重或索引"):
        audit.check_song(outputs, row, grid)
    row["models"]["control"]["index"] = grid["control"][1]
    row["target_lufs"] -= 1
    with pytest.raises(ValueError, match="响度"):
        audit.check_song(outputs, row, grid)
    row["target_lufs"] += 1
    path = outputs / "selected.wav"
    sf.write(path, wav[:100], 48000, subtype="PCM_24")
    with pytest.raises(ValueError, match="SHA-256"):
        audit.check_song(outputs, row, grid)
    row["hashes"]["selected"] = audit.digest(path)
    with pytest.raises(ValueError, match="采样率"):
        audit.check_song(outputs, row, grid)
    wav[sr // 2] = .99
    sf.write(path, wav, sr, subtype="PCM_24")
    row["hashes"]["selected"] = audit.digest(path)
    row["target_lufs"] = audit.audio.loudness(wav)
    with pytest.raises(ValueError, match="峰值"):
        audit.check_song(outputs, row, grid)
