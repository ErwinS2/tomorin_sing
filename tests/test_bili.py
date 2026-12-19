"""Offline checks only. No Bilibili requests or external downloads."""
import hashlib
import json
from unittest.mock import MagicMock

import pytest
import requests

from training import bilibili as bili


BV = "BV1pYJ7zpEuy"
PAGE = f"https://www.bilibili.com/video/{BV}/?p=4"
PRIMARY = "https://mirror.bilivideo.com/a.m4s?token=secret"
BACKUP = "https://mirror.bilivideo.cn/a.m4s?token=secret"


def response(status=200, payload=None, body=b"candidate", location=None):
    mock = MagicMock()
    mock.__enter__.return_value = mock
    mock.status_code = status
    mock.is_redirect = location is not None
    mock.headers = {"Location": location} if location else {}
    mock.json.return_value = {"code": 0, "data": payload}
    mock.iter_content.return_value = [body]
    return mock


def api():
    view = response(payload={
        "title": "春日影", "owner": {"name": "作者"}, "bvid": BV,
        "pages": [{"page": 1, "cid": 123, "part": "原曲", "duration": 99},
                  {"page": 4, "cid": 456, "part": "人声", "duration": 100}],
    })
    player = response(payload={"dash": {"audio": [
        {"codecs": "flac", "bandwidth": 500000, "baseUrl": "https://bad.invalid"},
        {"codecs": "mp4a.40.2", "bandwidth": 72000, "baseUrl": "https://mirror.bilivideo.com/low"},
        {"codecs": "mp4a.40.2", "bandwidth": 192000, "baseUrl": PRIMARY, "backupUrl": [BACKUP]},
    ]}})
    return view, player


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(bili, "CANDIDATES", tmp_path)
    session = MagicMock()
    session.__enter__.return_value = session
    monkeypatch.setattr(bili.requests, "Session", lambda: session)
    probe = MagicMock()
    probe.return_value.stdout = b'{"streams":[{"codec_name":"aac","duration":"96.0"}]}'
    monkeypatch.setattr(bili.subprocess, "run", probe)
    return session, probe


@pytest.mark.parametrize("bad", [
    "https://example.com/" + BV, "https://www.bilibili.com.evil.invalid/video/" + BV,
    "file:///local", PAGE + "&url=https://evil.invalid", PAGE[:-1] + "0", "../" + BV,
    BV[:-1], BV + "/../x", "https://www.bilibili.com@evil.invalid/video/" + BV,
])
def test_reject_arbitrary_inputs(offline, bad):
    with pytest.raises(bili.ImportFailure):
        bili.import_video(bad)
    offline[0].get.assert_not_called()


def test_link_with_empty_query():
    assert bili.parse_video("https://www.bilibili.com/video/BV1A1QbY4EtP/?") == ("BV1A1QbY4EtP", 1)


def test_paste_urls(offline, monkeypatch):
    session, _ = offline
    session.get.side_effect = [*api(), response()]
    monkeypatch.setattr("builtins.input", lambda _: PAGE+" "+PAGE)
    assert bili.main([]) == 0
    assert session.get.call_count == 3


def test_import_and_skip_verified(offline):
    session, probe = offline
    session.get.side_effect = [*api(), response()]
    path, created = bili.import_video(PAGE)
    assert created and path.name == BV + "-P4.m4a" and path.read_bytes() == b"candidate"
    metadata = json.loads(path.with_suffix(".json").read_text("utf8"))
    assert metadata["url"] == PAGE and metadata["part"] == "人声"
    assert metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "secret" not in str(metadata)
    assert [call.args[0] for call in session.get.call_args_list] == [
        bili.API+"web-interface/view", bili.API+"player/playurl", PRIMARY]
    assert not session.trust_env
    assert session.get.call_args_list[1].kwargs["params"] == {"bvid": BV, "cid": 456, "fnval": 16}
    assert all(not call.kwargs["allow_redirects"] for call in session.get.call_args_list)
    assert probe.call_count == 1
    assert bili.import_video(PAGE) == (path, False)
    path.write_bytes(b"modified")
    with pytest.raises(bili.ImportFailure):
        bili.import_video(PAGE)
    assert session.get.call_count == 3 and path.read_bytes() == b"modified"


@pytest.mark.parametrize("location", [
    "http://mirror.bilivideo.com/b", "https://bilivideo.com.evil.invalid/file",
    "https://user@mirror.bilivideo.com/b", "//localhost/private", "https://127.0.0.1/file",
    "https://other.invalid\\@mirror.bilivideo.com/a",
])
def test_redirect_is_checked_before_fetch(offline, location):
    session, _ = offline
    session.get.side_effect = [*api(), response(302, location=location), response(body=b"secondary")]
    path, _ = bili.import_video(BV)
    assert path.name == BV+".m4a"
    assert path.read_bytes() == b"secondary"
    assert [call.args[0] for call in session.get.call_args_list[2:]] == [PRIMARY, BACKUP]


def test_failed_probe_and_backup_leave_no_files_or_secrets(tmp_path, offline, capsys):
    session, probe = offline
    probe.return_value.stdout = b'{"streams":[{"codec_name":"aac","duration":"95.9"}]}'
    session.get.side_effect = [*api(), response(), requests.ConnectionError(BACKUP)]
    assert bili.main([PAGE]) == 1
    captured = capsys.readouterr()
    assert "secret" not in captured.out + captured.err
    assert not list(tmp_path.iterdir())


def test_incomplete_or_unrelated_file_is_never_overwritten(tmp_path, offline):
    meta = tmp_path / (BV+".json")
    meta.write_text("{}", "utf8")
    with pytest.raises(bili.ImportFailure):
        bili.import_video(BV)
    assert meta.read_text("utf8") == "{}"
    offline[0].get.assert_not_called()


def test_publish_race_preserves_other_sidecar(tmp_path, offline, monkeypatch):
    session, _ = offline
    session.get.side_effect = [*api(), response()]
    publish = bili._publish

    def create_sidecar(source, destination):
        if destination.suffix == ".json":
            destination.write_text("other", "utf8")
        publish(source, destination)

    monkeypatch.setattr(bili, "_publish", create_sidecar)
    with pytest.raises(bili.ImportFailure):
        bili.import_video(BV)
    assert not (tmp_path / (BV + ".m4a")).exists()
    assert (tmp_path / (BV + ".json")).read_text("utf8") == "other"
