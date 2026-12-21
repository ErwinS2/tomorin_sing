"""Exercise the local browser API on a temporary library, without loading a model."""
import http.client
import io
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import quote
import wave

import numpy as np
import pytest

import assets
import gui
from cover import v1_infer
from sing import args_for
import webstudio as web


@pytest.fixture
def library(tmp_path, monkeypatch):
    import ddsp_pack
    monkeypatch.setattr(ddsp_pack, "HOME", tmp_path / "models/ddsp-v2")
    for module in (assets, gui, web, v1_infer):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    # plain() captures ROOT as its default when imported.
    monkeypatch.setattr(web.plain, "__defaults__", (tmp_path,))
    for key, name in dict(WEB="studio", INPUT="输入", OUTPUT="输出",
                          TRAIN="训练记录", CAND="训练素材/候选").items():
        path = tmp_path/name
        path.mkdir(parents=True)
        monkeypatch.setattr(web, key, path)
    (web.WEB/"index.html").write_text("<title>本地</title>", "utf8")
    yield tmp_path
    web.waveform.cache_clear()


@pytest.fixture
def server(library, monkeypatch):
    monkeypatch.setattr(web.Studio, "device", lambda self: None)
    with web.Studio(0) as instance:
        assert instance.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": .02},
                                  daemon=True)
        thread.start()
        try:
            yield instance
        finally:
            task = instance.worker.proc
            if task is not None:
                instance.worker.cancel()
                task.wait(timeout=5)
            instance.shutdown()
            thread.join(timeout=5)


def request(server, path, method="GET", *, body=None, headers=None):
    conn = http.client.HTTPConnection(*server.server_address, timeout=15)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        data = response.read()
        if data and response.getheader("Content-Type").startswith("application/json"):
            data = json.loads(data)
        return response.status, response.headers, data
    finally:
        conn.close()


def post(server, path, data, filename=None):
    headers = {"Origin": server.url, "X-Studio": "1"}
    if filename is None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    else:
        headers["X-Filename"] = quote(filename, safe="")
    return request(server, path, "POST", body=data, headers=headers)


def tone():
    # Two seconds with a silent first half and a steady second half.
    audio = io.BytesIO()
    with wave.open(audio, "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", ""))
        sine = np.sin(2*np.pi*460*np.arange(16000)/16000)
        handle.writeframes((np.r_[np.zeros(16000), sine]*24000).astype("<i2").tobytes())
    return audio.getvalue()


def test_archive_snapshot_and_byte_ranges(server, monkeypatch):
    from training import archive08

    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(archive08, "read_index", missing)
    assert request(server, "/api/archive")[2] == {"total": 0, "unique": 0, "groups": []}
    data = tone()
    file = web.ROOT / "历史试听.wav"
    file.write_bytes(data)
    key = "a" * 24
    track = dict(id=key, title="历史试听", seconds=2, bytes=len(data), source="输出/试听.wav")
    group = dict(id="test", title="试听", tracks=[dict(track, path="private", sha256="internal")])
    monkeypatch.setattr(archive08, "read_index", lambda: dict(total=1, unique=1, groups=[group]))

    def resolve(track_id):
        if track_id != key:
            raise FileNotFoundError
        return file

    monkeypatch.setattr(archive08, "resolve_track", resolve)
    assert request(server, "/api/archive")[2]["groups"] == [dict(group, tracks=[track])]
    for invalid in ("b"*24, "../" + key, key+".wav", "foo"):
        assert request(server, "/archive/play/"+invalid)[0] == 404
    code, headers, part = request(server, "/archive/play/"+key, headers={"Range": "bytes=0-3"})
    assert (code, part) == (206, b"RIFF")
    assert headers["Content-Range"] == f"bytes 0-3/{len(data)}"
    assert "Content-Disposition" not in headers
    code, headers, full = request(server, "/archive/download/"+key)
    assert (code, full) == (200, data)
    assert headers["Content-Disposition"].startswith("attachment;")


def test_alternate_library_revalidates_audio_and_changes_vote_tokens(server):
    slot = web.INPUT/"慢情歌对照"
    slot.mkdir()
    (slot/"新曲.wav").write_bytes(tone())
    directory = web.OUTPUT/"慢情歌对照"/"新曲"
    directory.mkdir(parents=True)
    keys = ["selected","control","tuned","pure20"]
    meta = dict(artist="歌手",title="新曲",focus="尾音",start=10,pitch=5,
                models={k:dict(label=k,model="original",index="index") for k in keys},hashes={})
    for key in keys:
        wavefile=directory/(key+".wav")
        wavefile.write_bytes(tone())
        meta["hashes"][key]=assets.digest(wavefile)
    note=directory/"对照.json"
    note.write_text(json.dumps(meta),"utf8")
    first,=request(server,"/api/duels")[2]["ballads"]
    assert len(request(server,"/api/library")[2]["songs"])==1
    assert request(server,"/audio/"+first["tracks"][0]["id"])[2]==tone()
    meta["models"]["selected"]["index"]="replacement"
    note.write_text(json.dumps(meta),"utf8")
    second,=request(server,"/api/duels")[2]["ballads"]
    assert first["tracks"][0]["id"]!=second["tracks"][0]["id"]
    (directory/"pure20.wav").write_bytes(b"bad")
    assert request(server,"/api/duels")[2]["ballads"]==[]


def test_post_shift_playlist_uses_four_verified_versions(server):
    directory = web.OUTPUT/"后移调对照"/"新曲"
    directory.mkdir(parents=True)
    info = dict(artist="歌手",title="新曲",focus="长音",start=12,pitch=12,models={},hashes={},plans={})
    for key, step in zip(("direct","split","fixed","post"),(12,5,9,0)):
        wav = directory/(key+".wav")
        wav.write_bytes(tone())
        info["hashes"][key] = assets.digest(wav)
        info["models"][key] = dict(label=key,model="pure20",index="same")
        info["plans"][key] = dict(rvc_semitones=step,vocal_post_semitones=12-step)
    (directory/"对照.json").write_text(json.dumps(info),"utf8")
    payload = request(server,"/api/duels")[2]
    row, = payload["post"]
    assert len(set(t["id"] for t in row["tracks"])) == 4
    track = row["tracks"][-1]
    assert track["detail"] == "模型 +0，后处理 +12 半音"
    assert request(server,"/audio/"+track["id"])[2] == tone()
    (directory/"post.wav").write_bytes(b"changed")
    assert request(server,"/api/duels")[2]["post"] == []


def test_retrieval_playlist_is_blind_until_quartet_reveal(server):
    expected = {}
    for n, pitch in enumerate((0, 12)):
        directory = web.OUTPUT/"检索优化对照"/f"歌手 - 新曲{n}"
        directory.mkdir(parents=True)
        info = dict(artist="歌手",title=f"新曲{n}",focus="换气",start=12,pitch=pitch,models={},hashes={})
        for k, arm in enumerate(("base","pitch","adaptive","smooth")):
            wav = directory/(arm+".wav")
            data = tone()[:-2] + bytes([n,k])
            wav.write_bytes(data)
            info["hashes"][arm] = assets.digest(wav)
            info["models"][arm] = dict(label="盲听"+arm,model="pure20",index="index")
            expected[data] = "盲听"+arm
        (directory/"对照.json").write_text(json.dumps(info),"utf8")
    payload = request(server,"/api/duels")[2]
    first, second = payload["retrieval"]
    assert [first["pitch"], second["pitch"]] == [0,12]
    assert "盲听" not in str(payload)
    assert all(set(t) == {"id"} for d in (first, second) for t in d["tracks"])
    ids = [t["id"] for t in first["tracks"]]
    assert ids == sorted(ids) and len(set(ids)) == 4
    assert request(server,"/api/duels")[2] == payload
    labels = {i:expected[request(server,"/audio/"+i)[2]] for i in ids}
    assert request(server,"/download/"+ids[0])[1]["Content-Disposition"].endswith(quote("试听.wav"))
    route = "/api/reveal-retrieval"
    assert post(server,route,{"ids":ids[::-1]})[2] == labels
    others = [t["id"] for t in second["tracks"]]
    assert len(post(server,route,{"ids":ids+others})[2]) == 8
    for bad in ([], ids[:3], ids[:2]+others[:2], ids+ids, ["invalid"]*4):
        assert post(server,route,{"ids":bad})[0] == 400
    (directory/"smooth.wav").write_bytes(b"changed")
    assert post(server,route,{"ids":others})[0] == 400
    assert request(server,"/api/duels")[2]["retrieval"] == [first]


def test_models5_main_list_is_blind_complete_and_direct_only(server):
    (web.OUTPUT/"后移调对照").mkdir()
    expected = {}
    for n in range(45):
        folder = web.OUTPUT/"模型对照升5"/f"歌手 - 新曲{n:02d}"
        folder.mkdir(parents=True)
        pitch = 12 if n==43 else 5
        post_shift = 3 if n==44 else 0
        plan = dict(voice_semitones=pitch, backing_semitones=pitch,
                    rvc_semitones=pitch-post_shift, vocal_post_semitones=post_shift)
        info = dict(artist="歌手",title=f"新曲{n:02d}",focus="听字头",start=12,pitch=pitch,
                    guide={"pitch_plan":plan},models={},hashes={})
        for k, arm in enumerate(("classic","selected","pure20","solo")):
            wav = folder/(arm+".wav")
            data = tone()[:-2]+bytes([n,k])
            wav.write_bytes(data)
            info["models"][arm] = dict(label="名称"+arm, model=arm,index="index")
            info["hashes"][arm] = assets.digest(wav)
            expected[data] = "名称"+arm
        (folder/"对照.json").write_text(json.dumps(info),"utf8")
    payload = request(server,"/api/duels")[2]
    assert set(payload)=={"models5"} and "名称" not in str(payload)
    rows = payload["models5"]
    assert len(rows)==43 and all(row["pitch"]==5 for row in rows)
    assert all(set(t)=={"id"} for row in rows for t in row["tracks"])
    ids = [t["id"] for row in rows for t in row["tracks"]]
    assert len(ids)==len(set(ids))==172
    route = "/api/reveal-models5"
    status,_,labels = post(server,route,{"ids":ids[::-1]})
    assert status==200 and set(labels)==set(ids)
    assert request(server,"/download/"+ids[0])[1]["Content-Disposition"].endswith(quote("试听.wav"))
    for i in ids[:4]:
        assert labels[i]==expected[request(server,"/audio/"+i)[2]]
    for invalid in [ids[1:5],ids[:4]*2,ids[:3]]:
        assert post(server,route,{"ids":invalid})[0]==400
    (web.OUTPUT/"模型对照升5"/"歌手 - 新曲00"/"solo.wav").write_bytes(b"bad")
    assert post(server,route,{"ids":ids})[0]==400
    assert len(request(server,"/api/duels")[2]["models5"])==42


def test_retrained_and_previous_votes_are_separate(server):
    for group,keys in [("模型对照升5",("classic","selected","pure20","solo")),
                       ("重训对照升5",("solo","tune","fresh","full"))]:
        folder=web.OUTPUT/group/"歌手 - 歌"
        folder.mkdir(parents=True)
        meta=dict(artist="歌手",title="歌",focus="",start=10,pitch=5,models={},hashes={},
                  guide=dict(pitch_plan=dict(voice_semitones=5,rvc_semitones=5,backing_semitones=5,
                                             vocal_post_semitones=0)))
        for k in keys:
            wav=folder/(k+".wav")
            wav.write_bytes(tone())
            meta["models"][k]=dict(model=k,index="demo",label="答案"+k)
            meta["hashes"][k]=assets.digest(wav)
        (folder/"对照.json").write_text(json.dumps(meta),"utf8")
    payload=request(server,"/api/duels")[2]
    assert set(payload)=={"models5","retrain5"} and "答案" not in str(payload)
    ids={key:[t["id"] for t in rows[0]["tracks"]] for key,rows in payload.items()}
    assert not set(ids["retrain5"]).intersection(ids["models5"])
    for group,other in (("retrain5","models5"),("models5","retrain5")):
        route="/api/reveal-"+group
        assert post(server,route,dict(ids=ids[other]))[0]==400
        result=post(server,route,dict(ids=ids[group]))[2]
        assert set(result)==set(ids[group])
        for token in ids[group]:
            assert request(server,"/download/"+token)[1]["Content-Disposition"].endswith(quote("试听.wav"))


def test_architecture_rounds_publish_only_complete_content_addressed_quartets(library):
    import hashlib
    from functools import partial

    (web.OUTPUT/"重训对照升5").mkdir()
    sha = lambda data: hashlib.sha256(data).hexdigest()
    source = sha(b"song")
    meta = dict(artist="歌手", title="歌", focus="听长音", start=10, pitch=5, duration=16,
                source=source, checks=dict(spread_lu=0., peak_dbtp=-1.), models={}, hashes={},
                guide=dict(pitch_plan=dict(voice_semitones=5, rvc_semitones=5,
                                           backing_semitones=5, vocal_post_semitones=0)))
    raw = {}
    for k in "ABCD":
        clip = bytearray(tone())
        clip[-1] = ord(k)
        raw[k] = bytes(clip)
        meta["hashes"][k] = sha(raw[k])
        meta["models"][k] = dict(model=sha(k.encode()),index=sha(b"index"),label="答案"+k)
    for group in web.ARCH_GROUPS.values():
        folder = web.TRAIN/group/"audio"/source[:16]
        folder.mkdir(parents=True)
        for k in "ABCD":
            (folder/(meta["hashes"][k][:16]+".wav")).write_bytes(raw[k])
        receipt = folder/"对照.json"
        receipt.write_text(json.dumps(meta),"utf8")
    payload, files = web.duels()
    assert set(payload) == {"models5", "retrain5", "arch1", "arch2"}
    assert len(files) == 8 and "答案" not in str(payload)
    ids = {}
    for group in web.ARCH_GROUPS:
        row, = payload[group]
        assert all(set(t) == {"id"} for t in row["tracks"])
        ids[group] = [t["id"] for t in row["tracks"]]
        labels = web.reveal_quartets(ids[group], partial(web.arch_rows,group))
        for token in ids[group]:
            assert files[token].read_bytes() == raw[labels[token][-1]]
    assert set(ids["arch1"]).isdisjoint(ids["arch2"])
    with pytest.raises(ValueError):
        web.reveal_quartets(ids["arch2"],partial(web.arch_rows,"arch1"))
    # Missing, edited, staged and malformed quartets cannot register even one track.
    receipt_data = receipt.read_text("utf8")
    def rejected():
        result, tracks = web.duels()
        assert not result["arch2"] and set(tracks) == set(ids["arch1"])
    for malformed in (dict(meta, source=sha(b"other")), dict(meta, hashes=dict(meta["hashes"], A="../bad")),
                      dict(meta, hashes=dict(meta["hashes"], B=meta["hashes"]["A"])), dict(meta,pitch=12)):
        receipt.write_text(json.dumps(malformed),"utf8")
        rejected()
    receipt.write_text(receipt_data,"utf8")
    staged = folder.rename(folder.with_name("tmp-publishing"))
    rejected()
    staged.rename(folder)
    files[ids["arch2"][2]].write_bytes(b"modified")
    rejected()
    with pytest.raises(ValueError):
        web.reveal_quartets(ids["arch2"],partial(web.arch_rows,"arch2"))


def test_new_solo_previews_precede_legacy_and_exclude_candidates(server):
    folder = web.TRAIN/"独唱增补"/"特征"
    folder.mkdir(parents=True)
    (folder/"READY").touch()
    rows, plan = [], []
    for sub, name, e5 in [("新声真人/精选","旧",0),("真人新候选/分轨","隔离",1.5),
                          ("真人新候选/入选","低",0),("真人新候选/入选","高",.74)]:
        part = Path(sub)/(name+".wav")
        wav = web.ROOT/"训练素材"/part
        wav.parent.mkdir(exist_ok=True,parents=True)
        wav.write_bytes(tone())
        rows.append(dict(name=wav.name,split="train",clips=1,c5_s=2,seconds=3,g4_s=2))
        plan.append(dict(file=part.as_posix(),title=name,metadata=dict(double_e5_s=e5)))
    for what, data in [("audit",rows),("plan",plan)]:
        (folder/(what+".json")).write_text(json.dumps(data),"utf8")
    group, = request(server,"/api/library")[2]["datasets"]
    assert [r["name"] for r in group["rows"]] == ["高","低","旧","隔离"]
    first = group["rows"][0]
    assert first["solo"] and first["e5_s"] == .74
    assert request(server,"/audio/"+first["preview"])[2] == tone()
    assert "preview" not in group["rows"][-1]


def test_duels_and_main_library_do_not_invalidate_each_other(server):
    audio = tone()
    group = web.INPUT / '华语对照'
    group.mkdir()
    song = group/'对照歌.wav'
    song.write_bytes(audio)
    folder = web.OUTPUT/'华语对照'/'对照歌'
    folder.mkdir(parents=True)
    keys = ['classic','selected','epoch60','high']
    info = dict(artist="演唱",title="对照歌",start=4,focus="高音",pitch=5,
                models={k:dict(label=k) for k in keys})
    (folder/'对照.json').write_text(json.dumps(info),'utf8')
    for key in keys[:3]:
        (folder/(key+'.wav')).write_bytes(audio)
    assert request(server, '/api/duels')[2] == {"duels":[]}
    (folder/'high.wav').write_bytes(audio)
    row, = request(server, '/api/duels')[2]['duels']
    assert [t['label'] for t in row['tracks']] == keys
    assert all('path' not in t for t in row['tracks'])
    original, = request(server, '/api/library')[2]['songs']
    assert "stems" not in original
    assert original['id'] == web.mkid(song)
    assert request(server,'/audio/'+row['tracks'][0]['id'])[2] == audio
    assert request(server,'/audio/'+original['id'])[2] == audio
    for retired in ("quick", "studio", "ensemble"):
        job = dict(action="sing", song=original["id"], quality=retired, voice="archPitch",
                   pitch=0, gain=0, rate=.52, room=.08, formant=0)
        with pytest.raises(ValueError, match="完整流程"):
            web.build_job(job)


@pytest.mark.parametrize("legacy", ["mix","capabilities","version"])
def test_launcher_skips_studio_without_current_mix_and_backing_modes(monkeypatch,legacy):
    from unittest.mock import Mock, call
    busy = Mock(side_effect=OSError("already bound"))
    monkeypatch.setattr(web, "Studio", busy)
    monkeypatch.setattr(sys, "argv", ["webstudio.py"])
    current = dict(app="tomori-local-v1", displayName="tomorin_sing", partsMode=True,
                   studio09=True, studio11=True, studio11extra=True, studio15=True,
                   namedPresets=True, ensembleMix=True, aiHarmony=True, ensembleOnly=True, directPitch=True,
                   pitchEngines=web.pitch_engines(), pitchDefault="base",bodyDynamics=True,version="2.0")
    if legacy=="mix":
        stale = [dict(current, ensembleOnly=False, wholeMix=True, fusionMix=True)]
    elif legacy=="version":
        stale = [dict(current,version="1.2"),dict(current,version="1.1"),{k:v for k,v in current.items() if k!="version"}]
    else:
        stale = [{k: v for k, v in current.items() if k != missing} for missing in current if missing!="version"]
    conn = Mock()
    conn.getresponse.return_value.read.side_effect = [
        json.dumps(info).encode() for info in [*stale, current]]
    monkeypatch.setattr(web.http.client, "HTTPConnection", Mock(return_value=conn))
    opened = Mock()
    monkeypatch.setattr(web.webbrowser, "open", opened)
    web.main()
    ports = [*range(web.PORT, web.PORT + 8), *range(17882, 17890)][:len(stale) + 1]
    assert busy.call_args_list == [call(port) for port in ports]
    opened.assert_called_once_with(f"http://{web.HOST}:{ports[-1]}/")


def test_stage07_busy_studio_fallback(monkeypatch):
    from unittest.mock import MagicMock, Mock, call
    fresh=MagicMock()
    fresh.url=f"http://{web.HOST}:17882"
    busy=Mock(side_effect=[OSError("occupied") for _ in range(8)]+[fresh])
    monkeypatch.setattr(web,"Studio",busy)
    monkeypatch.setattr(sys,"argv",["webstudio.py"])
    old=Mock()
    old.getresponse.return_value.read.return_value=b'{"app":"tomori-local-v1","wholeMix":true}'
    monkeypatch.setattr(web.http.client,"HTTPConnection",Mock(return_value=old))
    opened=Mock()
    monkeypatch.setattr(web.webbrowser,"open",opened)
    web.main()
    assert busy.call_args_list==[call(web.PORT+i) for i in range(8)]+[call(17882)]
    opened.assert_called_once_with(fresh.url+"/")
    fresh.serve_forever.assert_called_once()


def test_studio_cannot_share_a_live_socket(server):
    with pytest.raises(OSError):
        with web.Studio(server.server_port):
            pass


def test_local_page_and_post_origin_guards(server):
    status, headers, data = request(server, "/")
    assert status == 200 and data == (web.WEB/"index.html").read_bytes()
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert "Access-Control-Allow-Origin" not in headers
    about = request(server, "/api/about")[2]
    assert about["app"] == "tomori-local-v1" and about["harmonicStudio"] is True
    assert about["version"] == "2.0"
    assert about["silkStudio"] is True
    assert about["stage06Studio"] is True
    assert about["partsMode"] is True
    assert about["pitchDefault"] == "base"
    assert [(e["letter"],e["key"]) for e in about["pitchEngines"]] == [
        ("A","base"), ("E","e3"), ("C","r3f")]
    assert all(e["label"] and e["note"] for e in about["pitchEngines"])
    assert about["ensembleOnly"] is True
    assert about["directPitch"] is True
    assert not {"productionModes", "fusionMix", "wholeMix", "stage06DefaultMix"}.intersection(about)
    assert about["studio11extra"] is True
    assert about["studio15"] is True
    assert about["displayName"] == "tomorin_sing"
    assert about["namedPresets"] is True
    assert about["ensembleMix"] is True and about["aiHarmony"] is True
    assert about["studio08"] is True
    assert request(server, "/api/library", headers={"Host": "other.invalid"})[0] == 403
    assert request(server, "/api/library", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    for headers in ({}, {"Origin": server.url}, {"X-Studio": "1"},
                    {"Origin": "https://other.invalid", "X-Studio": "1"}):
        status, _, msg = request(server, "/api/cancel", "POST", body=b"{}", headers=headers)
        assert status == 403 and msg["error"]
    assert request(server, "/unknown.js")[0] == 404
    assert request(server, "/audio/not-an-id")[0] == 404
    assert post(server, "/api/run", [1])[0] == 400
    assert post(server, "/api/run", {"action": "unknown"})[0] == 400
    assert server.worker.status()["status"] == "idle"


def test_upload_catalog_waveform_ranges_and_download(server):
    wav = tone()
    name = "样例 歌曲.wav"
    assert post(server, "/api/song", wav, name)[0] == 200
    assert post(server, "/api/song", b"do not overwrite", name)[0] == 400
    assert (web.INPUT/name).read_bytes() == wav
    assert post(server, "/api/candidate", wav, name)[0] == 200
    status, _, library = request(server, "/api/library")
    assert status == 200
    song, = library["songs"]
    candidate, = library["candidates"]
    assert song["id"] == web.mkid(web.INPUT/name) != candidate["id"]
    assert song["bytes"] == len(wav)
    key = song["id"]
    status, _, chart = request(server, f"/wave/{key}")
    assert status == 200 and chart["duration"] == 2
    assert len(chart["peaks"]) == 1400 and max(chart["peaks"][:675]) == 0
    assert max(chart["peaks"][725:]) == 100
    assert request(server, f"/wave/{key}")[2] == chart
    assert web.waveform.cache_info().hits >= 1
    route = f"/audio/{key}"
    status, headers, data = request(server, route, "HEAD")
    assert status == 200 and data == b"" and headers["Accept-Ranges"] == "bytes"
    assert int(headers["Content-Length"]) == len(wav)
    for value, start, end in [("bytes=5-14", 5, 15), ("bytes=-8", len(wav)-8, len(wav)),
                              ("bytes=7-", 7, len(wav)), ("bytes=0-999999", 0, len(wav))]:
        status, headers, body = request(server, route, headers={"Range": value})
        assert status == 206 and body == wav[start:end]
        assert headers["Content-Range"] == f"bytes {start}-{end-1}/{len(wav)}"
        assert int(headers["Content-Length"]) == end-start
    for bad in ("bytes=20-1", f"bytes={len(wav)}-", "bytes=-0", "bytes=1-2,4-5", "bytes=-"):
        status, headers, body = request(server, route, headers={"Range": bad})
        assert status == 416 and body == b"" and headers["Content-Range"] == f"bytes */{len(wav)}"
    status, headers, body = request(server, f"/download/{key}")
    assert status == 200 and body == wav and quote(name) in headers["Content-Disposition"]
    (web.INPUT/name).unlink()
    assert request(server, route)[0] == 400


def test_upload_validation_and_cleanup(server):
    for name in ("../move.wav", "dir\\test.wav", "bad?.wav", "temp.exe", ".hidden.wav"):
        assert post(server, "/api/song", b"short", name)[0] == 400
    assert post(server, "/api/song", b"not a waveform", "invalid.wav")[0] == 400
    with pytest.raises(ValueError):
        web.upload(io.BytesIO(b"cut"), 100, "short.wav", web.INPUT)
    with pytest.raises(ValueError):
        web.upload(io.BytesIO(), web.MEDIA_LIMIT+1, "large.wav", web.INPUT)
    assert not list(web.INPUT.iterdir())
    assert not (web.ROOT/"move.wav").exists()


def test_browser_versions_history_and_render_args(server, monkeypatch):
    monkeypatch.setattr(assets, "architecture_preset", lambda *args: {})
    monkeypatch.setattr(web, "separation_issue", lambda *args, **kwargs: "")
    source, accompaniment = web.INPUT/"歌曲.wav", web.INPUT/"伴奏.wav"
    source.write_bytes(tone())
    accompaniment.write_bytes(tone())
    run = web.TRAIN/"浏览器-001"
    models = run/"模型"
    models.mkdir(parents=True)
    weights = models/"voice-4.pth"
    weights.touch()
    (models/"voice.index").touch()
    (run/"配置.json").write_text('{"title":"示例训练"}', "utf8")
    (run/"评估-4.json").write_text('{"high_notes":{"detected_pct":98}}', "utf8")
    take = web.OUTPUT/"试听"
    take.mkdir()
    (take/"处理记录.json").write_text('{"input":"歌曲.wav"}', "utf8")
    for name in ("成品_测试.wav", "01_原人声.wav", "其他.wav"):
        (take/name).write_bytes(tone())
    catalog = request(server, "/api/library")[2]
    assert set(catalog["history"][0]["files"]) == {"成品", "01"}
    key = "run"+web.mkid(weights)
    metadata = catalog["voices"][key]
    assert "paths" not in metadata and metadata["summary"]["detected_pct"] == 98
    song = dict(action="sing", song=web.mkid(source), quality="seven", voice=key,
                pitch="octave", gain=.5, rate=.52, formant=-1.2, room=.065, clip=True,
                start=2, duration=18, lead=True, sections="0-1,9-12")
    title, args = web.build_job(song)
    parsed = args_for(args[4:])
    assert source.stem in title and parsed.song == source and parsed.model == weights
    assert parsed.index == models/"voice.index" and parsed.formant == -1.2 and parsed.lead
    assert parsed.instrumental == [[0, 1], [9, 12]] and parsed.pitch == "octave"
    assert parsed.start == 2 and parsed.duration == 18
    _, after = web.build_job(dict(song, pitch="post12"))
    assert args_for(after[4:]).pitch == "post12"
    _, guide = web.build_job(dict(song, backing=web.mkid(accompaniment), voice="archPitch"))
    parsed = args_for(guide[4:])
    assert parsed.backing == accompaniment and not parsed.lead and not parsed.instrumental
    # Even an accidental validation regression must not launch a render.
    monkeypatch.setattr(server.worker, "submit", lambda *_: {"unexpected": True})
    for change in ({"pitch": 15}, {"formant": -4}, {"duration": 0}, {"rate": 1.01},
                   {"clip": "false"}, {"lead": 0}, {"gain": True},
                   {"voice": "../model"}, {"sections": "5-1"}, {"song": web.mkid(weights)}):
        assert post(server, "/api/run", {**song, **change})[0] == 400
    assert server.worker.status()["status"] == "idle"


def test_optional_harmonic_and_20_epoch_fallback(library, monkeypatch):
    def unpublished(**_):
        raise ValueError("模型未发布")
    monkeypatch.setattr(assets, "harmonic_preset", unpublished)
    monkeypatch.setattr(assets, "silk_preset", unpublished)
    monkeypatch.setattr(assets, "stage06_preset", unpublished)
    monkeypatch.setattr(assets, "architecture_preset", lambda preset, checksum: {})
    folder = web.TRAIN / "精训"
    folder.mkdir(exist_ok=True)
    weights = folder / "best.pth"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(web, "local_voice", lambda k: (weights, None))
    state = folder / "状态.json"
    state.write_text(json.dumps(dict(best=20, best_sha=assets.digest(weights))), "utf8")
    for hidden in web.ARCHIVED_RUNS:
        run = web.TRAIN / hidden
        (run/"模型").mkdir(parents=True)
        (run/"模型"/"voice.index").touch()
        (run/"模型"/"voice-2.pth").touch()
        (run/"评估-2.json").write_text("{}", "utf8")
    assert list(web.variants()) == ["archPitch", "selected"]
    with monkeypatch.context() as published:
        published.setattr(assets, "harmonic_preset", lambda: {})
        assert list(web.variants()) == ["harmonic", "archPitch", "selected"]
        published.setattr(assets, "silk_preset", lambda: {})
        voices = web.variants()
        assert list(voices) == ["harmonic", "silk", "archPitch", "selected"]
        assert voices["harmonic"] == dict(label="多谐波与音区", fixed_rate=True)
        assert voices["silk"] == dict(label="平滑高音", fixed_rate=True)
        published.setattr(assets, "stage06_preset", lambda checksum: checksum(weights))
        voices = web.variants()
        assert list(voices) == ["harmonic", "silk", "archPitch", "selected", "stage06"]
        assert voices["stage06"] == dict(label="咬字与共鸣", fixed_rate=True)
    state.write_text(json.dumps(dict(best=30, best_sha=assets.digest(weights))), "utf8")
    assert list(web.variants()) == ["archPitch"]


def test_import_prepare_and_training_argv(library):
    track = web.CAND/"人声.wav"
    track.write_bytes(tone())
    _, args = web.build_job(dict(action="import", videos="BV1eKk6YJE72  BV1u9HA6JEuS?p=1"))
    assert args[3:] == ["-m", "training.bilibili", "BV1eKk6YJE72", "BV1u9HA6JEuS?p=1"]
    with pytest.raises(web.ImportFailure):
        web.build_job(dict(action="import", videos="https://other.invalid/"))
    ids = [web.mkid(track)]
    job = dict(action="prepare", ids=ids, kind="AI", separate=True)
    _, args = web.build_job(job)
    assert args[3:] == ["-m", "training.rounds", "--kind", "AI", "--separate", "--ids", *ids]
    for invalid in ({"ids": ids*2}, {"kind": "x"}, {"ids": []}, {"separate": "false"}):
        with pytest.raises(ValueError):
            web.build_job({**job, **invalid})
    data = web.TRAIN/"进阶"/"特征"
    data.mkdir(parents=True)
    (data/"READY").touch()
    (data/"audit.json").write_text(json.dumps([dict(split="train", clips=5, name="input.wav"),
                                              dict(split="holdout", clips=1, name="test.wav")]))
    assert web.dataset_list()[0]["clips"] == 5
    job = dict(action="train", dataset="进阶", parent="首轮", epochs=2, rounds=3)
    with pytest.raises(ValueError):
        web.build_job(job)
    assert web.PARENTS == ("精训20",)
    job["parent"] = "精训20"
    anchor = web.parent_path(web.TRAIN, "精训20")
    anchor.parent.mkdir(parents=True)
    anchor.touch()
    _, args = web.build_job(dict(job,parent="精训20",learning_rate=2e-5,segment_policy="high"))
    assert args[-6:] == ["--parent","精训20","--learning-rate","2e-05","--segment-policy","high"]
    for invalid in ({"dataset": "../进阶"}, {"epochs": 0}, {"epochs": 1.5}, {"rounds": -1},
                    {"learning_rate":False},{"learning_rate":0},{"learning_rate":.002},
                    {"segment_policy":"invalid"},
                    {"epochs": True}, {"rounds": True},
                    {"parent": "/tmp"}, {"epochs": 20, "rounds": 10}):
        with pytest.raises(ValueError):
            web.build_job({**job, **invalid})


def test_classic_pair_is_local_pinned_and_restores_by_content(library, monkeypatch):
    from cover import full_separation
    monkeypatch.setattr(full_separation, "available", lambda lead, dereverb: True)
    pair = [library/"models"/name for name in gui.CLASSIC_PAIR]
    pair[0].parent.mkdir(parents=True)
    for name, path in zip(gui.CLASSIC_PAIR, pair):
        path.write_bytes(name.encode("ascii"))
        monkeypatch.setitem(assets.ASSETS, name, ("example", assets.digest(path)))
    song = web.INPUT/"song.wav"
    song.write_bytes(tone())
    history = web.OUTPUT/"复用原版"
    history.mkdir()
    (history/"成品_原版.wav").write_bytes(tone())
    report = history/"处理记录.json"
    info = dict(input=song.name, voice_preset="custom", voice="tomori.pth",
                model_sha256=assets.digest(pair[0]), index_sha256=assets.digest(pair[1]))
    report.write_text(json.dumps(info), "utf8")
    data = web.catalog()[0]
    assert data["voices"]["classic"] == {"label": gui.CLASSIC_LABEL}
    assert data["history"][0]["info"]["voice_preset"] == "classic"
    assert gui.saved_preset(dict(info, index_sha256="x")) == "custom"
    assert gui.saved_preset(dict(info, model_sha256="x")) == "custom"
    job = dict(action="sing", voice="classic", song=web.mkid(song), pitch=7, rate=.52,
               backing_mode="parts", mix_mode="ensemble", gain=0, room=.08, formant=0,
               model="untrusted.pth", index="untrusted.index")
    parsed = args_for(web.build_job(job)[1][4:])
    assert parsed.voice == "custom" and [parsed.model, parsed.index] == pair
    assert (parsed.mix_mode, parsed.backing_mode, parsed.index_rate) == ("ensemble","parts",.52)
    pair[1].write_bytes(b"wrong index")
    assert "classic" not in web.variants()
    with pytest.raises(ValueError, match="音色"):
        web.build_job(job)
    with pytest.raises(ValueError, match="校验"):
        gui.command(str(song),"full","5",0,.52,True,voice="classic")


def test_v1_defaults_and_fallbacks(library, monkeypatch):
    song = web.INPUT / "歌曲.wav"
    song.touch()
    monkeypatch.setattr(web, "separation_issue", lambda *_: "")
    monkeypatch.setattr(assets, "stage06_preset", lambda **kwargs: {})
    installed = set()

    def resolve(key, checksum=True):
        if key not in installed:
            raise ValueError("unavailable")
        if callable(checksum):
            assert checksum(song) == assets.digest(song)
        return song, song, {"voice": key}

    monkeypatch.setattr(v1_infer, "resolve", resolve)
    job = dict(action="sing", song=web.mkid(song), pitch=7, rate=.52, gain=0, room=.08, formant=0)
    for expected in ("stage06", "stage14", "stage20", "stage15", "stage21"):
        installed.add(expected)
        assert web.variants()[expected]["fixed_rate"]
        browser = args_for(web.build_job(job)[1][4:])
        desktop = args_for(gui.command(str(song), "full", 7, 0, .52, False)[3:])
        cli = args_for([str(song)])
        for parsed in (browser, desktop, cli):
            assert (parsed.voice, parsed.fullness, parsed.index_rate) == (expected, "natural", .52)
            assert (parsed.backing_mode, parsed.mix_mode) == ("parts", "ensemble")
    assert args_for(web.build_job(job)[1][4:]).voice=="stage21"
    calibration = web.ROOT / "训练记录/力度24/训练/正式校准.json"
    calibration.parent.mkdir(parents=True,exist_ok=True)
    calibration.write_text("{}",encoding="utf8")
    for enabled in (True, False):
        cmd=web.build_job(dict(job,voice="stage21",body_dynamics=enabled))[1]
        assert args_for(cmd[4:]).body_dynamics is enabled
    with pytest.raises(ValueError,match="全音域"):
        web.build_job(dict(job,voice="stage15",body_dynamics=True))
    assert tuple(web.CURRENT_VOICES)==("ddsp", "stage21", "stage15")
    for key in ("stage14", "stage15", "stage20", "stage21"):
        assert args_for(web.build_job(dict(job, voice=key))[1][4:]).voice == key
        for invalid in (dict(rate=.61), dict(phrasing=True), dict(fullness="smooth")):
            with pytest.raises(ValueError):
                web.build_job(dict(job, voice=key, **invalid))
    installed.remove("stage21")
    with pytest.raises(ValueError, match="音色"):
        web.build_job(dict(job,voice="stage21"))
    installed.remove("stage20")
    assert args_for(web.build_job(job)[1][4:]).voice == "stage15"
    with pytest.raises(ValueError, match="音色"):
        web.build_job(dict(job, voice="stage20"))
    installed.remove("stage15")
    with pytest.raises(ValueError, match="音色"):
        web.build_job(dict(job, voice="stage15"))
    assert args_for([str(song), "--voice", "stage15"]).voice == "stage15"


def assert_unpublished(server, prefix, *assets):
    """The public studio must not expose local listening pages, even on a developer install."""
    for suffix in ("", "/", "/index.html", *("/" + name for name in assets)):
        assert request(server, prefix + suffix)[0] == 404
    assert request(server, prefix + "/", method="HEAD")[0] == 404
    assert request(server, prefix + "/" + assets[0], headers={"Range": "bytes=0-3"})[0] == 404
    assert post(server, prefix + "/", {})[0] == 404


def test_mix_comparison_is_not_published(server):
    base = web.TRAIN / "混音22"
    base.mkdir()
    (web.WEB/"mix22.html").write_text("<script>void 0;</script>", "utf8")
    for name in ("浪漫血液_原版.wav", "浪漫血液_新版.wav", "和声.wav"):
        (base/name).write_bytes(b"RIFF1234")
    assert "mix22" not in request(server, "/api/about")[2]
    assert_unpublished(server, "/mix22", "after.wav", "before.wav", "song1.wav", quote("和声.wav"))


def test_private_library_is_not_published(server):
    base = web.TRAIN / "高音20" / "素材库"
    (base/"audio").mkdir(parents=True)
    (base/"index.html").write_text("<script>void 0;</script>", "utf8")
    (base/"clips.csv").write_bytes(b"clip_id")
    (base/"audio"/"a01.wav").write_bytes(b"RIFF0000")
    (base/"weights.pth").write_bytes(b"private")
    assert_unpublished(server, "/materials", "audio/a01.wav", "clips.csv", "weights.pth")


def test_verified_range_album_is_not_published(server):
    root=web.TRAIN/"全音域21"
    folder=root/"明晰版/试听"
    (folder/"12/0").mkdir(parents=True)
    (root/"发布").mkdir()
    page=folder/"index.html"
    page.write_bytes(b"<script>void 0;</script>")
    clip=folder/"12/0/range.wav"
    clip.write_bytes(b"RIFF0000")
    refs={f"{pitch}/{i}/{key}.wav":assets.digest(clip)
        for pitch in (5,12) for i in range(8) for key in ("range","regular","high")}
    refs["index.html"]=assets.digest(page)
    (root/"发布/对比.json").write_text(json.dumps(dict(version=1,album="detail",assets=refs)),"utf8")
    assert_unpublished(server, "/range21", "12/0/range.wav", "12/0/regular.wav")


def test_full_separation_and_optional_processing(library, monkeypatch):
    from cover import full_separation
    song, backing = web.INPUT / "歌曲.wav", web.INPUT / "伴奏.wav"
    song.touch()
    backing.touch()
    monkeypatch.setattr(full_separation, "available", lambda lead, dereverb: True)
    monkeypatch.setattr(web, "variants", lambda: {"harmonic": {"fixed_rate": True}, "silk": {"fixed_rate": True},
                                                 "archPitch": {"fixed_rate": True}, "selected": {},
                                                 "stage06": {"fixed_rate": True}})
    job = dict(action="sing", song=web.mkid(song), pitch=5, rate=.52,
               gain=0, room=.065, formant=0)

    def parse(**change):
        return args_for(web.build_job(dict(job, **change))[1][4:])

    default = parse()
    assert (default.quality, default.lead, default.dereverb) == ("full", True, True)
    assert (default.voice, default.fullness, default.room) == ("stage06", "natural", .065)
    for lead in (False, True):
        for dry in (False, True):
            seven = parse(quality="seven", lead=lead, dereverb=dry, room=0)
            assert (seven.quality, seven.lead, seven.dereverb, seven.room) == ("seven", lead, dry, 0)
    for mode in ("base", "dynamics", "source", "both"):
        args = parse(voice="archPitch", fullness=mode)
        assert args.fullness == mode and args.voice == "archPitch"
    assert parse(voice="harmonic").fullness == "natural"
    for mode in ("natural", "clean", "smooth"):
        harmonic = parse(voice="harmonic", fullness=mode)
        assert (harmonic.voice, harmonic.fullness, harmonic.index_rate) == ("harmonic", mode, .52)
    silk = parse(voice="silk")
    assert (silk.voice, silk.fullness, silk.index_rate) == ("silk", "natural", .52)
    stage = parse(voice="stage06")
    assert (stage.voice, stage.fullness, stage.index_rate, stage.phrasing) == ("stage06", "natural", .52, False)
    assert stage.mix_mode == default.mix_mode == harmonic.mix_mode == "ensemble"
    assert stage.backing_mode == default.backing_mode == harmonic.backing_mode == "parts"
    restored = parse(voice="stage06", backing_mode="smart", mix_mode="ensemble")
    assert (restored.backing_mode,restored.mix_mode) == ("smart","ensemble")
    for invalid in (dict(quality="guide"), dict(dereverb=1), dict(quality="ensemble", dereverb=True),
                    dict(voice="stage06", rate=.61), dict(voice="stage06", fullness="clean"),
                    dict(voice="stage06", phrasing=True),
                    dict(voice="harmonic", rate=.55), dict(voice="harmonic", fullness="both"),
                    dict(voice="harmonic", fullness="rich"), dict(voice="silk", rate=.6),
                    dict(voice="silk", fullness="clean"), dict(voice="silk", fullness="smooth"),
                    dict(voice="harmonic", fullness=None), dict(voice="archPitch", fullness="natural"),
                    dict(fullness="both", voice="selected"), dict(voice="archPitch", rate=.51), dict(fullness=["base"])):
        with pytest.raises(ValueError):
            parse(**invalid)

    monkeypatch.setattr(full_separation, "available", lambda lead, dereverb: not dereverb)
    assert parse(quality="seven", lead=True).lead
    with pytest.raises(ValueError, match="去混响"):
        parse()
    monkeypatch.setattr(full_separation, "available", lambda lead, dereverb: False)
    with pytest.raises(ValueError, match="七模型"):
        parse(quality="seven")
    for retired in ("quick", "studio", "ensemble"):
        with pytest.raises(ValueError):
            parse(quality=retired)
    guide = parse(quality="guide", backing=web.mkid(backing), lead=True, dereverb=True)
    assert guide.quality == "guide" and not guide.lead and not guide.dereverb


@pytest.mark.parametrize("preset,label", [
    ("stage21", "全音域增强版"), ("stage20", "高音特化版"), ("stage15", "常规版"), ("stage14", "基础气声"), ("stage11", "咬字与声区"),
    ("stage07", "发声细节"), ("stage06", "咬字与共鸣"), ("silk", "平滑高音"),
])
def test_archived_take_uses_current_label_without_changing_saved_voice(library, monkeypatch, preset, label):
    take = web.OUTPUT/"历史作品"
    take.mkdir()
    settings = dict(input="原曲.wav", voice_preset=preset, voice="旧的音色名")
    (take/"处理记录.json").write_text(json.dumps(settings), "utf8")
    (take/"成品_整曲.wav").write_bytes(tone())
    monkeypatch.setattr(web, "variants", lambda: {})
    row, = web.catalog()[0]["history"]
    assert row["voice_label"] == label
    assert row["info"] == settings


def test_whole_song_in_catalog_and_reuse_mix(library, monkeypatch):
    source = web.INPUT/"整曲对照"/"整曲.wav"
    source.parent.mkdir()
    source.write_bytes(tone())
    source.with_suffix(".json").write_text("{}", "utf8")
    take = web.OUTPUT/"整曲混音"
    take.mkdir()
    settings = dict(input=source.name, voice_preset="stage06", backing_mode="parts",
                    mix_mode="whole", full_song=True)
    (take/"处理记录.json").write_text(json.dumps(settings), "utf8")
    (take/"成品_整曲.wav").write_bytes(tone())
    monkeypatch.setattr(web, "variants", lambda: {"stage06": {"fixed_rate": True}})
    monkeypatch.setattr(web, "separation_issue", lambda *args, **kwargs: "")
    catalog, tracks = web.catalog()
    song, = catalog["songs"]
    assert tracks[song["id"]] == source
    info = catalog["history"][0]["info"]
    assert info == settings
    saved = dict(action="sing", song=song["id"], voice=info["voice_preset"],
                 pitch=5, rate=.52, gain=0, room=.08, formant=0,
                 backing_mode=info["backing_mode"], mix_mode=info["mix_mode"])
    with pytest.raises(ValueError, match="仅支持分轨混音"):
        web.build_job(saved)
    _, cmd = web.build_job(dict(saved, mix_mode="ensemble"))
    args = args_for(cmd[4:])
    assert (args.song, args.backing_mode, args.mix_mode) == (source, "parts", "ensemble")
    assert not args.ai_harmony and info["mix_mode"] == "whole"
    assert args.start == 0 and args.duration is None


def test_dry_guide_track_in_catalog(library, monkeypatch):
    take = web.OUTPUT / "三阶段"
    take.mkdir()
    (take / "处理记录.json").write_text('{"input":"测试.wav"}', "utf8")
    for name in ("成品_测试.wav", "08_去混响导唱.wav", "09_AI和声.wav", "10_纯乐器.wav", "10_无关内容.wav"):
        (take / name).write_bytes(tone())
    monkeypatch.setattr(web, "variants", lambda: {})
    catalog, tracks = web.catalog()
    files = catalog["history"][0]["files"]
    for name in ("08_去混响导唱.wav", "09_AI和声.wav", "10_纯乐器.wav"):
        assert tracks[files[name[:2]]["id"]] == take / name
    assert take / "10_无关内容.wav" not in tracks.values()
    assert set(catalog["separation"]) == {"full", "seven", "lead", "dereverb"}


def test_ai_harmony_job_is_explicit_and_requires_separate_lead(library, monkeypatch):
    source = web.INPUT / "歌曲.wav"
    backing = web.INPUT / "纯伴奏.wav"
    for path in (source, backing):
        path.write_bytes(tone())
    monkeypatch.setattr(web, "variants", lambda: {k: {"fixed_rate": True} for k in ("stage14", "stage15", "stage06")})
    monkeypatch.setattr(web, "separation_issue", lambda *args, **kwargs: "")
    request = dict(action="sing", song=web.mkid(source), quality="full", voice="stage15",
                   pitch=7, rate=.52, gain=0, room=.08, formant=0, compress=True,
                   mix_mode="ensemble", backing_mode="parts")
    _, base = web.build_job(request)
    assert "--ai-harmony" not in base and "--harmony-gain" not in base
    for step in (-12, 0, 7, 12):
        _, direct = web.build_job(dict(request,pitch=str(step),ai_harmony=True))
        parsed = args_for(direct[4:])
        assert parsed.pitch == step and parsed.ai_harmony
        assert parsed.literal_backing == (abs(step) != 12)
    for gain in (-12, -2.5, 0, 6):
        for choice in (dict(voice="stage14"), dict(quality="seven", lead=True)):
            _, argv = web.build_job(dict(request, **choice, ai_harmony=True, harmony_gain_db=gain))
            assert argv.count("--ai-harmony") == argv.count("--compress") == 1
            assert float(argv[argv.index("--harmony-gain")+1]) == gain
            assert args_for(argv[4:]).ai_harmony
    for changes in (dict(quality="guide", backing=web.mkid(backing)), dict(quality="seven", lead=False),
                    dict(voice="stage06"), dict(mix_mode="whole"), dict(ai_harmony="on"),
                    dict(harmony_gain_db=True), dict(harmony_gain_db=-12.1), dict(harmony_gain_db=6.1),
                    dict(harmony_gain_db=float("nan")), dict(harmony_gain_db=float("inf")),
                    dict(harmony_gain_db=1, ai_harmony=False)):
        with pytest.raises(ValueError):
            web.build_job({**request, "ai_harmony":True, **changes})


def test_pitch_engines_map_to_cli_for_parts_only(library,monkeypatch):
    source=web.INPUT/"原唱.wav"
    source.write_bytes(tone())
    monkeypatch.setattr(web,"variants",lambda:{"stage15":{}})
    monkeypatch.setattr(web,"separation_issue",lambda *args: "")
    job=dict(action="sing",song=web.mkid(source),quality="full",voice="stage15",
             pitch="7",gain=0,formant=0,room=.08,rate=.52,ai_harmony=True)
    _, old=web.build_job(job)
    assert args_for(old[4:]).pitch_engine == "base"
    for key in ("base","e3","r3f"):
        _, cmd=web.build_job(dict(job, pitch_engine=key))
        args=args_for(cmd[4:])
        assert cmd.count("--pitch-engine") == 1
        assert args.pitch_engine == key and args.backing_mode == "parts"
        assert args.literal_backing and args.pitch == 7 and args.ai_harmony
    for invalid in ("", "pb", "r3", "any", "mel", None, 1, [], False):
        with pytest.raises(ValueError):
            web.build_job(dict(job, pitch_engine=invalid))
    for mode in ("classic","smart"):
        with pytest.raises(ValueError):
            web.build_job(dict(job, pitch_engine="e3",backing_mode=mode))
        with pytest.raises(SystemExit):
            args_for(old[4:]+["--pitch-engine","e3","--backing-mode",mode])


def test_mix_controls_and_guide_processing(library,monkeypatch):
    source=web.INPUT/"原唱.wav"
    source.write_bytes(tone())
    monkeypatch.setattr(web,"variants",lambda:{"selected":{}})
    monkeypatch.setattr(web,"separation_issue",lambda *args: "")
    job=dict(action="sing",song=web.mkid(source),quality="full",voice="selected",
             pitch="12",gain=0,formant=0,room=.10,rate=.52,compress=True,lift=True,auto_guide=True)
    _,cmd=web.build_job(job)
    args=args_for(cmd[4:])
    assert args.lift and args.compress and args.auto_guide and args.pitch==12
    assert args.voice=="selected"
    assert (args.backing_mode, args.mix_mode) == ("parts", "ensemble")
    assert cmd.count("--mix-mode") == cmd.count("--backing-mode") == 1
    for invalid in ({"voice":"missing"},{"auto_guide":1},{"lift":"yes"},{"compress":1},
                    {"mix_mode":"smart"},{"mix_mode":[]},{"mix_mode":None},
                    {"backing_mode":"auto"},{"backing_mode":False},{"backing_mode":None}):
        with pytest.raises(ValueError):web.build_job({**job,**invalid})
    for backing in ("parts", "smart", "classic"):
        _, cmd = web.build_job(dict(job, backing_mode=backing, mix_mode="ensemble"))
        args = args_for(cmd[4:])
        assert (args.backing_mode, args.mix_mode) == (backing, "ensemble")
        assert cmd.count("--compress") == 1
        for mode in ("fusion", "whole", "auto", "native", "classic"):
            with pytest.raises(ValueError, match="仅支持分轨混音"):
                web.build_job(dict(job, backing_mode=backing, mix_mode=mode))


def test_transfer_paths_and_export(server):
    import soundfile as sf
    path=web.OUTPUT/"例子"
    path.mkdir()
    info=dict(input="测试.wav",lead_only=False,backing_semitones=0,mix_gain_db=0,
              vocal_gain_db=0,samples_per_channel=44100,sample_rate=44100)
    (path/"处理记录.json").write_text(json.dumps(info),"utf8")
    vec=np.linspace(-.1,.1,44100,dtype="f")
    stereo=np.stack((vec,vec),axis=1)
    for filename,track in [("01_原人声",stereo),("02_原伴奏",stereo/2),("05_AI干声",vec),("06_AI人声混音轨",stereo*1.1)]:
        sf.write(path/(filename+".wav"),track,44100,subtype="FLOAT")
    def transfer(**kwargs):
        return post(server,"/api/transfer",{"take":path.name,"app":"melodyne",**kwargs})
    assert transfer(take="../例子")[0]==400 and transfer(launch="yes")[0]==400
    a=transfer()[2]
    assert (web.INPUT/a["guide"]).is_file() and (web.INPUT/a["backing"]).is_file()
    assert transfer()[2]==a
    fl=Path(transfer(app="fl")[2]["folder"])
    rendered=sum(sf.read(p,dtype="float32")[0] for p in fl.glob("*.wav"))
    np.testing.assert_allclose(rendered,stereo*1.6*10**(-5/20),atol=2e-7)
    assert Path(transfer(app="fl")[2]["folder"])==fl
    (fl/"02 AI 主唱.wav").write_bytes(b"edited")
    assert Path(transfer(app="fl")[2]["folder"])!=fl


def test_worker_transitions_over_http(server, monkeypatch):
    # Exercise Worker with short, fixed local subprocesses. No training or render launches.
    scripts = {
        "wait": "import time; print('[32%] 运行中'); time.sleep(30)",
        "ok": "print('RESULT=输出/试听/成品.wav')",
        "fail": "import sys; [print(i) for i in range(120)]; sys.exit(2)",
    }

    def job(data):
        return "测试", [sys.executable, "-B", "-u", "-c", scripts[data["action"]]]

    def wait_until(test):
        deadline = time.monotonic()+8
        while time.monotonic() < deadline:
            state = request(server, "/api/job")[2]
            if test(state):
                return state
            time.sleep(.02)
        pytest.fail(f"unexpected worker status {state}")

    monkeypatch.setattr(web, "build_job", job)
    assert request(server, "/api/job")[2]["status"] == "idle"
    status, _, launched = post(server, "/api/run", {"action": "wait"})
    assert status == 200 and launched["status"] == "busy"
    running = wait_until(lambda s: s.get("progress") == 32)
    assert running["id"] == launched["id"] and running["message"] == "运行中"
    assert post(server, "/api/run", {"action": "ok"})[0] == 400
    assert post(server, "/api/quit", {})[0] == 400
    assert post(server, "/api/cancel", {})[0] == 200
    wait_until(lambda s: s["status"] == "cancelled")
    assert post(server, "/api/run", {"action": "ok"})[0] == 200
    done = wait_until(lambda s: s["status"] == "done")
    assert done["progress"] == 100 and done["result"] == "试听"
    assert post(server, "/api/run", {"action": "fail"})[0] == 200
    failed = wait_until(lambda s: s["status"] == "error")
    assert len(failed["log"]) == 100 and failed["log"][-1] == "119"
    assert "result" not in failed and server.worker.proc is None


def test_ddsp_web_job_and_isolated_harmony_dependency(library, monkeypatch):
    monkeypatch.setattr(web, "separation_issue", lambda *a, **kw: "")
    choices = {"ddsp": {"retrieval": False, "step": 22000}}
    monkeypatch.setattr(web, "variants", lambda: choices)
    source = web.INPUT / "example.wav"
    source.write_bytes(tone())
    job = dict(action="sing", song=web.mkid(source), quality="full", lead=True,
               voice="ddsp", pitch="12", rate=0, gain=0, formant=0, room=.08,
               ddsp_protect=True, ddsp_support=False)
    _, args = web.build_job(job)
    params = args_for(args[4:])
    assert params.voice == "ddsp" and params.pitch == 12
    assert params.ddsp_protect and not params.ddsp_support
    assert params.index_rate == 0 and not params.literal_backing
    with pytest.raises(ValueError, match="全音域增强版"):
        web.build_job(dict(job, ai_harmony=True))
    with pytest.raises(ValueError, match="检索"):
        web.build_job(dict(job, rate=.52))
    with pytest.raises(ValueError):
        web.build_job(dict(job, ddsp_support="false"))
    choices["stage21"] = {"fixed_rate": True}
    with pytest.raises(ValueError, match="仅适用于"):
        web.build_job(dict(job, voice="stage21", rate=.52))
    _, args = web.build_job(dict(job, ai_harmony=True, ddsp_support=True))
    params = args_for(args[4:])
    assert params.ddsp_support and params.ai_harmony
