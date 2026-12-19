"""Studio E/Classic and archived E/F players. No recorded voices or fixed ports."""
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
from threading import Thread

import numpy as np
import pytest
import soundfile as sf

import webstudio as web
from training import seven_listen as seven


@pytest.fixture
def recordings(tmp_path, monkeypatch, request):
    monkeypatch.setattr(web, "TRAIN", tmp_path)
    folder = tmp_path/"经典对照09"/"试听"
    for root, candidate in ((folder,"C"),(tmp_path/"架构07"/"试听","F")):
        make_recordings(root, candidate, request.node.name=="test_studio_blind_playback")
    return folder


def make_recordings(folder, candidate, browser):
    manifest = {}
    for song in ("0","1"):
        (folder/song).mkdir(parents=True)
        seconds = 12 if browser else 1
        t = np.arange(44100*(seconds+int(song))) * (2*np.pi/44100)
        for mode in ("mix","dry"):
            versions = {}
            for name, hz in (("E",440),(candidate,660 if candidate=="C" else 800)):
                y = np.sin(t*hz) * (.05 if mode=="dry" else .04)
                path = folder/song/f"{name}_{mode}.wav"
                sf.write(path,np.column_stack((y,y)),44100,subtype="PCM_24")
                versions[name] = dict(frames=len(y),output_lufs=-16.,output_peak=-1.25,
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            manifest[song+"/"+mode] = dict(versions=versions)
    (folder/"验收.json").write_text(json.dumps(manifest),"utf8")


@contextmanager
def serve():
    with web.Studio(0) as instance:
        thread = Thread(target=instance.serve_forever,args=(.02,),daemon=True)
        thread.start()
        try:
            yield instance
        finally:
            instance.shutdown()
            thread.join(5)


@pytest.fixture
def studio(recordings, monkeypatch):
    monkeypatch.setattr(web.Studio,"device",lambda self:None)
    with serve() as instance:
        yield instance


def request(server,path,*,method="GET",headers=None,data=None):
    opts = {"Origin":server.url,"X-Studio":"1"}
    opts.update(headers or {})
    c = HTTPConnection(*server.server_address, timeout=10)
    try:
        c.request("POST" if data is not None else method,path,
                  json.dumps(data) if data is not None else None,opts)
        r = c.getresponse()
        return r.status,r.headers,r.read()
    finally:
        c.close()


def test_player_pages_archive_and_deeplinks(studio):
    assert json.loads(request(studio,"/api/about")[2])["studio09"]
    status,headers,_ = request(studio,"/listen?song=1&at=4")
    assert status==308 and headers["Location"]=="/listen/?song=1&at=4"
    assert request(studio,"/compare")[2]==(web.WEB/"compare.html").read_bytes()
    for route,filename in seven.PAGES.items():
        status,headers,data = request(studio,"/listen"+route)
        assert status==200 and data==(web.WEB/filename).read_bytes()
        assert headers["Cache-Control"]=="no-store"
    for route in ("audio/2/E_dry.wav","audio/0/e_dry.wav","audio/0/E_fake.wav",
                  "audio/1/../0/E_mix.wav","audio/1/E_mix.wav/","audio/../audio/0/F_dry.wav",
                  "trial/"+"a"*32+"/1_mix.wav","%2e%2e/cover.svg","audio/0/stats.json"):
        assert request(studio,"/listen/"+route)[0]==404
    assert request(studio,"/listen/",headers={"Sec-Fetch-Site":"cross-site"})[0]==403


def test_studio_audio_and_revisions(studio,recordings):
    for path in recordings.glob("*/*.wav"):
        url = "/listen/audio/"+path.relative_to(recordings).as_posix()
        status,h,data = request(studio,url)
        assert status==200 and h["Content-Type"]=="audio/wav" and data==path.read_bytes()
        assert h["X-Audio-Revision"] and h["Accept-Ranges"]=="bytes"
        status,h,chunk = request(studio,url,headers={"Range":"bytes=10-49"})
        assert status==206 and chunk==data[10:50]
        assert h["Content-Range"]==f"bytes 10-49/{len(data)}"
        assert request(studio,url,method="HEAD")[2]==b""
        assert request(studio,url,headers={"Range":"bytes=-16"})[2]==data[-16:]
        assert request(studio,url,headers={"Range":"bytes=300-1"})[0]==416
    changed = recordings/"1"/"C_dry.wav"
    os.utime(changed,(100000,100000))
    assert request(studio,"/listen/audio/1/C_dry.wav")[0]==409


def test_archived_session_cannot_reveal_current(studio,recordings):
    previous = recordings.parents[1]/"架构07"/"试听"
    assert request(studio,"/listen07")[1]["Location"]=="/listen07/"
    assert request(studio,"/listen07/")[0]==200
    assert request(studio,"/listen/audio/0/F_mix.wav")[0]==404
    assert request(studio,"/listen07/audio/0/C_mix.wav")[0]==404
    token = json.loads(request(studio,"/api/listen07/start",data={"song":0})[2])["token"]
    assert request(studio,"/listen/trial/"+token+"/1_mix.wav")[0]==404
    assert request(studio,"/api/listen/reveal",data={"token":token})[0]!=200
    order = json.loads(request(studio,"/api/listen07/reveal",data={"token":token})[2])["order"]
    assert sorted(order)==["E","F"]
    for i,v in enumerate(order,1):
        path = f"/listen07/trial/{token}/{i}_mix.wav"
        assert request(studio,path)[2]==(previous/"0"/f"{v}_mix.wav").read_bytes()


@pytest.mark.parametrize("reverse",(0,1))
def test_blind_session_same_assignment_between_modes(studio,recordings,monkeypatch,reverse):
    monkeypatch.setattr(seven.secrets,"randbits",lambda n:reverse)
    assert request(studio,"/api/listen/start",data={"song":1},headers={"X-Studio":""})[0]==403
    status,_,data=request(studio,"/api/listen/start",data={"song":1})
    assert status==200
    result=json.loads(data)
    assert set(result)=={"token"}
    token=result["token"]
    revision=set()
    samples={}
    for mode in ("dry","mix"):
        for slot in (1,2):
            path=f"/listen/trial/{token}/{slot}_{mode}.wav"
            status,h,data=request(studio,path)
            assert status==200 and "Content-Disposition" not in h
            revision.add(h["X-Audio-Revision"])
            samples[mode,slot]=data
            assert request(studio,path,headers={"Range":"bytes=40-55"})[2]==data[40:56]
    assert len(revision)==1
    assert request(studio,"/api/listen/reveal",data={"token":"invalid"})[0]==400
    status,_,data=request(studio,"/api/listen/reveal",data={"token":token})
    order=json.loads(data)["order"]
    assert status==200 and order==list("CE" if reverse else "EC")
    for (mode,slot),audio in samples.items():
        assert audio==(recordings/"1"/f"{order[slot-1]}_{mode}.wav").read_bytes()


@pytest.mark.parametrize("damage",("missing","renamed","levels","frames","corrupt","peak"))
def test_incomplete_delivery_never_decodes(studio,recordings,damage):
    manifest = recordings/"验收.json"
    audio = recordings/"0"/"C_mix.wav"
    if damage=="missing":
        manifest.unlink()
    elif damage=="renamed":
        audio.replace(audio.with_suffix(".old"))
    elif damage=="corrupt":
        with audio.open("r+b") as f:
            f.seek(100)
            f.write(b"bad")
    else:
        data=json.loads(manifest.read_text("utf8"))
        field={"levels":"output_lufs","frames":"frames","peak":"output_peak"}[damage]
        data["0/mix"]["versions"]["C"][field]=1
        manifest.write_text(json.dumps(data),"utf8")
    assert request(studio,"/api/listen/start",data={"song":0})[0]==409
    assert request(studio,"/listen/audio/1/E_dry.wav")[0]==409
    assert request(studio,"/")[0]==200


@pytest.mark.skipif(not os.environ.get("ARCH_BROWSER"),reason="optional headless browser test")
def test_studio_blind_playback(studio):
    script=Path(__file__).with_name("listen08_browser.js")
    subprocess.run(["node",str(script),studio.url+"/listen/"],check=True,timeout=100)
    subprocess.run(["node",str(script),studio.url+"/listen07/"],check=True,timeout=100)
