"""Studio G uses only generated test tones and per-test loopback ports."""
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
from training.listen11 import PAIRS, SONGS, EXTRA_SONGS


def send(server, path, payload=None, **extra):
    client = HTTPConnection(*server.server_address, timeout=12)
    headers = {"Origin":server.url,"X-Studio":"1",**extra}
    try:
        if payload is None:
            client.request("GET",path,headers=headers)
        else:
            client.request("POST",path,json.dumps(payload),headers)
        response = client.getresponse()
        return response.status,response.headers,response.read()
    finally:
        client.close()


@pytest.fixture
def studio(tmp_path,monkeypatch):
    monkeypatch.setattr(web,"TRAIN",tmp_path)
    monkeypatch.setattr(web.Studio,"device",lambda self:None)
    with web.Studio(0) as server:
        thread = Thread(target=server.serve_forever,args=(.02,),daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(5)


def album(root,titles,browser=False,extra=False):
    manifest = {}
    for i,title in enumerate(titles):
        (root/str(i)).mkdir(parents=True)
        seconds = 10+i if browser else 1+i
        if extra and i and browser:
            seconds=38
        x = np.arange(44100*seconds)*2*np.pi/44100
        for kind in ("dry","mix"):
            arms = {}
            for v,f in (("E",330),("G",440),("G2",550)):
                if kind=="dry" and v=="G2":
                    continue
                y = np.sin(x*(f+100*i+15*extra))*(.06 if kind=="dry" else .04)
                name = f"{i}/{v}_{kind}.wav"
                sf.write(root/name,np.column_stack([y,y]),44100,subtype="PCM_24")
                arms[v] = dict(frames=len(y),file=name,sha256=hashlib.sha256((root/name).read_bytes()).hexdigest(),
                               output_peak=-1.2,output_lufs=-16.)
            manifest[f"{i}/{kind}"] = dict(title=title,seconds=seconds,pitch=7,frames=len(x),spread=0.,
                                           target_lufs=-16.,versions=arms,status=dict(technical_passed=True,
                                           accepted=False,score_passed=False,score_reasons=["secret"]))
    (root/"验收.json").write_text(json.dumps(manifest),"utf8")
    return root


@pytest.fixture
def recordings(tmp_path,request):
    return album(tmp_path/"架构11"/"试听",SONGS,request.node.name=="test_g_browser")


@pytest.fixture
def extra_recordings(tmp_path,request):
    return album(tmp_path/"架构11"/"加测"/"试听",EXTRA_SONGS,request.node.name=="test_g_browser",True)


def test_entry_and_no_leaked_names(studio):
    assert json.loads(send(studio,"/api/about")[2])["studio11"] is True
    assert json.loads(send(studio,"/api/about")[2])["studio11extra"] is True
    assert json.loads(send(studio,"/api/listen11/extra")[2])=={"ready":False}
    assert json.loads(send(studio,"/api/listen11/available")[2])=={"ready":False}
    status,headers,_ = send(studio,"/listen11?song=1&mode=model")
    assert status==308 and headers["Location"]=="/listen11/?song=1&mode=model"
    for r in ("/listen11/","/listen11/seven_compare.js","/shore.svg","/friends.svg","/listen/","/listen07/"):
        assert send(studio,r)[0]==200
    for r in ("audio/0/E_mix.wav","audio/1/G2_mix.wav","0/G_mix.wav","status.json","trial/../0/E_dry.wav",
              "trial/"+"f"*32+"/1_mix.wav","trial/"+"0"*32+"/0_dry.wav","trial/"+"0"*32+"/1_mix.wav/"):
        assert send(studio,"/listen11/"+r)[0]==404
    assert send(studio,"/api/listen11/start",{"song":1})[0]==409
    assert send(studio,"/api/listen11/start",{"song":1},**{"X-Studio":""})[0]==403


@pytest.mark.parametrize("mode",list(PAIRS))
def test_g_pairs(mode,studio,recordings,extra_recordings):
    assert json.loads(send(studio,"/api/listen11/available")[2])=={"ready":True}
    assert json.loads(send(studio,"/api/listen11/extra")[2])=={"ready":True}
    for song in (0,1,2,3):
        payload = dict(song=song,mode=mode)
        status,_,data = send(studio,"/api/listen11/start",payload)
        assert status==200 and list(json.loads(data))==["token"]
        token = json.loads(data)["token"]
        assert send(studio,"/api/listen/reveal",{"token":token})[0]==400
        assert send(studio,"/listen07/trial/"+token+"/1_mix.wav")[0]==404
        outputs = {}
        revisions = set()
        for slot in (1,2):
            for kind in ("dry","mix"):
                route=f"/listen11/trial/{token}/{slot}_{kind}.wav"
                status,headers,body=send(studio,route)
                if kind=="dry" and mode=="compression":
                    assert status==404
                    continue
                assert status==200 and "Content-Disposition" not in headers and headers["Cache-Control"]=="no-store"
                revisions.add(headers["X-Audio-Revision"])
                outputs[slot,kind]=body
                sliced=send(studio,route,Range="bytes=0-43")
                assert sliced[0]==206 and sliced[2]==body[:44]
        assert len(revisions)==1
        result=json.loads(send(studio,"/api/listen11/reveal",{"token":token})[2])
        assert list(result)==["order"] and sorted(result["order"])==sorted(PAIRS[mode])
        for (slot,kind),body in outputs.items():
            arm=result["order"][slot-1]
            if kind=="dry" and arm=="G2":
                arm="G"
            album_root=extra_recordings if song>=2 else recordings
            assert body==(album_root/f"{song%2}/{arm}_{kind}.wav").read_bytes()


def test_g_extra_failure_is_independent(studio,recordings,extra_recordings):
    token,other=[json.loads(send(studio,"/api/listen11/start",{"song":s})[2])["token"] for s in (1,3)]
    (extra_recordings/"1/G2_mix.wav").write_bytes(b"changed")
    assert json.loads(send(studio,"/api/listen11/extra")[2])=={"ready":False}
    assert send(studio,f"/listen11/trial/{other}/1_mix.wav")[0]==409
    assert send(studio,"/api/listen11/reveal",dict(token=other))[0]==400
    assert send(studio,"/api/listen11/start",dict(song=2))[0]==409
    assert send(studio,"/api/listen11/start",dict(song=4))[0]==409
    assert send(studio,f"/listen11/trial/{token}/1_mix.wav")[0]==200
    assert send(studio,"/api/listen11/reveal",dict(token=token))[0]==200
    assert json.loads(send(studio,"/api/listen11/available")[2])=={"ready":True}


@pytest.mark.parametrize("field",["technical","path","hash","peak","lufs","title","pitch","missing","schema"])
def test_unverified_audio_falls_back(field,studio,recordings):
    manifest=recordings/"验收.json"
    rows=json.loads(manifest.read_text("utf8"))
    row=rows["0/mix"]
    arm=row["versions"]["G2"]
    if field=="technical":
        row["status"]["technical_passed"]=False
    elif field=="path":
        arm["file"]="../0/G2_mix.wav"
    elif field=="hash":
        arm["sha256"]="e"*64
    elif field=="peak":
        arm["output_peak"]=-.9
    elif field=="lufs":
        arm["output_lufs"]=-15.97
    elif field=="title":
        row["title"]="普通朋友"
    elif field=="pitch":
        row["pitch"]=5
    elif field=="missing":
        del row["versions"]["G2"]
    elif field=="schema":
        rows["1/dry"]=[]
    manifest.write_text(json.dumps(rows),"utf8")
    assert json.loads(send(studio,"/api/listen11/available")[2])=={"ready":False}
    status,_,error=send(studio,"/api/listen11/start",{"song":1})
    assert status==409 and b"secret" not in error and b".wav" not in error
    assert send(studio,"/listen/")[0]==200


def test_trial_invalidated_if_one_delivery_changes(studio,recordings):
    for body in ({"song":True},{"song":-1},{"song":1,"mode":"E"},{"song":0,"mode":{}}):
        assert send(studio,"/api/listen11/start",body)[0]==409
    token=json.loads(send(studio,"/api/listen11/start",{"song":0})[2])["token"]
    (recordings/"1/G2_mix.wav").write_bytes(b"changed")
    assert send(studio,f"/listen11/trial/{token}/1_mix.wav")[0]==409
    assert send(studio,"/api/listen11/reveal",dict(token=token))[0]==400
    assert json.loads(send(studio,"/api/listen11/available")[2])=={"ready":False}


@pytest.mark.skipif(not os.environ.get("ARCH_BROWSER"),reason="optional headless browser test")
def test_g_browser(studio,recordings,extra_recordings):
    script=Path(__file__).with_name("listen11_browser.js")
    subprocess.run(["node",str(script),studio.url+"/listen11/"],check=True,timeout=100)
