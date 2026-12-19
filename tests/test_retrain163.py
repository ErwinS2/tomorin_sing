"""CPU guards for the optional coverage policy, frozen profiles and shared features."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import assets
from cover import voice
from training.window_history import WindowHistory
from training.select163 import choose
from sing import args_for


def test_dev_selection_includes_four_equally_weighted_songs():
    from training import select163
    titles = ("安静", "搁浅", "可惜没如果", "茜")
    observations = []
    for title in titles:
        value = 100 if title == "可惜没如果" else 0
        pitch = dict(all=dict(within_50_cents_pct=value, detected_pct=100),
                     upper_decile=dict(within_50_cents_pct=value))
        observations.append(dict(title=title, pitch=pitch, speaker=value/100))
    result = select163.summary(observations)
    assert result["pitch_score"] == pytest.approx(25)
    assert result["cosine"] == pytest.approx(.25)
    with pytest.raises(ValueError):
        select163.summary([r for r in observations if r["title"] != "可惜没如果"])


def test_nonoverlap_shadow_and_restore():
    h=WindowHistory(32)
    for _ in range(2):
        h.start_batch()
        h.register(Path("x.npz"), 300, 11, 100)
        selected=h.select(torch.tensor([.5]),torch.tensor([69]))
        assert selected.item() in range(69)
    assert h.summary()==dict(clips=1,frames=300,draws=2,covered=64,uniform=32)
    assert not bool(h.rows["x.npz"][:,:11].any())
    assert not bool(h.rows["x.npz"][:,111:].any())
    restored=WindowHistory(32,h.state())
    for cur in [h,restored]:
        cur.start_batch()
        cur.register(Path("x.npz"),300,0,300)
        cur.select(torch.tensor([.727]),torch.tensor([269]))
    assert np.array_equal(h.rows["x.npz"],restored.rows["x.npz"])


def test_small_uniform_fraction_and_crop_bounds():
    h=WindowHistory(32)
    h.start_batch()
    h.register(Path("x.npz"), 96, 0, 96)
    for i in range(3):
        assert h.select(torch.tensor([.001]),torch.tensor([65])).item()==0
    assert h.summary()["covered"]==32
    with pytest.raises(ValueError):
        h.register(Path("x.npz"),96,41,80)
    with pytest.raises(ValueError):
        h.select(torch.tensor([.2]),torch.tensor([64]))


def test_selection_pitch_guard_and_voice_tie():
    options={"a":dict(pitch_score=90,cosine=.57),
             "b":dict(pitch_score=89.7,cosine=.59),
             "c":dict(pitch_score=89.1,cosine=.83)}
    assert choose(options,list(options))=="b"
    options["a"]["cosine"]=.589
    assert choose(options,list(options))=="a"


@pytest.mark.parametrize("value",["-0.1","nan","1.1","inf"])
def test_invalid_noise(value):
    with pytest.raises(SystemExit):
        args_for(["guide.wav","--noise-scale",value])


def test_studio_snapshot_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(assets,"ROOT",tmp_path)
    root=tmp_path/"训练记录"/"新训163"
    repo=root/"模型"
    repo.mkdir(parents=True)
    for f in ["best.pth","control.pth","voice.index"]:
        (repo/f).write_bytes(f.encode())
    info=dict(models={k:dict(sha256=assets.digest(repo/f),epoch=e)
                  for k,f,e in [("fresh","best.pth",15),("tune","control.pth",4)]},
              index=assets.digest(repo/"voice.index"),
              profile=dict(phrasing=True,noise_scale=.45,synthesis_seed=2026),
              base=dict(phrasing=False,noise_scale=.66666,synthesis_seed=2026))
    with pytest.raises(ValueError):
        assets.published_voice("trained163")
    (root/"选定.json").write_text(json.dumps(info),"utf8")
    assert assets.published_voice("trained163")== (15,.45)
    assert assets.published_voice("raw163")== (15,.66666)
    assert assets.published_voice("tuned163")== (4,.66666)
    (repo/"voice.index").write_bytes(b"changed")
    with pytest.raises(ValueError):
        assets.published_voice("trained163")


def test_voice_protection_does_not_contaminate_shared_cache(monkeypatch):
    from cover import phrasing
    monkeypatch.setattr(phrasing,"refine",lambda x,y:(y.copy(),{"filled_frames":0}))
    monkeypatch.setattr(phrasing,"protect",lambda x,y:np.full_like(y,.75))
    monkeypatch.setattr(voice,"resample",lambda x,a,b:x)
    seen=[]
    class Synth:
        def infer(self,feats,lengths,coarse,continuous,spk,noise_scale=.66666):
            seen.append((float(feats[0,0,0]),noise_scale))
            return (torch.zeros(1,1,feats.size(1)*400),)
    class Encoder:
        def __call__(self,x):
            return SimpleNamespace(last_hidden_state=torch.zeros(1,x.size(1)//320-1,768))
    class Match:
        def blend(self,features,f0,rate):
            return features+1
    loaded=(Encoder(),Synth(),40000,Match())
    cache={}
    for mode in [False,True,False]:
        plan=dict(rvc_semitones=5,phrasing=mode,noise_scale=.45 if mode else .66666)
        voice.convert(np.zeros(16000,dtype="f"),np.full(100,330,dtype="f"),[0,100],plan,
                      "cpu",.52,40000,lambda *_:None,loaded=loaded,feature_cache=cache)
        if mode:
            assert plan["phrase_stats"]["protected_frames"]==100
    assert seen==[(1.,.66666),(.75,.45),(1.,.66666)]
