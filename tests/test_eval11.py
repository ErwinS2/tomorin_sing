"""CPU-only tests of G selection and dry score gates, using synthetic audio and metadata."""
from copy import deepcopy
import json

import numpy as np
import pytest

from training import eval11 as e, quality11 as q, report11 as r


def waveform(shift=0, consonant=.07, lag=0., beat=.24):
    t = np.arange(round(44100*3.5))/44100
    f = 420+np.floor(t/beat)%4*42
    a = t%beat
    env = np.clip(np.minimum(a-.055,beat-.02-a)*120,0,1)
    y = (.15*np.sin(2*np.pi*f*t*2**(shift/12))*env+
         consonant*np.sin(2*np.pi*6000*t)*np.exp(-.5*((a-.04-lag)/.008)**2))
    return y.astype("f"),f[::441]


def test_fixed_support_rapid_diction_and_missing_timbre():
    guide,hz = waveform()
    panel = q.prepare(guide,hz,0)
    same = q.evaluate(panel,guide)
    assert panel.edge_kind == "C5"
    assert same["counts"]["rapid_ms"] == same["counts"]["timing_ms"] > 5
    assert same["errors"]["high_not_hit_pct"] == 0.
    assert same["errors"]["rapid_ms"] == 0.
    assert same["errors"]["light_loss_pct"] is None
    with pytest.raises(ValueError,match="light_loss_pct"):
        q.points(same["errors"])
    weak = q.evaluate(panel,waveform(consonant=.01,lag=.006)[0])
    q.comparable(same,weak)
    assert weak["errors"]["weak_or_lost_pct"] > 50.
    assert weak["errors"]["rapid_ms"] > 3.
    assert weak["errors"]["onset_excess_db"] > 5.
    assert weak["legacy"] == q.legacy.evaluate(guide,hz,waveform(consonant=.01,lag=.006)[0],0)
    json.dumps(weak,allow_nan=False)
    with pytest.raises(ValueError,match="干声为空"):
        q.evaluate(panel,guide*0)
    with pytest.raises(ValueError,match="数量不一致"):
        q.evaluate(panel,guide[:-1])
    weak["masks"]["stable"] = ""
    with pytest.raises(ValueError,match="支持集"):
        q.comparable(same,weak)


def test_shifted_pitch_soft_loss_and_gain():
    guide,hz = waveform()
    target,_ = waveform(shift=7)
    panel = q.prepare(guide,hz,7)
    good = q.evaluate(panel,target)
    quiet = q.evaluate(panel,target*.5)
    wrong = q.evaluate(panel,guide)
    cut = target.copy()
    cut[:int(.6*44100)] = 0.
    lost = q.evaluate(panel,cut)
    assert not set(q.RECONSTRUCTION) & set(good["errors"])
    assert good["errors"]["high_not_hit_pct"] < 20 < wrong["errors"]["high_not_hit_pct"]
    assert good["errors"]["soft_loss_db"] < lost["errors"]["soft_loss_db"]
    assert good["errors"]["rapid_ms"] < lost["errors"]["rapid_ms"]
    assert good["errors"]["not_hit_pct"] == quiet["errors"]["not_hit_pct"]
    assert good["spectral"] == pytest.approx(quiet["spectral"],abs=.01)


def test_harmonic_exclusion_and_bright_peaks():
    t = np.arange(44100)/44100
    frames = np.arange(8,90,4)
    f0 = np.full(100,400.)
    def power(hz):
        y = .16*np.sin(2*np.pi*400*t)+.18*np.sin(2*np.pi*hz*t)
        return q._spectral(y,frames,f0)
    assert power(6200)["residue_p90_db"] > power(6000)["residue_p90_db"]+10.
    assert power(3200)["edge_p90_db"] > power(6000)["edge_p90_db"]+10.


def test_nonnegative_complete_terms_and_held_contribution():
    errors = {k:0. for k in q.TERMS}
    assert q.points(errors)["score"] == 100.
    assert sum(q.TERMS[k][1] for k in q.RECONSTRUCTION) == 23
    ref = dict(errors)
    for field in q.RECONSTRUCTION:
        ref[field] = 1.e6
    assert q.song_points({"errors":errors},{"shifts":{"0":ref}})["score"] == 77.
    for bad in (float("inf"),float("nan"),-1.,None):
        with pytest.raises(ValueError):
            q.points(dict(errors,not_hit_pct=bad))


def fake_clips():
    out = []
    for idx,label in enumerate(sorted(q.hold07.IDS)):
        for shift in (0,7):
            keys = [k for k in q.TERMS if shift==0 or k not in q.RECONSTRUCTION]
            out.append(dict(id=label,shift=shift,source_sha256=str(idx//2),errors={k:idx+shift for k in keys},
                            counts={k:idx+1 for k in keys},legacy={"onsets":dict(eligible=3,weak=0,strong=1,
                                                                              lost=0,untimed=0)}))
    return out


def test_balanced_references_and_pooled_counts():
    rows = fake_clips()
    stats = q.summary(rows)
    expected = (2./3 + (2*3+3*4)/7)/2
    assert stats["errors"]["body_mae_db"] == pytest.approx(expected)
    assert stats["errors"]["soft_loss_db"] == pytest.approx(expected+3.5)
    assert stats["counts"]["7"]["soft_loss_db"] == 10
    assert stats["counts"]["7"]["body_mae_db"] == 0
    assert stats["onsets"]["eligible"] == 24
    with pytest.raises(ValueError):
        q.summary(rows[:-1])
    for row in rows:
        row["counts"]["rapid_ms"] = 0
    with pytest.raises(ValueError,match="rapid_ms"):
        q.summary(rows)


def test_selection_strict_gates_and_tie_break():
    a = q.summary(fake_clips())
    b = deepcopy(a)
    b["onsets"]["weak"] += 1
    assert q.hold_check(a,b)["passed"]
    b["onsets"]["weak"] += 1
    assert not q.hold_check(a,b)["passed"]
    b["onsets"]["lost"] += 1
    assert len(q.hold_check(a,b)["reasons"]) == 2
    rows = [dict(epoch=j,summary=dict(score=score),check=dict(reasons=["lost"]*fail))
            for j,score,fail in zip(e.EPOCHS,(74,74,90,81,79),(0,0,2,1,1))]
    assert e.rank(rows)["epoch"] == 10
    rows[0]["check"]["reasons"] = rows[1]["check"]["reasons"] = ["pitch"]
    assert e.rank(rows)["epoch"] == 25
    with pytest.raises(ValueError):
        e.rank(rows[:-1])


def test_weak_onset_is_a_veto_even_when_new_score_improves():
    g,hz = waveform()
    y,_ = waveform(7)
    item = q.evaluate(q.prepare(g,hz,7),y)
    summary = q.summary(fake_clips())
    item.update(q.song_points(item,summary))
    item["legacy"]["eligible"] = True
    for x in item["legacy"]["registers"]:
        x["n"] = 300
    other = deepcopy(item)
    assert q.song_check(item,other)["passed"]
    other["legacy"]["onsets"]["weak"] += 1
    other["score"] += 2.
    check = q.song_check(item,other)
    assert check["reasons"] == ["weak"] and check["delta"] == pytest.approx(2.)
    songs = []
    for i,title in enumerate(r.src.NAMES):
        old = q.legacy.compare(item["legacy"],other["legacy"])
        old["reference"]["guide_sha256"] = str(i)
        songs.append(dict(title=title,seconds=100.,E=item,G=other,legacy=old,check=check))
    agg = r.aggregate(songs,{"passed":True})
    assert not agg["check"]["passed"] and agg["check"]["gates"]["net_gain"]
    text = r.full_text(dict(**agg,songs=songs,selected=dict(epoch=15)))
    assert "偏弱字头数" in text and "保留 E" in text


def test_selection_and_sealed_results(tmp_path,monkeypatch):
    monkeypatch.setattr(e,"BASE",tmp_path)
    monkeypatch.setattr(e,"OUT",tmp_path/"hold")
    monkeypatch.setattr(e,"relative",lambda p:p.name)
    rows = fake_clips()
    for row in rows:
        row.update(sha256=row["id"],masks={},boundary="C5")
        row["legacy"]["reference"] = {}
    stamp = dict(seed=2026)
    def spec(group,epoch):
        return dict(group=group,epoch=epoch,steps=epoch*85,sha256=f"{group}-{epoch}",code={})
    monkeypatch.setattr(e,"_spec",spec)
    for group in ("E",*e.ARMS):
        for epoch in ((20,) if group=="E" else e.EPOCHS):
            result = dict(stamp=stamp,model=spec(group,epoch),clips=rows,summary=q.summary(rows))
            e.write(e._file(group,epoch),dict(result,integrity=e._hash(result)))
    selected = e.selection(stamp)
    assert selected["mixed"]["epoch"] == selected["real"]["epoch"] == 10
    assert len(selected["same_step"]) == 5
    assert "同步数" in r.selection_text(selected)
    path = tmp_path/"frozen.json"
    e.write(path,selected,freeze=True)
    with pytest.raises(ValueError,match="封存"):
        e.write(path,dict(selected,stamp={}),freeze=True)
    target = e._file("real",30)
    e.write(target,dict(e.read(target),integrity="altered"))
    with pytest.raises(ValueError):
        e.selection(stamp)


def test_checkpoint_receipt_rejects_wrong_corpus_and_step(tmp_path,monkeypatch):
    monkeypatch.setattr(e,"BASE",tmp_path)
    for name in ("f0G40k.pth","f0D40k.pth","manifest.json"):
        (tmp_path/name).write_text(name)
    monkeypatch.setattr(e.dataset,"MANIFEST",tmp_path/"manifest.json")
    monkeypatch.setattr(e,"verified",lambda name:tmp_path/name.split("/")[-1])
    home = tmp_path/"real"
    cfg = dict(group="real",real_only=True,parent=None,clips=174,data10=e.dataset.EXPECTED,
               index=e.dataset.EXPECTED["index_sha256"],audit=e.digest(e.dataset.MANIFEST),
               exports=list(e.EPOCHS),epochs=30,seed=2026,draws=255,batch=3,
               generator=e.digest(tmp_path/"f0G40k.pth"),discriminator=e.digest(tmp_path/"f0D40k.pth"))
    def save(cfg):
        e.write(home/"训练配置.json",cfg)
        e.write(home/"候选10.json",dict(epoch=10,steps=850,weights="real-model",
                                     config_sha=e.digest(home/"训练配置.json")))
    records = [dict(epoch=j,steps=j*85,coverage=dict(draws=255*j)) for j in range(1,12)]
    e.write(home/"进度.json",records)
    save(cfg)
    assert e._receipt("real",10,"real-model")["progress_sha256"] == e._hash(records[:10])
    with pytest.raises(ValueError,match="收据"):
        e._receipt("real",10,"other-model")
    save(dict(cfg,clips=253))
    with pytest.raises(ValueError,match="训练起点"):
        e._receipt("real",10,"real-model")
    save(cfg)
    records[2]["steps"] += 1
    e.write(home/"进度.json",records)
    with pytest.raises(ValueError,match="训练进度"):
        e._receipt("real",10,"real-model")
