"""Two synthetic songs, ten real PCM24 exports. No VST, GPU or source recordings."""
import numpy as np
import pytest
import soundfile as sf

from training import publish11 as p
from training.sources07 import read,write


def _comp(pcm, safe):
    after = dict(weak_extra=0,lost_extra=0 if safe else 1,pitch_delta_pp=0.,
                 level_mae_increase_db=0.,body_max_abs_db=.01,risk_delta_db={},
                 spike_reduction_mean_db=.2,weak_reduction_p99_db=.1)
    before = dict(after,lost_extra=0)
    stage = dict(reduction_max_db=1.2,above_01_s=.02,grid_frames=1200)
    tests = dict(fast=p.audit.guards(before,stage),dual=p.audit.guards(after))
    return dict(reports=dict(dry=dict(pcm=pcm),K="K",K2="K2"),tests=tests,
                changes=dict(fast=before,dual=after),stage=stage,effective=True,passed=safe)


@pytest.fixture
def prepared(monkeypatch,tmp_path):
    monkeypatch.setattr(p,"BASE",tmp_path)
    monkeypatch.setattr(p,"AUDITION",tmp_path/"试听")
    monkeypatch.setattr(p.report11,"BASE",tmp_path)
    sealed = {k:dict(sha256=k,index_sha256=k+"index",epoch=20,steps=1700) for k in ("E","mixed")}
    songs,masters,refs = [],[],[]
    hz = np.full(120,315.,dtype="f")
    n = 44100*12//10
    t = np.arange(n)/44100
    plan = dict(rvc_semitones=7,voice_semitones=7,backing_semitones=7,vocal_post_semitones=0,
                synthesis_seed=2026,index_rate=.52,rvc_sample_rate=40000,phrasing=False,
                retrieval_mode="base",noise_scale=.66666)
    for i,title in enumerate(p.src.NAMES):
        folder = tmp_path/str(i)
        (folder/"dry").mkdir(parents=True)
        (folder/"mix").mkdir()
        guide = np.repeat(np.sin(2*np.pi*(350+60*i)*t)[:,None],2,axis=1).astype("f")
        refs.append(dict(guide=guide,hz=hz))
        write(folder/"source.json",dict(n=n,files=dict(band="J"+str(i))))
        source = p.digest(folder/"source.json")
        song = dict(i=i,title=title,seconds=n/44100,input=source,backing="J"+str(i),
                    check=dict(passed=i==0,reasons=["weak"] if i else []))
        for arm,key in (("E","E"), ("G","mixed")):
            path = folder/"dry"/(arm+".npy")
            model = sealed[key]
            dry = guide[:,0]*(.073 if arm=="E" else .111)
            np.save(path,dry)
            pcm = p.report11.q.legacy._sha(dry)
            row = dict(input=source,sha256=p.digest(path),frames=n,plan=plan,seed=2026,
                       guide=p.report11.q.legacy._sha(guide),pitch=p.report11.q.legacy._sha(hz),
                       pcm=pcm,device="cpu",model_sha256=key,index_sha256=model["index_sha256"],
                       epoch=20,steps=1700)
            write(path.with_suffix(".json"),row)
            sig = dict(pcm=pcm,device="cpu",sha256=row["sha256"],model=key,
                       manifest=p.digest(path.with_suffix(".json")))
            song[arm] = dict(signature=sig,legacy=dict(dry_sha256=pcm))
        mixes = {}
        for j,arm in enumerate(("E","G","G2")):
            path = folder/"mix"/(arm+".npy")
            y = guide*np.float32(.08-.02*j)
            if arm=="G2":
                y[n//2,0] = .78  # The third arm alone sets the target.
            np.save(path,y)
            row = dict(sha256=p.digest(path),source=source,band=song["backing"],
                       voice=song[arm[0]]["signature"]["sha256"],direct="K2" if j==2 else "K",
                       test=dict(passed=True,frames=n,lufs=-20.,dbtp=-1.2,rebuild_error=0.))
            if arm=="G2":
                row["compression"] = _comp(song["G"]["signature"]["pcm"],safe=(i==1))
            write(path.with_suffix(".json"),row)
            mixes[arm]=row
        songs.append(song)
        masters.append(mixes)
    scored = dict(songs=songs,check=dict(passed=False,reasons=["song_1"]))
    write(tmp_path/"整曲评分.json",scored)
    monkeypatch.setattr(p,"_scoring",lambda:(sealed,scored))
    monkeypatch.setattr(p.src,"load",lambda i:(refs[i],read(tmp_path/str(i)/"source.json")))
    def verified(i,arm,*,verify):
        assert verify
        return {k:v for k,v in masters[i].items() if k[0]==arm}
    monkeypatch.setattr(p.mix11,"mix",verified)
    return songs,masters


def test_exports_keep_failed_musical_gates_visible(prepared):
    from training.listen11 import validate
    values = p.publish()
    assert values == p.verify() == read(p.AUDITION/"验收.json")
    assert len(validate(p.BASE)[0]) == 10
    assert set(values)=={"0/dry","0/mix","1/dry","1/mix"}
    assert len(list(p.AUDITION.glob("*/*.wav")))==10
    for key,row in values.items():
        i,kind = key.split("/")
        assert row["title"] == p.src.NAMES[int(i)] and row["frames"] == 52920
        assert row["status"]["technical_passed"] and not row["status"]["accepted"]
        assert row["status"]["song_passed"] == (i=="0")
        assert row["status"]["compression_passed"] == (i=="1")
        assert not row["status"]["score_passed"] and row["spread"] <= .01
        assert set(row["versions"])==set(p.ARMS[kind])
        if kind=="mix":
            assert row["target_lufs"] < -20.
        for tag,item in row["versions"].items():
            assert item["file"] == f"{i}/{tag}_{kind}.wav"
            info = sf.info(p.AUDITION/item["file"])
            assert info.samplerate==44100 and info.subtype=="PCM_24" and info.channels==2
            assert abs(item["output_lufs"]-row["target_lufs"])<=.005 and item["output_peak"]<=-1.1
    with (p.AUDITION/"0"/"G2_mix.wav").open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError,match="指纹"):
        p.verify()


def test_technical_failure_is_not_auditionable(prepared):
    _,masters = prepared
    masters[1]["G"]["test"]["dbtp"] = -1.09999
    with pytest.raises(ValueError,match="技术"):
        p.publish()
    assert not p.AUDITION.exists()


def test_wrong_song_weight_or_double_compression_control_is_blocked(prepared):
    songs,masters = prepared
    songs[1]["G"]["signature"]["model"] = "wrong"
    with pytest.raises(ValueError,match="模型"):
        p.publish()
    songs[1]["G"]["signature"]["model"] = "mixed"
    masters[1]["G2"]["compression"]["reports"]["K"] = "control-changed"
    with pytest.raises(ValueError,match="双级"):
        p.publish()
    masters[1]["G2"]["compression"]["reports"]["K"] = "K"
    masters[1]["G2"]["compression"]["passed"] = False
    with pytest.raises(ValueError,match="压缩验收"):
        p.publish()
    assert not p.AUDITION.exists()


def test_audio_and_sidecar_must_stay_paired(prepared):
    name = p.BASE/"1"/"mix"/"G2.npy"
    np.save(name,np.load(name,allow_pickle=False)[:-1])
    with pytest.raises(ValueError,match="输入"):
        p.publish()
    assert not (p.AUDITION/"验收.json").exists()
