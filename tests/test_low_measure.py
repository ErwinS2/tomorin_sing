import numpy as np
import pytest
from training.low_measure import interval,characterize
from training.low_match import overlap
from training.low_catalog import old_times,classify
from training.low_scan import shortlist


def voiced(n=70,hz=247.0):
    return dict(f0=np.full(n,hz,dtype=float),alt=np.full(n,hz,dtype=float),
                conf=np.ones(n),db=np.full(n,-3.),corr=np.ones(n))


def test_interval_checks_both_estimates_and_excludes_quiet_frames():
    d=voiced()
    assert interval(d)["frames"]==70
    for k,v in (("alt",263),("alt",231),("f0",261.63),("conf",.69),("corr",.81),("db",-23)):
        modified={**d,k:np.full(70,v)}
        assert interval(modified) is None
    assert interval(voiced(49)) is None
    assert interval(voiced(50))["voiced_s"]==.50
    assert interval(voiced(hz=261.63)) is None


def test_interval_handles_endpoints_gaps_and_coverage():
    d=voiced()
    d["corr"][34:36]=0
    take=interval(d)
    assert take["start"]==0 and take["end"]==.70 and take["voiced_s"]==.68
    d["corr"][33]=0
    assert interval(d) is None
    d=voiced()
    d["corr"][::5]=0
    assert interval(d) is None


def test_sliding_search_excludes_slides_and_large_pitch_steps():
    d=voiced(80)
    for k in ("f0","alt"):
        d[k][:20]=201
    s=interval(d)
    assert s["frames"]>=60 and s["hz"]==247 and s["span_cents"]<=120
    for k in ("f0","alt"):
        d[k][:40]=201
    assert interval(d) is None


def test_spectrum_and_gain_compensation():
    rate=44100
    t=np.arange(rate)/rate
    y=np.sin(2*np.pi*247*t)+.5*np.sin(2*np.pi*494*t)
    s=interval(voiced(90))
    result=characterize(y,rate,s)
    assert result["dynamic_db"]<1
    assert 99<result["low_band_pct"]<=100
    assert characterize(y*.1,rate,s)==result


def test_candidates_are_pitched_and_sustained():
    p=np.r_[np.zeros(50),np.full(100,247.),np.zeros(50),np.full(25,210.),np.full(50,350.)]
    assert shortlist(p)==[dict(start=.5,end=1.5,hz=247)]


def test_short_overlap_matches_even_when_context_and_volume_differ():
    rng=np.random.default_rng(9)
    a=rng.normal(size=15000)
    b=rng.normal(size=20500)
    b[600:9600]=a[:9000]*.4
    a=a/np.linalg.norm(a)
    b=b/np.linalg.norm(b)
    assert overlap(a,b)>.999
    assert overlap(a,np.zeros_like(b))==0
    assert overlap(a,b[::-1])<.1
    with pytest.raises(ValueError):
        overlap(a,b[:600])


def test_offset_and_duplicate_handling():
    old=[dict(id="R091",song_source="https://www.bilibili.com/video/BV1sF4m1K7rQ/?p=1",
              start=14.81,end=18.08)]
    row=dict(stem="BV1Vi4y1z7vu_14_32_dry.wav",start=17.5,end=19.5)
    assert old_times(row,old)==["R091"]
    assert not old_times(dict(row,start=19.772,end=21.),old)
    assert not old_times(dict(row,stem="another_1_2.wav"),old)


def test_quality_flags_override_audition_preference(monkeypatch):
    monkeypatch.setattr("training.low_catalog.read",lambda p:dict(uploader="上传者"))
    row=dict(stem="X_1_5_dry.wav",sha256="f",kind="mix",listen="x.wav",start=1,end=5,
             low=interval(voiced()),measurements=dict(reject=[]))
    n=dict(grade="a",reason="test",vowel="う")
    match=dict(sha256="f",peak=.15,part_peak=.28,part_nearest="T003")
    def label(r,m):
        return classify(r,n,[],m,{"X":"Test"})["status"]
    assert label(row,match)=="优先复核"
    for k,v in [("peak",.96),("part_peak",.80)]:
        assert label(row,dict(match,**{k:v}))=="隔离待核"
    assert label(dict(row,measurements=dict(reject=["弱周期"])),match)=="隔离待核"
    assert label(dict(row,low=None),match)=="隔离待核"
