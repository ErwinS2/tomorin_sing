import numpy as np
from training.vocal_screen import regions,LOW,LO,FIRM,AIR,TRANS


def series(hz):
    p=np.full(120,float(hz))
    return dict(f0=p,alt=p.copy(),conf=np.ones_like(p),corr=np.full_like(p,.99),
                db=np.zeros_like(p),noise=np.full_like(p,-39),share=np.full_like(p,-14))


def test_unvoiced_and_octave_disagreement_cannot_count_as_low_or_air():
    for p in [series(0),series(195)]:
        p["alt"]*=2
        tags,_,q,hz=regions(p)
        assert LOW not in tags and AIR not in tags and LO not in tags
        assert q["confirmed_f0_s"]==0 and hz is None


def test_low_paired_and_spot_bounds():
    x=series(230)
    tags,spots,q,hz=regions(x)
    assert LOW in tags and LO in tags and FIRM in tags
    assert q["below_c4_s"]==1.2 and hz==230
    assert all(0<=a["start"]<a["end"]<=1.2 for a in spots)
    x["db"][:]=-60
    assert regions(x)[2]["low_s"]==0


def test_high_frequency_noise_needs_a_continuous_voiced_candidate():
    x=series(410)
    x["db"][:50]=-13
    x["corr"][:50]=.85
    x["noise"][:50]=-15
    assert {AIR,TRANS}.issubset(regions(x)[0])
    x["f0"][:50]=0
    assert AIR not in regions(x)[0]
