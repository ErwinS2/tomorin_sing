import json
import pytest
import numpy as np
from training.blend15_metrics import analyze,aggregate
SR=44100

def voice(air=.054, shift=0, texture="light"):
    t = np.arange(SR*3) / SR
    voiced_air = (t >= .56) & (t < 1.45)
    upper = (t >= 1.9) & (t < 2.5)
    hz = np.where(upper[::441],440.,220.)
    angle = np.pi*2*np.where(upper,440.,220.)*t*2**(shift/12.)
    y = .27*np.sin(angle)+.17*np.sin(2*angle)+.08*np.sin(3*angle)
    rng = np.random.default_rng(11)
    y[voiced_air] *= .35
    y[voiced_air] += rng.normal(0,air,voiced_air.sum())
    if texture=="light":
        y[upper] = .103*np.sin(angle[upper])+.019*np.sin(2*angle[upper])
    if texture=="pure":
        y[upper] = .103*np.sin(angle[upper])
    if texture=="full":
        y[upper] = .062*np.sin(angle[upper])+.097*np.sin(2*angle[upper])
    return y.astype("f"),hz,t


def test_windows_do_not_follow_output_and_require_light_harmonic_balance():
    g,hz,_=voice()
    r=analyze(g,hz,{"W":g,"X":voice(.013)[0]},shift=0)
    assert r["counts"]=={"breathy":1,"light":1,"transition":2}
    def positions(a):
        return [(e["start_s"],e["end_s"],e["kind"]) for e in a["events"]]
    fixed=positions(r)
    assert all(left[1]<=right[0] for left,right in zip(fixed,fixed[1:]))
    assert fixed==positions(analyze(np.stack([g,g],axis=1),hz,{"X":g*0,"W":g*.2},shift=0))
    for texture in ["pure","full"]:
        other,_,_=voice(texture=texture)
        assert analyze(other,hz,{"W":g},shift=0)["counts"]["light"]==0


def test_restored_air_and_correct_direction_improve_tracking():
    g,hz,_=voice()
    result=analyze(g,hz,{"W":voice(.013)[0],"X":.35*g},shift=0)
    baseline=result["stats"]["W"]
    assert baseline["by_kind"]["breathy"]["air_mae_db"]>6.
    assert baseline["transition_mae_db"]>6.
    assert result["stats"]["X"]["air_mae_db"]<.01
    assert result["stats"]["X"]["transition_mae_db"]<.01
    assert len(result["spots"]["X"]["improved"])==3
    assert not result["spots"]["X"]["worse"]


def test_shift_octave_error_dropped_voice_and_persistent_tone():
    g,hz,t=voice()
    shifted=voice(shift=7)[0]
    report=analyze(g,hz,{"W":shifted,"up":voice(shift=19)[0],"zero":g*0})
    assert not report["stats"]["W"]["harmonic_risk"]
    assert not report["stats"]["W"]["tone_risk"]
    for key in ["up","zero"]:
        assert report["stats"][key]["new_harmonic"]>0
        assert not report["spots"][key]["improved"]
    assert report["stats"]["zero"]["grid_ppc"] is None
    contaminated=g+.047*np.sin(t*2*np.pi*3140)
    tone=analyze(g,hz,{"W":g,"X":contaminated},shift=0)
    assert tone["stats"]["X"]["new_tone"]>0
    assert tone["spots"]["X"]["worse"]


def test_periodic_grid_and_multisong_aggregation():
    g,hz,t=voice()
    pattern=np.tile(np.random.default_rng(5).normal(0,.04,441),len(hz))
    r=analyze(g,hz,{"W":g,"X":pattern},shift=0)
    assert r["stats"]["X"]["grid_ppc"]>.999
    assert r["stats"]["X"]["khz_ppc"]>.999
    assert abs(r["stats"]["W"]["grid_ppc"])<.4
    pooled=aggregate([r,json.loads(json.dumps(r,allow_nan=False))])
    assert pooled["stats"]["X"]["count"]==2*len(r["events"])
    assert pooled["stats"]["X"]["by_kind"]["light"]["grid_ppc"]>.999
    assert pooled["stats"]["X"]["air_mae_db"]==pytest.approx(r["stats"]["X"]["air_mae_db"])


def test_empty_groups_invalid_inputs_and_finite_json():
    g,hz,_=voice()
    result=analyze(g*0,hz,{"W":g,"X":g*0})
    assert not result["events"] and result["stats"]["W"]["air_mae_db"] is None
    json.dumps(result,allow_nan=False)
    for bad in [hz[:-4],hz*np.nan,-hz]:
        with pytest.raises(ValueError):
            analyze(g,bad,{"W":g})
    for waves in [{"X":g},{"W":g[:-1]},{"W":np.full_like(g,np.inf)}]:
        with pytest.raises(ValueError):
            analyze(g,hz,waves)
    with pytest.raises(ValueError):
        aggregate([result,dict(result,shift=12)])
