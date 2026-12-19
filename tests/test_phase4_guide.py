"""A lead may survive karaoke extraction but not stereo dereverberation."""
import numpy as np
import pytest
from training import phase4_guide as guide


def test_collapse_or_pitch_loss_triggers_retry():
    base=dict(rms=.1,voiced_s=12.)
    assert guide.damaged(base,dict(rms=.001,voiced_s=12.))
    assert guide.damaged(base,dict(rms=.1,voiced_s=.35))
    assert not guide.damaged(base,dict(rms=.085,voiced_s=11.))


def test_repair_preserves_stereo_backing_and_quarantines_failed_stem(tmp_path,monkeypatch):
    main=np.column_stack([np.sin(np.arange(400)*.1),.3*np.sin(np.arange(400)*.103)]).astype("f")
    broken=.01*main
    saved={}
    monkeypatch.setattr(guide,"SR",10)
    monkeypatch.setattr(guide.src,"folder",lambda i:tmp_path)
    monkeypatch.setattr(guide.src,"load",lambda i:({"stems":{"dry":guide.pcm(broken)}},{"lead":main,"dry":broken}))
    monkeypatch.setattr(guide,"check",lambda x:dict(voiced_s=13.,rms=float(x.std())))
    monkeypatch.setattr(guide,"separate_stage",lambda x,*_:x*.9)
    monkeypatch.setattr(guide,"save",lambda p,x:saved.update({p:x.copy()}))
    monkeypatch.setattr(guide.src,"_read_wav",lambda p:saved[p])
    with pytest.raises(ValueError):
        guide.load(6)
    guide.repair(6)
    meta,result=guide.load(6)
    assert result["lead"] is main and meta["guide_check"]["channel"]==0
    np.testing.assert_allclose(result["dry"][:,0],.9*main[:,0])
    np.testing.assert_array_equal(result["dry"][:,0],result["dry"][:,1])
    assert meta["stems"]["dry"]==guide.pcm(result["dry"])
    assert meta["guide_check"]["source"]["dry"]==guide.pcm(broken)
    saved[tmp_path/"checked.wav"]*=.5
    with pytest.raises(ValueError):
        guide.load(6)
