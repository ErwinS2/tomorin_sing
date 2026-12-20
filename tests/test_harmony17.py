import numpy as np
import pytest
from cover import harmony, music17, audio
from sing import args_for


def tone(hz, n=44100*3):
    return np.sin((np.arange(n)*2*np.pi*hz)/44100).astype("f")


def test_cli_routing(tmp_path):
    song=tmp_path/"song.wav"
    song.touch()
    args=[str(song),"--voice","adaptive","--pitch","7"]
    old=args_for(args)
    assert old.mix_mode=="ensemble" and not old.ai_harmony and old.literal_backing
    for obsolete in ("whole","fusion","classic","native","auto"):
        with pytest.raises(SystemExit):
            args_for(args+["--mix-mode",obsolete])
    new=args_for([*args,"--ai-harmony","--compress","--harmony-gain","-1.5"])
    assert new.mix_mode=="ensemble" and new.ai_harmony and new.harmony_gain==-1.5
    assert new.literal_backing and new.lead and new.dereverb
    for extra in (["--harmony-gain","1"],["--ai-harmony","--mix-mode","whole"],
                  ["--ai-harmony","--quality","seven"],["--ai-harmony","--harmony-gain","nan"]):
        with pytest.raises(SystemExit):
            args_for(args+extra)


def test_coherent_tail_and_noise_do_not_become_another_singer():
    lead=np.column_stack([tone(257)]*2)
    tail=lead*np.linspace(0,.5,len(lead),dtype="f")[:,None]
    for shift in (tail, -tail, np.column_stack([tone(182)]*2)*.0005):
        y,r=harmony.convert(lead+shift,lead,7,"cpu")
        assert not y.any() and not r["converted"] and not r["lanes"]


@pytest.mark.parametrize("stereo", [False,True])
def test_two_notes_are_not_averaged_and_rests_survive(monkeypatch,stereo):
    from cover import voice,v1_infer
    n=44100*7
    lead=np.column_stack([tone(229,n)]*2)*.24
    bg=np.column_stack([tone(351,n),tone(460 if stereo else 351,n)])*.12
    bg[:44100]=bg[-44100:]=0.
    bg[44100*2:44100*5]=0.
    calls=[]
    def analyze(x,dev,pitch):
        assert np.array_equal(x[:,0],x[:,1]) and pitch==7
        f=351. if not calls else 460.
        return None,np.full(len(x)//441,f),[0,len(x)//441],dict(voiced_seconds=2.,output_hz_p10_median_p90_estimate=[f]*3)
    def synth(v,x,hz,cuts,plan,dev,rate,guide,progress):
        assert rate==.52 and plan["rvc_semitones"]==7
        calls.append(hz[0])
        plan.update(architecture=dict(weights="fixture"),index_rate=rate)
        return tone(float(hz[0])*2**(7/12),len(guide))*.1
    monkeypatch.setattr(voice,"analyze",analyze)
    monkeypatch.setattr(voice,"clean",lambda:None)
    monkeypatch.setattr(v1_infer,"synthesize",synth)
    out,info=harmony.convert(lead+bg,lead,7,"cpu")
    assert info["converted"] and len(calls)==(2 if stereo else 1)
    assert np.isfinite(out).all() and out.shape==bg.shape
    assert not out[:44100//2].any() and not out[3*44100:4*44100].any()
    assert out[44100:2*44100].any() and out[5*44100:6*44100].any()
    assert stereo==bool(info.get("divergent_pitch_s",0.))


def test_bypass_and_reference_use_one_time_grid(monkeypatch):
    signal=np.column_stack([tone(146)]*2)*.1
    assert music17.transpose(signal,0) is signal
    calls=[]
    def once(x,steps,**kw):
        calls.append(steps)
        kw["report"]["fallbacks"]=[]
        return x*.98
    monkeypatch.setattr(music17.parts,"transpose",once)
    controls={}
    out=music17.transpose(signal,7,control=controls)
    assert calls==[7] and np.array_equal(controls["reference"],signal*.98)
    assert out.shape==signal.shape and np.array_equal(out[:,0],out[:,1])
    assert np.isfinite(out).all() and out.dtype==np.float32
