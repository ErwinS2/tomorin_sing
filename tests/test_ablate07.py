"""CPU probes for the E ablations. No singer assets, FAISS, separation or GPU."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from cover import articulated as art
from cover.stage06 import StageVoice
from training import ablate07 as ab


@pytest.fixture(autouse=True)
def cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(124)
        yield


@pytest.fixture
def net():
    trunk = nn.Module()
    trunk.conditioning = "pitch"
    trunk.dec = nn.Module()
    trunk.dec.mode = "joint"
    trunk.dec.control = ab.silk.Control(True)
    trunk.flow = lambda z, *args, **kwargs: z
    return StageVoice(trunk).eval().requires_grad_(False)


def test_independent_gates_and_compensated_clean(net):
    x=torch.randn(1,192,41)
    pitch=torch.full((1,41),370.)
    pitch[0,10:12]=0
    silk=ab.silk
    control=net.trunk.dec.control
    base=control(x,pitch,"joint")
    default=silk.fades(pitch)
    smooth=silk.smooth_frames(x,base[5],base[6])
    stable=silk.h.stable(pitch)
    with ab.isolate(net,"fades",{}):
        assert silk.fades(pitch).min()==1 and default.min()==0
    with ab.isolate(net,"smooth",{}):
        assert torch.equal(silk.smooth_frames(x,base[5],base[6]),x)
        assert not torch.equal(smooth,x)
    with ab.isolate(net,"stable",{}):
        assert torch.equal(silk.h.stable(pitch),(pitch[:,None]>0).float())
        assert not torch.equal(stable,silk.h.stable(pitch))
    with ab.isolate(net,"clean",{}):
        other=control(x,pitch,"joint")
        assert torch.count_nonzero(base[1]) and torch.count_nonzero(base[3])
        for k in range(9):
            if k in (1,3):
                assert other[k].abs().max()<1.e-6
            else:
                assert torch.equal(other[k],base[k])
    for a,b in zip(control(x,pitch,"joint"),base,strict=True):
        assert torch.equal(a,b)
    assert torch.equal(default,silk.fades(pitch)) and torch.equal(stable,silk.h.stable(pitch))


def test_retrieval_components_separate(net):
    from cover.articulation import boundaries
    r=np.random.default_rng(13)
    pitch=np.zeros(301,dtype="f")
    pitch[80:140]=pitch[160:260]=210.
    x=r.standard_normal(301*160,dtype="f")*.1
    base,points=boundaries(x,pitch)
    value=[]
    from cover import articulation
    for arm in ("cue","boundary"):
        with ab.isolate(net,arm,{}):
            keep,detected=articulation.boundaries(x,pitch)
        assert np.array_equal(points,detected)
        assert np.min(keep-base)>-1.e-6 and np.max(keep-base)>.01
        value.append(keep)
    assert not np.array_equal(*value)
    assert np.array_equal(articulation.boundaries(x,pitch)[0],base)


def test_rest_gate_only_and_follow(net):
    perf=ab.phase4.perf
    rng=np.random.default_rng(23)
    guide=rng.standard_normal((44100*3,2),dtype="f")*.04
    guide[:44100]=0
    guide[44100:60000]*=.3
    raw=rng.standard_normal(44100*3,dtype="f")*.03
    c=ab.phase4.Controls()
    base=perf.ride(guide,raw,c)
    with ab.isolate(net,"rest",{}):
        open_gate=perf.ride(guide,raw,c)
    with ab.isolate(net,"follow",{}):
        flat=perf.ride(guide,raw,c)
    assert np.std(open_gate[:30000])>.001 and np.std(flat[:30000])<1.e-6
    assert not np.array_equal(base,flat)
    assert np.array_equal(base,perf.ride(guide,raw,c))


def test_noise_and_content_do_not_disable_one_another(net):
    x = torch.arange(6.).repeat_interleave(2)[None, :, None]
    detail = torch.ones(1, 9, 24)
    flags = art.Switches()
    def probe(arm):
        torch.random.default_generator.manual_seed(9)
        u = torch.zeros(1, 1, 12)
        with ab.isolate(net, arm, {}):
            y = net.prior(u, u, u+1, None, detail, .6, flags)
            return net.content(x, detail, flags), y, torch.get_rng_state()
    base, noise, state = probe("E")
    assert not torch.equal(base, x)
    a, b, c = probe("timing")
    assert torch.equal(a, x) and torch.equal(b, noise) and torch.equal(c, state)
    a, b, c = probe("noise")
    torch.testing.assert_close(.4*b, noise)
    assert torch.equal(a, base) and torch.equal(c, state)
    assert all(torch.equal(p, q) for p, q in zip(probe("E"), (base, noise, state)))


def test_ceiling_only_changes_two_channels_and_removes_hook_on_failure(net):
    d = torch.rand(1, 12, 16)
    d[:, 7:9] = -1
    before = d.clone()
    with pytest.raises(RuntimeError, match="deliberate"):
        with ab.isolate(net, "ceiling", {}):
            def inspect(module, args):
                expected = before.clone()
                expected[:, 7:9] = 1
                assert torch.equal(args[2], expected) and torch.equal(d, before)
                raise RuntimeError("deliberate")
            hook = net.phones.register_forward_pre_hook(inspect)
            try:
                net.phones(None, None, d, art.Switches())
            finally:
                hook.remove()
    assert not net.phones._forward_pre_hooks


def test_decoder_patches_at_consuming_namespace(net):
    wave = torch.sin(torch.arange(4000)*torch.pi/100)[None, None]+.1*torch.randn(1, 1, 4000)
    hz = torch.full((1, 10), 200.)
    gate = torch.ones(1, 1, 10)
    onset = torch.ones(1, 1, 20)
    def probe():
        return (art.silk.suppress_spikes(wave, hz, gate, gate),
                art.silk_ab.soften_gaps(wave, hz, gate),
                ab.phase_source._attack(onset), art.antialias_tanh(wave))
    baseline = probe()
    for i, arm in enumerate(("spikes", "gaps", "source_attack", "antialias")):
        with ab.isolate(net, arm, {}):
            values = probe()
            expected = (torch.zeros_like(values[0]), wave,
                        torch.zeros_like(values[2]), torch.tanh(wave))[i]
            assert not torch.equal(expected, baseline[i])
            assert torch.equal(values[i], expected)
            assert all(torch.equal(x, y) for j, (x, y) in enumerate(zip(values, baseline)) if j != i)
    assert all(torch.equal(x, y) for x, y in zip(probe(), baseline))


def test_retrieval_and_unvoiced_share_only_encoder_features_and_seed(net):
    # Use the production chunker, read-only fake matching rows and a two-cut guide.
    idx = object.__new__(ab.voice.Retrieval)
    idx.vectors = np.ones((8, 2), "f")
    idx.idx = SimpleNamespace(search=lambda q, k: (
        np.ones((len(q), k), "f"), np.zeros((len(q), k), int)))
    hz = np.zeros(100, "f")
    hz[28:70] = 220
    x = np.repeat((hz > 0).astype("f"), 160)
    cuts = [0, 50, 100]
    cache, calls = {}, []
    def hubert(wave):
        calls.append(len(wave[0]))
        return SimpleNamespace(last_hidden_state=torch.zeros(1, len(wave[0])//320-1, 2))
    def run(arm):
        seen, draws = [], []
        def infer(feats, lengths, pitch, f0, sid):
            seen.append(feats[0, :, 0].numpy())
            draws.append(torch.rand(7).numpy())
            return (torch.zeros(1, 1, len(feats[0])*400),)
        with ab.isolate(net, arm, {}):
            adapter = ab.phase4.AttackRetrieval(idx, x, hz, cuts)
            ab.voice.convert(x, hz, cuts, dict(rvc_semitones=7, synthesis_seed=2026),
                             "cpu", .52, 44100, lambda *args: None, feature_cache=cache,
                             loaded=(hubert, SimpleNamespace(infer=infer), 40000, adapter))
            return np.concatenate(seen), np.concatenate(draws), adapter.finish()
    base, seed, stats = run("E")
    raw, seed2, stats2 = run("retrieval")
    voiced, seed3, stats3 = run("unvoiced")
    replay, seed4, _ = run("E")
    assert len(calls) == 2 and np.array_equal(replay, base)
    assert stats["reduced_frames"] > 0 and stats2["reduced_frames"] == 0 and stats3 == stats
    assert all(np.array_equal(seed, x) for x in (seed2, seed3, seed4))
    np.testing.assert_allclose(np.unique(raw), [.52*.28, .52])
    np.testing.assert_allclose(base/.52, raw/.52*voiced/.52, atol=1e-6)


def test_pitch_guard_and_motion_are_separate(net):
    hz = np.full(50, 200., "f")
    hz[20] = 310.
    x = np.sin(np.arange(8000)*2*np.pi/80).astype("f")
    assert ab.E.refine_pitch(x, hz)[1]
    with ab.isolate(net, "repair", {}):
        pitch, edits = ab.E.refine_pitch(x, hz)
        assert np.array_equal(pitch, hz) and not edits
    assert ab.E.refine_pitch(x, hz)[1]
    loaded = (None, net, 40000, None)
    state = torch.get_rng_state()
    motion = ab.voiced_motion.configure(loaded, {}, "voiced")
    assert torch.equal(state, torch.get_rng_state())
    assert motion[1] is not net and type(net) is StageVoice
    assert ab.voiced_motion.configure(loaded, {}, "legacy") is loaded


@pytest.fixture
def sandbox(tmp_path, monkeypatch, net):
    song = tmp_path/"0"
    song.mkdir()
    guide = np.zeros((4410, 2), "f")
    hz = np.full(10, 200., "f")
    inputs = dict(x=np.zeros(1600, "f"), hz=hz, guide=guide, lead=guide)
    row = dict(plan=dict(rvc_semitones=7), n=len(guide), cuts=[0, 10],
               adjust=dict(changed=False), sep=dict(guide_integrity=dict(changed=False)))
    ab.write(song/"source.json", row)
    calls = []
    def synth(x, pitch, cuts, plan, device, rate, ref, progress, *, loaded, feature_cache):
        assert device == "cpu" and rate == .52 and plan["synthesis_seed"] == 2026
        assert cuts == [0, 10]
        assert not any(len(k) == 3 for k in feature_cache)
        feature_cache[(0, 10)] = 1
        feature_cache[((0, 10), object(), rate)] = 2
        calls.append(plan["pitch_motion"]["mode"])
        return ab.onset_guard.process(np.ones(len(ref), "f"), ref, pitch)[0]
    monkeypatch.setattr(ab, "BASE", tmp_path)
    monkeypatch.setattr(ab, "freeze", lambda: None)
    monkeypatch.setattr(ab, "load", lambda i: (inputs, row))
    monkeypatch.setattr(ab, "local_voice", lambda key: (None, None))
    monkeypatch.setattr(ab.E, "bundle", lambda *args: (None, net, 40000, None))
    monkeypatch.setattr(ab.E, "synthesize", synth)
    monkeypatch.setattr(ab.onset_guard, "process", lambda y, *args: (y+3, {}))
    monkeypatch.setattr(ab, "lift_voice", lambda y, hz, *, enabled: y*2 if enabled else y)
    return song/"dry", calls


def test_render_reuses_only_the_correct_pre_and_post_guard_stems(sandbox):
    dry, calls = sandbox
    ab.render(0, ("E", "onset", "lift", "motion", "noise"), "cpu")
    assert calls == ["legacy", "voiced", "legacy"]
    for key, value in dict(E=8, onset=2, lift=4, motion=8, noise=8).items():
        assert np.all(np.load(dry/(key+".npy")) == value)
        info = ab.read(dry/(key+".json"))
        assert info["seed"] == info["plan"]["synthesis_seed"] == 2026
        assert info["device"] == "cpu"


def test_inactive_arms_are_e_identities(sandbox):
    dry, calls = sandbox
    # Running a subset must also establish E, and resuming must resolve aliases.
    ab.render(0, ("guide", "repair", "integrity"), "cpu")
    ab.render(0, ("E", "guide", "repair", "integrity"), "cpu")
    assert calls == ["legacy"]
    for arm in ("guide", "repair", "integrity"):
        meta = ab.read(dry/(arm+".json"))
        assert meta["identity"] == "E" and meta["disabled"] == arm
        assert meta["sha256"] == ab.digest(dry/"E.npy")
        assert not (dry/(arm+".npy")).exists()


@pytest.mark.parametrize("field", ["input", "device", "seed", "guide", "pitch", "disabled"])
def test_wrong_legacy_receipt_rejected(sandbox, field):
    dry, calls = sandbox
    ab.render(0, ("timing",), "cpu")
    meta = ab.read(dry/"timing.json")
    meta[field] = "different"
    ab.write(dry/"timing.json", meta)
    with pytest.raises(ValueError):
        ab.render(0, ("timing",), "cpu")
    assert calls == ["legacy", "legacy"]


def test_standalone_post_guard_replay_equals_traced_pair(sandbox):
    dry, calls = sandbox
    ab.render(0, ("E",), "cpu")
    ab.render(0, ("onset", "lift"), "cpu")
    assert calls == ["legacy"]*3
    for arm, value in dict(E=8, onset=2, lift=4).items():
        assert np.all(np.load(dry/(arm+".npy")) == value)


def test_changed_guides_use_frozen_cuts_and_same_analysis_backend(sandbox, monkeypatch):
    from cover import full_separation, guide_auto
    dry, calls = sandbox
    arrays, row = ab.load(0)
    guide = arrays["guide"]
    arrays.update(ref=guide+1, lead=guide+2)
    row["adjust"]["changed"] = True
    row["sep"]["guide_integrity"]["changed"] = True
    observed = []
    def analyze(ref, device, steps):
        assert device == "cuda" and steps == 7
        observed.append(ref[0, 0])
        return arrays["x"], arrays["hz"], [0, 4, 10], {}
    def extract(song, start, duration, lead, device, callback):
        assert lead and device == "cuda"
        return None, None, arrays["lead"], guide+3, dict(full_hit=True)
    monkeypatch.setattr(full_separation, "extract", extract)
    monkeypatch.setattr(ab.voice, "analyze", analyze)
    monkeypatch.setattr(guide_auto, "enhance", lambda ref, hz, report: ref+1)
    arms = ("guide", "integrity", "dereverb")
    ab.render(0, arms, "cpu")
    assert observed == [0, 3, 4, 2, 3]
    assert calls == ["legacy"]*4
    for arm, value in zip(arms, (0, 4, 3)):
        info = ab.read(dry/(arm+".json"))
        assert info["guide"] == ab.stamp(guide+value)
        assert info["analysis"] == "cuda_fixed_cuts"
    # Invalidate the old CPU-analysis version of just the affected arm.
    old = ab.read(dry/"dereverb.json")
    old.pop("analysis")
    ab.write(dry/"dereverb.json", old)
    observed.clear()
    ab.render(0, arms, "cpu")
    assert observed == [2, 3] and len(calls) == 5
