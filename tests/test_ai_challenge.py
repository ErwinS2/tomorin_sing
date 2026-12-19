import numpy as np

from training import ai_challenge as ai


def test_isolation_rejects_titles_overlaps_and_shifted_copies():
    rng = np.random.default_rng(91)
    def clip(name, start=0):
        return dict(evidence=dict(title=name, source_sha256=name, media_sha256=name,
                                  url=name, start_s=start, end_s=start+1),
                    refs=[], x=rng.normal(size=40000))
    real = clip("a")
    shifted = clip("copy")
    shifted["x"] = -np.roll(real["x"], 150)
    candidates = [clip("Ｋｉｎｇ, Pt. 1"), shifted, clip("a", .8), clip("a", 1)]
    kept, exclusions = ai.isolate([real], candidates, ["King Pt 1"])
    assert [r["id"] for r in kept] == ["AI004"]
    assert [r["reasons"][0].split()[0] for r in exclusions] == [
        "与八首对照同曲", "波形近重复", "同源时间重叠"]


def test_tone_noise_and_attack_are_observations():
    tone = np.sin(2*np.pi*550*np.arange(40000)/40000)
    f0 = np.full(100, 550.)
    clean, _ = ai.measures(tone, f0)
    assert clean["c5_voiced_pct"] == 100 and clean["onsets"] == 0
    noisy, _ = ai.measures(tone + np.random.default_rng(14).normal(size=len(tone)), f0)
    assert noisy["aperiodic_p90"] > clean["aperiodic_p90"] + .3
    tone[:20000] *= .1
    change, where = ai.measures(tone, f0)
    assert change["voiced_range_db"] > 19 and change["onsets"] == 1
    assert abs(where["onsets_s"][0] - .5) <= .02
