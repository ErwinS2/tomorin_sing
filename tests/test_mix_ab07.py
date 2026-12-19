"""Exercise the 15 isolation points without loading a VST or accessing a GPU."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from training import mix_ab07 as study


def sample():
    t = np.arange(2*study.SR + 53) / study.SR
    dry = (.12*(np.sin(2*np.pi*310*t) + .03*np.sin(2*np.pi*6000*t)) *
           np.where(t < 1., 1., .55)).astype("f")
    guide = np.repeat(dry[:, None], 2, axis=1)
    lead = guide*np.where(t[:, None] < 1, .55, 1.5).astype("f")
    band = (.12*np.sin(2*np.pi*580*t[:, None]+[0., .4])).astype("f")
    return dict(song=band+lead, band=band, lead=lead, guide=guide, hz=np.full(201, 207.)), dry


def test_off_minus_on_matches_analytic_gain():
    x = sample()[1]
    result = study.pair(x, .5*x)
    assert result["off_sha256"] == study.sha(x)
    assert result["on_sha256"] == study.sha(.5*x)
    for key in ("delta_db", "hf_db", "body_db", "edge_db", "abs_delta_p95_db"):
        assert result[key] == pytest.approx(6.0206, abs=2.e-4)
    with pytest.raises(ValueError):
        study.pair(x, x[:-1])
    with pytest.raises(ValueError):
        study.pair(x, x*0)


@pytest.mark.parametrize("failed", [False, True])
def test_local_probes_and_refusal_to_score_fallback(monkeypatch, failed):
    class Fake:
        def process(self, data, *args, **kw):
            return data*.93

    monkeypatch.setitem(sys.modules, "pedalboard", SimpleNamespace(load_plugin=lambda *a, **kw: Fake()))
    for files in (study.sp.PATHS, study.fv.FX):
        for key in files:
            monkeypatch.setitem(files, key, Path(__file__))
    if failed:
        monkeypatch.setitem(study.fv.FX, "Pro-Q 4", Path(__file__).with_name("no-plugin"))
    calls = []
    def run(cmd, **kw):
        assert cmd[-4:-2] == ["training.mix_ab07", "--host"]
        calls.append(cmd[-2])
        study.plugin_host(cmd[-2], Path(cmd[-1]))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(study.subprocess, "run", run)
    source, dry = sample()
    before = study.sha(dry)
    taps = {}
    if failed:
        with pytest.raises(ValueError, match="插件降级"):
            study.trace_h(source, dry, taps)
        return
    wet, direct, band, meta = study.trace_h(source, dry, taps)
    assert calls == list(study.HOSTS)
    enabled = study.trace_k(source, wet, direct, band, meta, taps)
    ref = study.k.finish(source["song"], source["guide"], source["lead"],
                         wet, direct, band, meta, 0., .08)
    assert enabled == ref[-1]["production"]["whole"]
    assert taps["K_return"]["on_sha256"] == study.sha(ref[1]+ref[3])
    assert set(taps) == set(study.STAGES)
    assert all(t["frames"] == len(dry) for t in taps.values())
    assert taps["DS"]["on_sha256"] == taps["C2"]["off_sha256"]
    assert study.sha(dry) == before
    for name in ("C2", "DS", "bus", "Q4", "Saturn"):
        assert taps[name]["delta_db"] == pytest.approx(-20*np.log10(.93), abs=1.e-4)
    common = {row["on_sha256"] for name, row in taps.items() if name.startswith("K_")}
    assert len(common) == 1
    assert len({row["off_sha256"] for name, row in taps.items() if name.startswith("K_")}) == 3
    assert "Pro-DS" in study.markdown("模拟", {"probes": taps})
