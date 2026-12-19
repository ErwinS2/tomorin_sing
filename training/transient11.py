"""Historical E/F compressor qualification and repeatable first-stage guards for G.

Run python -m training.transient11 to qualify, before processing any 11 masters.
No held-out 11 audio is used for the parameter lock. All cut positions are on
the original guide; do not move a window if an output has no detected pitch.
"""
import os
if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from dataclasses import asdict
from pathlib import Path

import numpy as np

from assets import ROOT, digest
from cover import audio, production as p, transient11 as fast, studio_plugins, fusion_vst
from training import scores07, sources07 as prior, p0_metrics as p0
from training.sources07 import read, write

OUT = ROOT/"训练记录"/"架构11"/"双级压缩"
NAMES = ("浪漫血液", "黑色幽默")
OLD_RISKS = (28.12, 209.70)
PLUGINS = {**studio_plugins.PATHS, **fusion_vst.FX}
# Fail before judging a musical preference when there is undue suppression.
LIMITS = dict(max_reduction_db=2.01, body_db=.35, level_mae_increase_db=.2,
              weak_extra=2, lost_extra=0, weak_tail_db=.35, valid_pitch_change=.3,
              max_duty=.15, old_risk_db=.3, normalized_spike_increase_db=.1)


def require(value, message):
    if not value:
        raise ValueError(message)


def inputs():
    return dict(detector=digest(Path(fast.__file__)), profile=asdict(fast.PROFILE),
                audit=digest(Path(__file__)), limits=LIMITS,
                paths={name:digest(path) for name,path in PLUGINS.items()},
                reference=digest(prior.BASE/"基准.json"),
                scoring=digest(Path(scores07.__file__)), anchors=digest(Path(p0.__file__)))


def reference(guide, hz, dry):
    ref = scores07.prepare(guide, hz, 7)
    peaks, local, top = fast._levels(dry)
    # An independent, looser mask for all arms of the same dry vocal. The
    # statistics include peaks left untreated as well as the ones reduced.
    spikes = ((peaks > top+5.) & (peaks-local > 8.))
    weak = (local < top-14.) & (local > top-31.) & (peaks < top-10.) & (peaks > top-30.)
    return ref, spikes, weak


def measure(reference_data, x, risks=()):
    ref, spikes, weak = reference_data
    require(x.shape == (ref.info["samples"],) and np.isfinite(x).all(), "混音侧链时间轴异常")
    feat = p0._features(x)
    notes, errors = scores07._consonants(ref, feat)
    # Normalize level-dependent comparisons at the same guide-active median.
    v = ref.valid
    amp = float(np.median(feat["rms"][v]))
    require(amp > 1.e-7, "主唱未正常输出")
    ratio = amp/np.median(ref.feature["rms"][v])
    def spot(data, t):
        j = round(t*100)
        return np.sqrt(np.mean(data["rms"][j:j+3]**2))
    windows = {str(t):float(20*np.log10(spot(feat,t)/(spot(ref.feature,t)*ratio))) for t in risks}
    response = fast._levels(x)[0]-20*np.log10(amp)
    body = scores07._body(scores07._at16(x), len(v))
    hit = (feat["hz"] > 75) & (scores07._cents(feat["hz"], ref.target) <= 50.)
    report = dict(pcm=scores07._sha(x), frames=len(x), pitch_pct=float(100*hit[v].mean()),
                  onsets=notes, errors=errors, risk_db=windows, median_dbfs=float(20*np.log10(amp)),
                  body_db=[float(np.median(body[v & (ref.groups==k)])) for k in range(3)],
                  spikes_ms=float(spikes.sum()*fast.MS), weak_ms=float(weak.sum()*fast.MS))
    require(np.isfinite(report["body_db"]).all() and notes["eligible"] >= 50,
            "用于保护复核的有效音区或字头不足")
    return report, response[spikes], response[weak]


def compare(before, after):
    a, sa, wa = before
    b, sb, wb = after
    require(a["frames"] == b["frames"] and a["onsets"]["eligible"] == b["onsets"]["eligible"]
            and sa.shape == sb.shape and wa.shape == wb.shape, "保护测量时标不同")
    def delta(d, e, percentile):
        return float(np.percentile(d-e, percentile)) if d.size else None
    return dict(body_max_abs_db=float(abs(np.subtract(a["body_db"], b["body_db"])).max()),
                weak_extra=b["onsets"]["weak"]-a["onsets"]["weak"],
                lost_extra=b["onsets"]["lost"]-a["onsets"]["lost"],
                level_mae_increase_db=b["errors"]["level_db"]-a["errors"]["level_db"],
                pitch_delta_pp=b["pitch_pct"]-a["pitch_pct"],
                risk_delta_db={k:b["risk_db"][k]-v for k,v in a["risk_db"].items()},
                spike_reduction_mean_db=float(np.mean(sa-sb)) if sa.size else None,
                spike_reduction_p95_db=delta(sa, sb, 95), weak_reduction_p99_db=delta(wa, wb, 99))


def guards(delta, stage=None):
    L = LIMITS
    checks = dict(
        body=delta["body_max_abs_db"] <= L["body_db"],
        onset=delta["level_mae_increase_db"] <= L["level_mae_increase_db"],
        weak_count=delta["weak_extra"] <= L["weak_extra"],
        lost=delta["lost_extra"] <= L["lost_extra"],
        pitch=delta["pitch_delta_pp"] >= -L["valid_pitch_change"],
        weak_tail=(delta["weak_reduction_p99_db"] is None
                   or delta["weak_reduction_p99_db"] <= L["weak_tail_db"]),
        weak_windows=all(v >= -L["old_risk_db"] for v in delta["risk_delta_db"].values()),
        crest=(delta["spike_reduction_mean_db"] is None
               or delta["spike_reduction_mean_db"] >= -L["normalized_spike_increase_db"]))
    if stage is not None:
        sec = stage["grid_frames"]*fast.MS/1000
        checks.update(cap=stage["reduction_max_db"] <= L["max_reduction_db"],
                      duty=stage["above_01_s"] <= L["max_duty"]*sec)
    return dict(passed=all(checks.values()), gates=checks, reasons=[k for k,v in checks.items() if not v])


def insert(dry, x, compress):
    # No reverb return is required to observe the output of the main vocal
    # insert. P.shape uses room only to set the reverb send amount.
    signal, params, _ = p.shape(dry, x["guide"], x["hz"], 7, compress, 0.)
    direct, _, row = p.plugin_inserts(signal, params)
    expected = ["Pro-DS"] + (["Pro-C 2"] if compress else [])
    require(row["plugins"] == expected and not row["errors"], "历史校验的 VST3 插件链不完整")
    return direct, row


def previous_probes(i, row):
    # Do not treat old E bypass results as proof of the cause of an F event.
    audit = read(prior.BASE/"配对评分.json")
    old = audit["songs"][str(i)]
    require(audit["complete"] and old["input"] == digest(prior.BASE/str(i)/"source.json")
            and old["samples"] == row["n"], "历史消融的导唱不同")
    result = {}
    for name in ("E","F","onset","lift","unvoiced","spikes","gaps","source_attack",
                 "antialias","rest","follow","boundary"):
        arm = old["arms"][name]
        path = prior.BASE/str(i)/"dry"/((arm["evidence"]["identity"] or name)+".npy")
        require(digest(path)==arm["evidence"]["audio"], "历史消融音轨已变更")
        result[name] = dict(sha256=arm["evidence"]["audio"], onsets=arm["metrics"]["onsets"],
                            attack_p90_db=arm["metrics"]["errors"]["attack_p90_db"])
    return result


def calibrate(i, variant):
    prior.freeze()
    x, row = prior.load(i)
    folder = prior.BASE/str(i)
    probs = previous_probes(i, row)
    path = folder/"dry"/(variant+".npy")
    y = np.load(path, mmap_mode="r", allow_pickle=False)
    require(digest(path)==probs[variant]["sha256"], "历史单声道声轨不匹配")
    ref = reference(x["guide"], x["hz"], y)
    risks = OLD_RISKS if i == 1 else ()
    print(NAMES[i], variant, "原干声与第一级", flush=True)
    first, detail = fast.fast(y)
    data = {"dry":measure(ref, y, risks), "fast":measure(ref, first, risks)}
    require(data["dry"][0]["onsets"] == probs[variant]["onsets"], "原版字头评分不能重现")
    rows = {}
    for name, src, comp in (("ds",y,False), ("K",y,True), ("K2",first,True)):
        print(NAMES[i], variant, name, flush=True)
        z, rows[name] = insert(src, x, comp)
        data[name] = measure(ref, z, risks)
        del z
    changes = {key:compare(data[before],data[after]) for key,before,after in
               (("fast","dry","fast"), ("slow","ds","K"), ("dual","K","K2"))}
    tests = dict(fast=guards(changes["fast"],detail), dual=guards(changes["dual"]))
    signal = (changes["dual"]["spike_reduction_mean_db"] or 0.) > .05
    ok = signal and all(s["passed"] for s in tests.values())
    result = dict(title=NAMES[i], variant=variant, accepted=ok, effective=signal, tests=tests,
                  freeze=inputs(), stage=detail, changes=changes, previous=probs, inserts=rows,
                  reports={k:v[0] for k,v in data.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/f"{i}{variant}.json", result)
    print("历史验收", i, variant, ok, tests["fast"]["reasons"], tests["dual"]["reasons"],
          changes["dual"], flush=True)
    return result


def qualify():
    snapshot = inputs()
    results = {}
    for i in (0,1):
        for key in ("E","F"):
            item = OUT/f"{i}{key}.json"
            if item.exists():
                local = read(item)
                if local["freeze"] != snapshot:
                    local = calibrate(i,key)
            else:
                local = calibrate(i,key)
            require(local["title"] == NAMES[i] and local["variant"]==key, "历史曲名或模型不匹配")
            results[item.name] = local
    require(all(d["accepted"] for d in results.values()), "双级压缩历史试验未通过，不锁定参数")
    write(OUT/"参数锁定.json", dict(freeze=snapshot, evidence={k:digest(OUT/k) for k in results}))


def verify():
    record = read(OUT/"参数锁定.json")
    require(record["freeze"] == inputs(), "双级压缩处理器、参数或插件改变")
    require(set(record["evidence"]) == {f"{i}{k}.json" for i in (0,1) for k in ("E","F")},
            "四份历史报告缺项")
    for name, sha in record["evidence"].items():
        require(digest(OUT/name)==sha and read(OUT/name)["accepted"], "历史保护验收记录改变")
    return digest(OUT/"参数锁定.json")


if __name__ == "__main__":
    qualify()
    print("参数锁定", verify(), flush=True)
