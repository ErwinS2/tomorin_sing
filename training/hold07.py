"""Report-only paired self-reconstruction on the four excerpts from two frozen human recordings.

python -m training.hold07 --preflight    # E on CPU, no file written
python -m training.hold07                # completed E and F, paired JSON
Neither training nor the full-song decision reads this report.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct
import soundfile as sf
import torch

from assets import ROOT, digest, local_voice, stage06_preset, verified
from cover import stage06_infer as E, voice
from training import data07 as data, scores07 as scores
from training.p0_holdout import require, read, encode

HOME = data.HOME.parent
OUT = HOME/"独立回唱.json"
MANIFEST_SHA = "16d346bd61216f9be02e3bacc67e146e0375bee2f0951fff75a474419baa24f3"
SEED = 2026
IDS = {"S217", "S204", "R17681", "R16731"}
# All are errors. The denominator is chosen on the guide, never on the reconstruction.
DENOMINATOR = dict(not_hit_pct="voiced", miss_pct="voiced", period_mae="periodic",
                   envelope_db="voiced", presence_db="active", attack_db="anchors",
                   level_db="eligible", timing_ms="eligible")


def references():
    data.lock()
    require(digest(data.MANIFEST) == MANIFEST_SHA, "留出清单已变")
    meta = read(data.MANIFEST)
    refs, songs = data.reserved()
    require(refs == [{k:v for k,v in r.items() if k != "nearest07"} for r in meta["references"]]
            and songs == meta["comparison"], "参考录音或对照曲变更")
    require({r["id"] for r in refs} == IDS and len(refs) == 4 and
            sum(round(r["duration"]*100) for r in refs) == 1066, "独立留出时长或数量有误")
    trained = read(data.FEATURES/"plan.json")+meta["approved"]
    require(not data.p0.occupied(trained) & data.p0.occupied(refs+songs), "留出标签泄漏")
    return refs


def spectrum(y, n):
    """40 ms Hann at 16 kHz. Low-order log-mel shape independent of overall level."""
    x = scores._at16(y).astype(float)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 320), 640)[::160][:n]
    power = np.abs(np.fft.rfft(windows*np.hanning(640), 1024))**2
    freq = np.fft.rfftfreq(1024, 1./16000)
    edges = np.geomspace(700+80, 700+7800, 34)-700
    rise = (freq-edges[:-2, None])/np.diff(edges)[:-1, None]
    fall = (edges[2:, None]-freq)/np.diff(edges)[1:, None]
    triangles = np.maximum(0., np.minimum(rise, fall))
    mel = power @ (triangles/triangles.sum(1, keepdims=True)).T
    level = 10*np.log10(np.maximum(mel, np.maximum(1.e-20, mel.max(1, keepdims=True)*1.e-6)))
    cepstrum = dct(level, norm="ortho")
    cepstrum[:, 0] = 0.
    cepstrum[:, 11:] = 0.
    envelope = idct(cepstrum, norm="ortho")

    def band(low, high):
        return power[:, (freq >= low) & (freq < high)].sum(1)

    # Presence balance is an articulation proxy, not a lexical intelligibility measure.
    presence = 10*np.log10(np.maximum(band(4000,7800), 1.e-18) /
                           np.maximum(band(500,4000), 1.e-18))
    return envelope, np.clip(presence, -60., 30.)


@dataclass(frozen=True)
class Guide:
    ref: scores.Reference
    envelope: np.ndarray
    presence: np.ndarray
    active: np.ndarray


def prepare(guide, hz):
    ref = scores.prepare(guide, hz, steps=0)
    rms = ref.feature["rms"]
    active = rms > .07*np.percentile(rms, 97)
    require(len(ref.fixed) > 0 and np.any(active), "留出参考没有可靠周期")
    return Guide(ref, *spectrum(scores.p0._mono(guide), len(rms)), active)


def evaluate(guide, dry):
    y = scores.p0._mono(dry)
    require(np.max(np.abs(y)) > 1.e-6, "干声缺失")
    ref = guide.ref
    result = scores.evaluate_prepared(ref, y)
    errors = {k:result["errors"][k] for k in DENOMINATOR if k in result["errors"]}
    envelope, presence = spectrum(y, len(ref.valid))
    shape = np.sqrt(np.mean((envelope-guide.envelope)**2, axis=1))
    errors.update(envelope_db=float(shape[ref.valid].mean()),
                  presence_db=float(abs(presence-guide.presence)[guide.active].mean()))
    notes = result["onsets"]
    counts = dict(voiced=int(ref.valid.sum()), periodic=len(ref.fixed),
                  active=int(guide.active.sum()), anchors=notes["anchors"], eligible=notes["eligible"])
    require(all((v is None and not counts[DENOMINATOR[k]]) or
                (v is not None and np.isfinite(v) and v >= 0) for k,v in errors.items()), "误差计算失败")
    return dict(reference=ref.info, dry_sha256=result["dry_sha256"], counts=counts,
                errors=errors, pitch=result["pitch"], onsets=notes, period_bias=result["period_bias"])


def summary(rows):
    """Pool by denominator within each recording, then give the two recordings equal weight."""
    require(len(rows) == 4 and {r["id"] for r in rows} == IDS, "需要四段不同的留出")
    arms = tuple(sorted(rows[0]["results"]))
    require(arms in (("E",), ("E","F")), "回唱评估只接受 E 或固定 E/F 配对")
    for row in rows:
        values = row["results"]
        require(tuple(sorted(values)) == arms and all(
            v["reference"] == values["E"]["reference"] and v["counts"] == values["E"]["counts"]
            for v in values.values()), "配对参考或统计口径不一致")
    groups = sorted({row["source_sha256"] for row in rows})
    require(len(groups) == 2, "独立录音分组错误")
    recordings = []
    for source in groups:
        clips = [x for x in rows if x["source_sha256"] == source]
        require(len(clips) == 2, "每份录音须有两段")
        counts = {k:sum(x["results"]["E"]["counts"][k] for x in clips)
                  for k in sorted(set(DENOMINATOR.values()))}
        values = {}
        for arm in arms:
            values[arm] = {}
            for key, field in DENOMINATOR.items():
                parts = [x["results"][arm] for x in clips if x["results"][arm]["counts"][field]]
                values[arm][key] = (sum(r["errors"][key]*r["counts"][field] for r in parts)
                                    / counts[field] if parts else None)
        recordings.append(dict(source_sha256=source, title=clips[0]["title"],
                               ids=[x["id"] for x in clips], counts=counts, errors=values))
    means = {arm:{} for arm in arms}
    for arm in arms:
        for key in DENOMINATOR:
            pair = [r["errors"][arm][key] for r in recordings]
            means[arm][key] = None if None in pair else sum(pair)/2
    if len(arms) == 2:
        for item in [*recordings, dict(errors=means)]:
            a,b = item["errors"]["E"], item["errors"]["F"]
            item["errors"]["F_minus_E"] = {
                k:b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in DENOMINATOR}
    return dict(recordings=recordings, recording_mean_errors=means)


@torch.inference_mode()
def render(loaded, guide, x, pitch, cuts, device, cache):
    """E's public preset fixes the index at .52. Use its same binding one level lower at 0."""
    hubert, net, sr, _ = loaded
    require(sr == 40000 and isinstance(net, E.StageVoice) and not net.training, "模型不兼容")
    hz, _ = E.refine_pitch(x, pitch)
    bound = E.Binding(net, guide, hz, cuts, 0, device)
    plan = dict(rvc_semitones=0, phrasing=False, synthesis_seed=SEED, noise_scale=.66666)
    y = E.phase4.synthesize(x, hz, cuts, plan, device, 0., guide, lambda *_:None,
                            loaded=(hubert, bound, sr, None), protect=True, feature_cache=cache)
    require(bound.calls == len(cuts)-1 and plan["index_rate"] == 0
            and "articulation" not in plan and y.shape == (len(guide),), "回唱调用或时标异常")
    return y


def run(preflight=False, device="cpu"):
    require(not preflight or device == "cpu", "E 预检仅用 CPU")
    refs = references()
    e = stage06_preset()
    weights = {"E":e["weights"]}
    if not preflight:
        from training.final07 import f_bundle
        home = HOME/"独立重训"
        done = read(home/"训练完成.json")
        require(done["epoch"] == 20 and done["steps"] == 1160 and
                done["weights"] == digest(home/"模型/voice.pth") and
                digest(home/"训练配置.json") == done["config_sha"] and
                read(home/"训练配置.json")["audit"] == MANIFEST_SHA,
                "只可报告最终一轮已完成的 F 模型")
        weights["F"] = done["weights"]
    from vendor.rvc.rmvpe import RMVPE
    rmvpe = RMVPE(str(verified("rmvpe.pt")), False, device=device)
    models = {"E":E.bundle(*local_voice("stage06"),device)}
    if not preflight:
        models["F"] = f_bundle(device, shared=models["E"])
        require(type(models["F"][1]) is not type(models["E"][1]), "F 模型与 E 架构相同")
    rows = []
    for ref in refs:
        guide, sr = sf.read(ROOT/ref["path"], dtype="float32", always_2d=True)
        require(sr == 44100 and guide.shape == (round(sr*ref["duration"]),2), "留出音频格式改变")
        x, hz, cuts, plan = voice.analyze(guide, device, 0, pitch_model=rmvpe)
        require(plan["rvc_semitones"] == plan["vocal_post_semitones"] == 0, "原调未固定")
        metrics = prepare(guide, hz)
        result, cache = {}, {}
        for arm, loaded in models.items():
            if device == "cuda":
                from training import thermal
                thermal.pause_if_hot(block=True)
            dry = render(loaded, guide, x, hz, cuts, device, cache)
            result[arm] = evaluate(metrics, dry)
        rows.append(dict(id=ref["id"], title=ref["title"], source_sha256=ref["source_sha256"],
                         sha256=ref["sha256"], seconds=ref["duration"], results=result))
        print(ref["id"], result["E"]["counts"], flush=True)
    return dict(usage="仅作独立录音回唱观察，不参与选轮、选模、调参或整曲评分",
                protocol="两录音等权，各录音内按帧或事件数加权。均为误差，差值为 F 减 E，负值表示误差减小。任一录音缺样则该项总均值留空。",
                limits="总计 10.66 秒。现场曲在更早实验中有同曲异演。高频能量比和字头锚点仅是清晰度代理，无法判断歌词识别率或音色身份。",
                definitions=dict(envelope_db="40 毫秒汉宁窗，32 个 Mel 频带取倒谱 1 至 10 阶还原轮廓，逐浊音帧计算频带均方根偏差后平均",
                                 presence_db="活动帧 4–7.8 kHz 与 0.5–4 kHz 能量比的绝对偏差",
                                 pitch="Praat 有声参考帧内 50 音分命中。漏声计入未命中",
                                 period_mae="固定真人周期、Praat 与 RMVPE 差值不超过 50 音分的参考帧，自相关绝对偏差",
                                 onsets="沿用整曲参考字头和事件惩罚。缺失能量与时刻分别计 24 dB 和 60 毫秒"),
                device=device, weights=weights, files={p.name:digest(p) for p in
                    map(Path, (__file__, scores.__file__, scores.p0.__file__, E.__file__))},
                guide_manifest=MANIFEST_SHA, seed=SEED, index_rate=0., semitones=0,
                comparison="dry", denominator=DENOMINATOR, **summary(rows), clips=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = cli.parse_args()
    torch.set_num_threads(2)
    report = run(args.preflight, args.device)
    if not args.preflight:
        tmp = OUT.with_suffix(".tmp")
        tmp.write_bytes(encode(report))
        tmp.replace(OUT)
    print(json.dumps(report["recording_mean_errors"], ensure_ascii=False, allow_nan=False, indent=2))
