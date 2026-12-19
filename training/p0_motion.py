"""Validate the E slope repair on CPU. No optimization or waveform files."""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from assets import ROOT, digest, local_voice, stage06_preset
from cover import audio, full_separation, guide_auto, guide_integrity, phrase_plan
from cover import stage06_infer, stem_library, voice, voiced_motion, voice_body
from cover.performance import Controls
from training import p0_metrics

OUT = ROOT / "训练记录" / "P0审查" / "清浊差分"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def fingerprint(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def write(name, row):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/name).write_text(json.dumps(row, ensure_ascii=False, allow_nan=False, indent=2)+"\n", "utf8")


def flatten(curves):
    local, path, gap = curves
    return [*local, *vars(path).values(), gap]


@torch.inference_mode()
def probe(base, other):
    """Check real E parameters and neural features. This is not a listening score."""
    before = base.state_dict()
    after = other.state_dict()
    check(before.keys() == after.keys() and all(torch.equal(v, after[k]) for k,v in before.items()),
          "权重或缓冲区改变")
    rng = torch.Generator().manual_seed(2026)
    n = 96
    z = torch.randn(1, 192, n, generator=rng)
    phone = torch.randn(1, n, 768, generator=rng)
    acoustic = torch.zeros(1, n, 4)
    cues = torch.zeros(1, n, 4)
    def run(net, hz):
        return net.curves(z, hz, phone, torch.tensor([n]), acoustic, cues, Controls())
    slide = torch.linspace(120., 810., n)[None]
    for hz in [slide, torch.zeros_like(slide)]:
        left, right = [flatten(run(net, hz)) for net in (base, other)]
        check(all(torch.isfinite(a).all() and torch.equal(a, b) for a,b in zip(left,right,strict=True)),
              "连续有声或全静音对照有变化")
    hz = torch.zeros_like(slide)
    points = list(range(8, 89, 16))
    for i, f in zip(points, (110, 180, 220, 330, 440, 660), strict=True):
        hz[0, i:i+8] = f
    rows = {}
    for tag, net in (("legacy", base), ("voiced", other)):
        seen = {}
        def capture(name):
            def record(module, args):
                seen[name] = args[0]
            return record
        hooks = [layer.register_forward_pre_hook(capture(name)) for layer,name in
                 [(net.trunk.dec.control.context,"local"),(net.planner.context,"phrase"),
                  (net.delivery,"delivery")]]
        try:
            _, path, _ = run(net, hz)
        finally:
            for hook in hooks:
                hook.remove()
        rows[tag] = dict(local_nonzero=int(seen["local"][:, -1].count_nonzero()),
                         phrase_nonzero=int(seen["phrase"].data[:, -2].count_nonzero()),
                         speed_at_entry=seen["delivery"][0, 2, points].tolist(),
                         confidence_at_entry=path.confidence[0, 0, points].tolist())
    check(not rows["voiced"]["local_nonzero"] and not rows["voiced"]["phrase_nonzero"]
          and not any(rows["voiced"]["speed_at_entry"]), "恒音清浊边界仍有伪跳变")
    return dict(identical_tensors=len(before), all_voiced_exact=True, all_unvoiced_exact=True,
                hz=hz[0,points].tolist(), **rows)


def load_guide():
    """Validate the full source and all three cache links without starting separation."""
    src = p0_metrics.SOURCE
    sha = digest(src)
    check(sha == p0_metrics.SOURCE_SHA, "试听源校验不一致")
    stem = audio.decode(src, 0, None)
    n = len(stem)
    check(n == 12018720, "需要完整的《浪漫血液》")
    folder = full_separation.HOME / sha / f"0-{n}"
    evidence = []
    lead = None
    for main, dry in ((False,False), (True,False), (True,True)):
        key = full_separation.recipe(main, dry, "cuda")
        stem, data = stem_library.saved(folder/key, fingerprint(stem), n)
        check(stem is not None, "缺少完整或通过校验的分轨 "+key)
        evidence.append(data)
        if main and not dry:
            lead = stem
    _, integrity = guide_integrity.recover(lead, stem)
    # The A/B contrast must isolate the slope correction even when the guide
    # guard flags something. Audit the guard separately, do not splice here.
    return stem, dict(source_sha256=sha, caches=evidence, integrity=integrity,
                      guide_policy="same_raw_dereverb", guide_sha256=fingerprint(stem))


def edge_summary(hz, frames):
    """Internal 10 ms grid before padding. No score is inferred on silence."""
    v = hz > 0
    edge = np.r_[False, v[1:] != v[:-1]]
    p = np.log2(np.maximum(hz,70.)/330.)*v
    legacy = np.diff(p, prepend=p[0])
    updated = voiced_motion.voiced_delta(torch.from_numpy(p), torch.from_numpy(v)).numpy()
    check(not updated[edge].any() and np.array_equal(legacy[~edge], updated[~edge]),
          "差分未能严格限定在清浊边界")
    count = len(frames["A_code"])
    check(abs(len(hz)-count) <= 1 and len(hz) >= 7, "评分与差分时标不一致")
    near = np.convolve(np.pad(edge, (0, max(0, count-len(edge)))).astype(int),
                       np.ones(7, int), "same")[:count] > 0
    out = dict(onsets=int((edge & v).sum()), offsets=int((edge & ~v).sum()),
               original_phantom=int(np.count_nonzero(legacy[edge])), corrected_phantom=0,
               saturated_onsets=int((edge & v & (np.abs(legacy) >= .25)).sum()),
               voiced_slide_unchanged=True)
    a,b = frames["A_code"], frames["B_code"]
    for name, region in (("within_30ms", near), ("remaining", ~near), ("all", np.ones_like(near))):
        mask = region & (a > 0)
        out[name] = dict(reference=int(mask.sum()),
                         newly_detected=int(np.sum(mask & (a==3) & (b!=3))),
                         newly_missed=int(np.sum(mask & (b==3) & (a!=3))),
                         newly_matched=int(np.sum(mask & (a!=1) & (b==1))),
                         newly_unmatched=int(np.sum(mask & (b!=1) & (a==1))))
    return out


@torch.inference_mode()
def whole(base, other, index, metadata):
    guide, info = load_guide()
    device = "cpu"
    print("Analyzing full guide with RMVPE", flush=True)
    x, pitch, cuts, plan = voice.analyze(guide, device, 5)
    stats = {}
    reference = guide_auto.enhance(guide.copy(), pitch, report=stats)
    if not np.array_equal(guide, reference):
        x, pitch, cuts, plan = voice.analyze(reference, device, 5)
    check(plan["rvc_semitones"] == plan["backing_semitones"] == 5, "非统一升五半音")
    refined, repairs = stage06_infer.refine_pitch(x, pitch)
    factor = 2**(5/12)
    changed,_ = phrase_plan.plan(refined*factor)
    hz = np.where(changed == refined*factor, refined, changed/factor).astype("f")*factor
    info.update(auto_guide=stats, reference_sha=fingerprint(reference), pitch_sha=fingerprint(pitch),
                f0_repairs=repairs, seed=2026, cuts=cuts, index_rate=.52, lift=True,
                backend=device, before_mix=True, threads=torch.get_num_threads())
    hubert, retrieval = voice.load_hubert(device), voice.Retrieval(index)
    cache, tracks = {}, {}
    for mode, net in [("legacy",base), ("voiced",other)]:
        config = dict(plan, phrasing=False, retrieval_mode="base", noise_scale=.66666, synthesis_seed=2026)
        y = stage06_infer.synthesize(x, pitch, cuts, config, device, .52, reference,
            lambda i,n: print(f"{mode} {i}/{n}", flush=True),
            loaded=(hubert,net,40000,retrieval), feature_cache=cache)
        tracks[mode] = voice_body.lift_voice(y, pitch, enabled=True)
        check(tracks[mode].shape == (len(guide),) and np.isfinite(tracks[mode]).all(), "时长或干声数据异常")
    del hubert, retrieval, cache
    a,b = tracks.values()
    report = p0_metrics.evaluate(guide, a, other=b, pitch=5, include_frames=True)
    check(not np.array_equal(a,b), "对照干声完全相同，请检查推理路径")
    edges = edge_summary(hz, report["frames"])
    info.update(dry_sha={k:fingerprint(v) for k,v in tracks.items()},
                difference_rms=float(np.sqrt(np.mean((a-b)**2))))
    report.update(title="浪漫血液", labels={"A":"E 原差分", "B":"E 相邻有声差分"},
                  inputs=info, boundary=edges, model=metadata)
    check(stage06_preset() == metadata["preset"], "验证期间权重或索引已更新")
    p0_metrics.save(report, OUT/"浪漫血液")
    print(report["summary"], edges, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole", action="store_true", help="用已完成分离的整曲做同种子干声验证")
    args = parser.parse_args()
    model,index = local_voice("stage06")
    meta = dict(preset=stage06_preset(), revision=voiced_motion.VERSION,
                module_sha256=digest(Path(voiced_motion.__file__)), script_sha256=digest(Path(__file__)))
    base, _ = stage06_infer.load_trained(model, "cpu")
    other = voiced_motion.adapt(base)
    row = probe(base, other)
    print(row, flush=True)
    write("实权重校验.json", dict(**meta, probe=row))
    if args.whole:
        whole(base, other, index, meta)


if __name__ == "__main__":
    main()
