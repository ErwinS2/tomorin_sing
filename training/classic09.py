"""Matched whole-song comparison of E and TogetsuDo tomori-rvc, using the frozen J/K inputs."""
import argparse
import time

import numpy as np

from assets import ROOT, verified, digest
from cover import audio
from training import sources07 as src
from training.final07 import check, stem
from training.ablate07 import stamp

BASE = ROOT / "训练记录" / "经典对照09"
AUDITION = BASE / "试听"
NAMES = ("浪漫血液", "黑色幽默")


def inputs(i):
    frozen = src.freeze()
    x, row = src.load(i)
    plan = row["plan"]
    check(all(plan[k] == 7 for k in ("rvc_semitones", "backing_semitones", "voice_semitones"))
          and not plan["vocal_post_semitones"] and row["back"]["analysis_passes"] == 1
          and row["back"]["semitones"] == 7 and not row["back"]["fallbacks"], "声轨调性或分离结果变更")
    path, e = stem(i, "E", row)
    ref = x.get("ref", x["guide"])
    check(stamp(ref) == e["guide"] and stamp(x["hz"]) == e["pitch"]
          and e["plan"]["index_rate"] == frozen["rate"] == .52
          and e["device"] in ("cpu", "cuda") and e["seed"] == frozen["seed"] == 2026,
          "须复用 E 的导唱、音高与推理设置")
    meta = {k:e[k] for k in ("seed","guide","pitch","input","device","frames")}
    return x, row, ref, path, meta


def model():
    return verified("tomori/tomori.pth"), verified("tomori/tomori.index")


def classic(i, *, cpu=False):
    import torch
    from cover import voice
    from cover.voice_body import lift_voice
    from training import thermal
    torch.set_num_threads(6)
    x, row, ref, _, meta = inputs(i)
    net, index = model()
    meta["baseline_device"] = meta["device"]
    if cpu:
        meta["device"] = "cpu"
    device = meta["device"]
    if device == "cuda":
        thermal.pause_if_hot(block=True)
    plan = dict(row["plan"], synthesis_seed=meta["seed"])
    start = time.monotonic()
    def progress(done, total):
        if device == "cuda":
            thermal.pause_if_hot(block=True)
        if done == total or done % 5 == 1:
            print(NAMES[i], device, done, "/", total, round(time.monotonic()-start, 1), flush=True)

    raw = voice.convert(x["x"], x["hz"], row["cuts"], plan, device, .52, row["n"],
                        progress, net, index)
    # Classic uses the original guide-following envelope. E has its own internal controller.
    dry = lift_voice(audio.ride_voice(ref, raw), x["hz"], enabled=True)
    check(dry.shape == (row["n"],) and dry.dtype == np.float32 and np.isfinite(dry).all()
          and np.any(dry) and plan["index_rate"] == .52, "经典干声长度、数值或检索设置异常")
    folder = BASE / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"classic.npy"
    tmp = folder/"classic.part.npy"
    np.save(tmp, dry, allow_pickle=False)
    tmp.replace(path)
    src.write(path.with_suffix(".json"), dict(**meta, model_sha256=digest(net), index_sha256=digest(index),
              sha256=digest(path), pcm=stamp(dry), plan=plan, ride=True, lift=True))
    print("干声完成", NAMES[i], plan["rvc_sample_rate"], flush=True)


def read_classic(i, expected, row):
    file = BASE/str(i)/"classic.npy"
    meta = src.read(file.with_suffix(".json"))
    net, index = model()
    check(meta.get("baseline_device", meta["device"]) == expected["device"]
          and meta["device"] in ("cpu", expected["device"])
          and all(meta[k] == v for k, v in expected.items() if k != "device") and meta["model_sha256"] == digest(net)
          and meta["index_sha256"] == digest(index) and meta["sha256"] == digest(file)
          and meta["ride"] and meta["lift"] and meta["plan"]["index_rate"] == .52
          and all(meta["plan"][k] == v for k, v in row["plan"].items()), "经典版干声来源异常")
    y = np.load(file, mmap_mode="r", allow_pickle=False)
    check(y.shape == (row["n"],) and meta["pcm"] == stamp(y), "经典干声 PCM 不匹配")
    return file, meta


def mix(i):
    from cover import whole, studio_plugins, fusion_vst
    from training.scores07 import mix_check
    from training.mix_ab07 import PLUGINS
    x, row, _, _, expected = inputs(i)
    file, meta = read_classic(i, expected, row)
    plugins = {k:digest(v) for k, v in {**studio_plugins.PATHS, **fusion_vst.FX}.items()}
    e = src.read(src.BASE/str(i)/"mix"/"E.json")
    check(set(plugins) == PLUGINS and plugins == e["plugins"] and e["band"] == row["files"]["band"],
          "插件或 J 伴奏与 E 不同")
    print("K 混音", NAMES[i], flush=True)
    y = np.load(file, allow_pickle=False)
    master, wet, _, band, metrics = whole.render(
        x["song"], x["band"], y, x["guide"], x["hz"], 7, 0., .08,
        compress=True, mode="whole", original_lead=x["lead"])
    prod = metrics["production"]
    check(not prod["fallbacks"] and set(prod["plugins"]) == PLUGINS
          and "Pro-C 2 · 总线" in prod["plugin_settings"], "插件异常 "+str(prod["fallbacks"]))
    test = mix_check(master, wet, band, metrics["mix_gain_db"])
    check(test["passed"] and len(master) == row["n"], "混音验收失败 "+str(test))
    path = file.with_name("mix.npy")
    tmp = file.with_name("mix.part.npy")
    np.save(tmp, master, allow_pickle=False)
    tmp.replace(path)
    src.write(path.with_suffix(".json"), dict(sha256=digest(path), test=test, voice=meta["sha256"],
              source=meta["input"], band=row["files"]["band"], plugins=plugins, metrics=metrics))
    print("完成", NAMES[i], test, flush=True)


def score(i):
    from training import scores07
    from training.score_arms07 import RULE_DIGEST
    x, row, _, e, expected = inputs(i)
    c, _ = read_classic(i, expected, row)
    reference = scores07.prepare(x["guide"], x["hz"], steps=7)
    check(reference.info["rules_sha256"] == RULE_DIGEST, "评分标准已改变")
    metrics = {}
    for key, path in (("E",e), ("C",c)):
        y = np.load(path, mmap_mode="r", allow_pickle=False)
        result = scores07.evaluate_prepared(reference, y)
        check(result["dry_sha256"] == src.read(path.with_suffix(".json"))["pcm"], "评分对象改变")
        metrics[key] = result
        print(NAMES[i], key, result["score"], result["pitch"], flush=True)
    old = src.read(src.BASE/"配对评分.json")["songs"][str(i)]["arms"]["E"]["metrics"]
    check(abs(old["score"] - metrics["E"]["score"]) < .001, "无法复现 E 基准分数")
    src.write(BASE/str(i)/"评分.json", dict(versions=metrics,
              pair=scores07.compare(metrics["C"], metrics["E"])))


def cpu_control(i):
    """Quantify the device change without altering the previous E masters."""
    import torch
    from assets import local_voice
    from cover import stage06_infer, voiced_motion
    from cover.voice_body import lift_voice
    from training import scores07
    torch.set_num_threads(5)
    x, row, ref, e, meta = inputs(i)
    plan = dict(row["plan"], synthesis_seed=meta["seed"])
    bundle = stage06_infer.bundle(*local_voice("stage06"), "cpu")
    bundle = voiced_motion.configure(bundle, plan, "legacy")
    def progress(n, total):
        if n == 1 or n % 5 == 0 or n == total:
            print("E CPU", NAMES[i], n, "/", total, flush=True)
    y = stage06_infer.synthesize(x["x"], x["hz"], row["cuts"], plan, "cpu",
                                  .52, ref, progress, loaded=bundle)
    dry = lift_voice(y, x["hz"], enabled=True)
    metrics = scores07.evaluate(x["guide"], x["hz"], dry, steps=7)
    old = src.read(src.BASE/"配对评分.json")["songs"][str(i)]["arms"]["E"]["metrics"]
    check(old["dry_sha256"] == stamp(np.load(e, mmap_mode="r", allow_pickle=False)), "E 基准已变化")
    difference = scores07.compare(old, metrics)
    print(NAMES[i], "E", old["score"], "CPU", metrics["score"], "差值", difference["delta"], flush=True)
    src.write(BASE/str(i)/"同设备复核.json", dict(baseline=meta["device"], control="cpu",
              baseline_pcm=old["dry_sha256"], source=meta["input"], metrics=metrics, difference=difference))


def samples(path):
    y = np.load(path, mmap_mode="r", allow_pickle=False)
    return np.repeat(y[:,None], 2, axis=1) if y.ndim == 1 else y


def paired_target(original, versions):
    """Retain exactly the old E gain unless either master needs extra headroom."""
    levels = [original, -16., *(v["lufs"]-v["peak"]-1.25 for v in versions.values())]
    check(all(np.isfinite(x) for x in levels), "无有效响度")
    return min(levels)


def emit(path, file, m, target, n, reuse=None):
    import soundfile as sf
    tmp = file.with_suffix(".part.wav")
    check(not tmp.exists() and not tmp.is_symlink(), "存在未完成的导出，请先核实")
    gain = target-m["lufs"]
    try:
        if reuse:
            old, audit = reuse
            check(digest(old) == audit["sha256"] and audit["input"] == m["input"]
                  and abs(audit["output_lufs"]-target) < .005, "E 音频不匹配")
            gain = audit["gain_db"]
            tmp.hardlink_to(old)
        else:
            y = samples(path)
            for _ in range(3):
                audio.save(tmp, y*np.float32(audio.gain(gain)), final=True)
                level = float(audio.loudness(sf.read(tmp, dtype="float32", always_2d=True)[0]))
                if abs(target-level) < .004:
                    break
                gain += target-level
        out, sr = sf.read(tmp, dtype="float32", always_2d=True)
        peak, level = float(audio.true_peak(out)), float(audio.loudness(out))
        check(sr == 44100 and sf.info(tmp).subtype == "PCM_24" and out.shape == (n,2)
              and peak <= -1.1 and abs(level-target) < .005, "成品格式、真峰或响度验收失败")
        m.update(gain_db=gain, output_lufs=level, output_peak=peak, frames=n, sha256=digest(tmp))
        if not file.exists() or not tmp.samefile(file):
            tmp.replace(file)
    finally:
        tmp.unlink(missing_ok=True)


def publish():
    from training import scores07, seven_listen
    old = src.read(src.BASE/"试听"/"验收.json")
    results, pairs = {}, []
    for i in (0,1):
        _, row, _, e, expected = inputs(i)
        c, _ = read_classic(i, expected, row)
        report = src.read(BASE/str(i)/"评分.json")
        dry = {"E":e, "C":c}
        masters = {"E":src.BASE/str(i)/"mix"/"E.npy", "C":c.with_name("mix.npy")}
        plugins = src.read(src.BASE/str(i)/"mix_ab07.json")["inputs"]["vst3"]
        for version, path in masters.items():
            v = src.read(path.with_suffix(".json"))
            check(v["test"]["passed"] and v["source"] == expected["input"]
                  and v["voice"] == digest(dry[version]) and v["band"] == row["files"]["band"]
                  and v["plugins"] == plugins and not v["metrics"]["production"]["fallbacks"]
                  and digest(path) == v["sha256"], "混音来源变动")
            check(report["versions"][version]["dry_sha256"] == stamp(np.load(dry[version], mmap_mode="r", allow_pickle=False)),
                  "评分音频变动")
        pairs.append(scores07.compare(report["versions"]["C"], report["versions"]["E"]))
        dest = AUDITION/str(i)
        dest.mkdir(parents=True, exist_ok=True)
        for kind, paths in (("dry",dry), ("mix",masters)):
            key = f"{i}/{kind}"
            data = {}
            for v, path in paths.items():
                y = samples(path)
                data[v] = dict(lufs=float(audio.loudness(y)), peak=float(audio.true_peak(y)), input=digest(path))
                del y
            original = old[key]["target_lufs"]
            target = paired_target(original, data)
            for v, path in paths.items():
                file = dest/f"{v}_{kind}.wav"
                reuse = None
                if v == "E" and target == original:
                    reuse = (src.BASE/"试听"/str(i)/file.name, old[key]["versions"]["E"])
                emit(path, file, data[v], target, row["n"], reuse)
            spread = abs(data["E"]["output_lufs"] - data["C"]["output_lufs"])
            check(spread < .01, "响度差未达标")
            results[key] = dict(versions=data, target_lufs=target, spread=spread, seconds=row["seconds"])
            print(NAMES[i], kind, target, spread, flush=True)
    seven_listen.tracks(BASE, results, "EC")
    src.write(AUDITION/"验收.json", results)
    src.write(BASE/"对比.json", dict(versions=["经典", "E"], songs=pairs, overall=scores07.aggregate(pairs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["dry", "mix", "score", "control", "publish"])
    parser.add_argument("song", type=int, nargs="*")
    parser.add_argument("--cpu", action="store_true", help="显卡繁忙时改由 CPU 生成经典版")
    args = parser.parse_args()
    if any(i not in (0,1) for i in args.song) or (args.step == "publish" and args.song):
        parser.error("曲目编号只支持 0 和 1，发布时请省略编号")
    for i in args.song or (0, 1):
        if args.step == "dry":
            classic(i, cpu=args.cpu)
        elif args.step == "mix":
            mix(i)
        elif args.step == "score":
            score(i)
        elif args.step == "control":
            cpu_control(i)
    if args.step == "publish":
        publish()


if __name__ == "__main__":
    main()
