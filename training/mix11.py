"""Render and verify the +7, J/K and J/dual-K full-song comparisons on CPU.

python -m training.mix11 0 E      # E dry -> E + J + K
python -m training.mix11 0 G      # same G dry -> G + J + K, G + J + dual-K
python -m training.mix11 0 G --verify
Use 1 for the second song. Render in the normal desktop VST3 environment.
"""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

from assets import digest
from cover import transient11 as fast, whole
from training import scores07, sources11 as src, transient11 as audit
from training.transient11 import require


def _checked_input(i, version):
    require(i in (0, 1) and version in ("E", "G"), "只允许本轮两首歌及 E、G 干声")
    src.freeze()
    lock = audit.verify()
    x, row = src.load(i)
    plan, j = row["plan"], row["back"]
    require(plan["rvc_semitones"] == plan["backing_semitones"] == plan["voice_semitones"] == 7
            and plan["vocal_post_semitones"] == 0 and j["mode"] == "parts"
            and j["semitones"] == 7 and not j["fallbacks"] and j["analysis_passes"] == 1,
            "J 伴奏或 +7 调号不符")
    folder = src.BASE/str(i)
    source = digest(folder/"source.json")
    path = folder/"dry"/(version+".npy")
    meta = src.read(path.with_suffix(".json"))
    require(meta["sha256"] == digest(path) and meta["input"] == source
            and meta["frames"] == row["n"] and meta["seed"] == meta["plan"]["synthesis_seed"] == 2026
            and not meta.get("disabled"), "干声指纹、参考或推理参数异常")
    require(meta["plan"]["voice_semitones"] == meta["plan"]["backing_semitones"] == 7
            and meta["plan"]["rvc_semitones"] == 7 and meta["plan"]["vocal_post_semitones"] == 0,
            "干声调号不符")
    dry = np.load(path, mmap_mode="r", allow_pickle=False)
    require(dry.shape == (row["n"],) and dry.dtype == np.float32 and np.isfinite(dry).all()
            and np.max(abs(dry)) > 1.e-6, "干声格式、电平或时长错误")
    for value in x.values():
        value.setflags(write=False)
    proof = dict(voice=meta["sha256"], source=source, band=row["files"]["band"],
                 plugins={k:digest(p) for k,p in audit.PLUGINS.items()}, lock=lock,
                 voice_json=digest(path.with_suffix(".json")), script=digest(Path(__file__)))
    return folder/"mix", x, dry, proof


def _chain(prod, stage):
    fx = prod["plugin_settings"]
    require(not prod["fallbacks"] and len(prod["plugins"]) == len(audit.PLUGINS) == 6
            and set(prod["plugins"]) == set(audit.PLUGINS) and set(audit.PLUGINS) <= set(fx),
            "K 插件不齐全或发生回退 " + str(prod["fallbacks"]))
    require(prod["parameters"]["compress"] and prod["parameters"]["room"] == .08
            and fx["Pro-C 2"]["ratio"] == "2.00:1" and fx["Pro-C 2 · 总线"]["ratio"] == "1.35:1",
            "原 K 主唱压缩、总线或混响不符")
    require(prod.get("peak_compressor") == stage, "快压参数或处理结果不符")


def _print_mix(x, dry, stage):
    render = fast.render if stage is not None else whole.render
    master, wet, direct, back, metrics = render(
        x["song"], x["band"], dry, x["guide"], x["hz"], 7, 0., .08,
        compress=True, mode="whole", original_lead=x["lead"])
    _chain(metrics["production"], stage)
    require(master.shape == (len(dry),2) and master.dtype == np.float32
            and direct.shape == dry.shape, "成品或主唱不在同一时间轴上")
    test = scores07.mix_check(master, wet, back, metrics["mix_gain_db"])
    require(test["passed"], "成品峰值、响度或分轨还原不合格 " + str(test))
    return master, direct, dict(test=test, metrics=metrics)


def _comparison(dry, first, k, k2, stage):
    changes = dict(fast=audit.compare(dry, first), dual=audit.compare(k, k2))
    checks = dict(fast=audit.guards(changes["fast"], stage), dual=audit.guards(changes["dual"]))
    effective = (changes["dual"]["spike_reduction_mean_db"] or 0.) > .05
    passed = effective and all(v["passed"] for v in checks.values())
    return dict(passed=passed, effective=effective, tests=checks, changes=changes,
                reports=dict(dry=dry[0], fast=first[0], K=k[0], K2=k2[0]), stage=stage)


def _report(title, folder, original, dual):
    result = dual["compression"]
    stage, metrics = result["stage"], result["changes"]["dual"]
    def db(n):
        return f"{n:.3f}" if n is not None else "不可测"
    def counts(tag):
        on = result["reports"][tag]["onsets"]
        return f'{on["weak"]} / {on["lost"]}'
    rows = [
        f"# 《{title}》+7 半音双级压缩对照",
        "", "G 与 G2 使用同一浮点干声、同一份 J 伴奏及原 K 完整流程。G2 只在主唱进入 K 前增加快压。",
        "", "**" + ("通过" if result["passed"] else "未通过") + "双级压缩验收。** "
        "保护指标取主唱分轨，按导唱有效帧中位电平对齐。真峰值和响度取等响调整前的整曲混音。",
        "", "| 阶段 | 偏弱字头 / 疑似丢失 | 混音 LUFS | 真峰值 dBTP |",
        "|---|---:|---:|---:|",
        f'| G 干声 | {counts("dry")} | — | — |',
        f'| G 仅快压 | {counts("fast")} | — | — |']
    for label, tag, data in (("原 K","K",original), ("双级","K2",dual)):
        check = data["test"]
        rows.append(f'| {label} | {counts(tag)} | {check["lufs"]:.2f} | {check["dbtp"]:.2f} |')
    rows.extend(["",
        f'- 快压最大降幅 {stage["reduction_max_db"]:.2f} dB，超过 0.1 dB 共 {stage["above_01_s"]:.2f} 秒。',
        f'- 双级相对原 K 的候选峰平均降幅 {db(metrics["spike_reduction_mean_db"])} dB，'
        f'降幅 P95 为 {db(metrics["spike_reduction_p95_db"])} dB。',
        f'- 各音区声身电平变化最大 {metrics["body_max_abs_db"]:.3f} dB，'
        f'音高命中率变化 {metrics["pitch_delta_pp"]:+.3f} 个百分点。'])
    for key, name in (("fast","快压"), ("dual","双级")):
        if not result["tests"][key]["passed"]:
            rows.append(f'- {name}未通过的项目为 ' + "、".join(result["tests"][key]["reasons"]) + "。")
    if not result["effective"]:
        rows.append("- 双级对候选峰的平均降幅未达到预设标准。")
    rows.extend(["", "[原 K](G.json) · [双级及全部指标](G2.json) · "
                 "[历史校验与门槛](../../双级压缩/历史试验.md)", ""])
    (folder/"双级压缩.md").write_text("\n".join(rows), encoding="utf8")


def _save(folder, tag, master, manifest):
    target = folder/(tag+".npy")
    temp = target.with_suffix(".part.npy")
    np.save(temp, master, allow_pickle=False)
    temp.replace(target)
    manifest.update(sha256=digest(target))
    src.write(target.with_suffix(".json"), manifest)


def _verify(folder, tags, proof, n):
    records = {}
    for tag in tags:
        path = folder/(tag+".npy")
        data = src.read(path.with_suffix(".json"))
        require(all(data[k] == v for k,v in proof.items()) and data["sha256"] == digest(path)
                and data["test"]["frames"] == n and data["test"]["passed"] and data["arm"] == tag,
                "混音音轨或对照条件改变 " + tag)
        stage = None
        if tag == "G2":
            require(data["control"] == digest(folder/"G.json"), "原 K 对照记录已改变")
            stage = data["compression"]["stage"]
        _chain(data["metrics"]["production"], stage)
        records[tag] = data
    return records


def mix(i, version, *, verify=False):
    folder, x, dry, proof = _checked_input(i, version)
    tags = ("E",) if version == "E" else ("G", "G2")
    if verify or all((folder/(tag+".json")).exists() for tag in tags):
        return _verify(folder, tags, proof, len(dry))
    folder.mkdir(exist_ok=True)
    ref = audit.reference(x["guide"], x["hz"], dry)
    print(src.NAMES[i], version, "原 K", flush=True)
    master, direct, data = _print_mix(x, dry, None)
    original = audit.measure(ref, direct)
    data.update(proof, arm=version, direct=original[0])
    _save(folder, version, master, data)
    del master, direct
    if version == "G":
        # Evaluate a separate control copy. The actual render below takes the
        # untouched dry vocal, never the already compressed control signal.
        raw = audit.measure(ref, dry)
        probe, stage = fast.fast(dry)
        first = audit.measure(ref, probe)
        del probe
        print(src.NAMES[i], "G2 双级", flush=True)
        master, direct, dual = _print_mix(x, dry, stage)
        second = audit.measure(ref, direct)
        result = _comparison(raw, first, original, second, stage)
        dual.update(proof, arm="G2", direct=second[0], compression=result, control=digest(folder/"G.json"))
        _save(folder, "G2", master, dual)
        _report(src.NAMES[i], folder, data, dual)
        print("压缩验收", result["passed"], result["changes"]["dual"], flush=True)
    return _verify(folder, tags, proof, len(dry))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("song", type=int, choices=(0,1))
    parser.add_argument("version", choices=("E","G"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    records = mix(args.song, args.version, verify=args.verify)
    for name, record in records.items():
        print(name, record["test"], flush=True)
    if "G2" in records and not records["G2"]["compression"]["passed"]:
        raise SystemExit("双级压缩未通过预设门槛，请保留并披露对照结果")
