"""CPU-only, full-song local bypass probes on the frozen E + J + K path.

Run python -m training.mix_ab07 0 (or 1). All comparisons are OFF minus ON.
Only the K probes propagate to a common pre-master bus. Insert probes measure
the immediate module boundary, not three alternate downstream renders.
"""
import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

import numpy as np
from scipy import signal

from cover import audio, production as p, fusion as h, whole as k
from cover import studio_plugins as sp, fusion_vst as fv
from training import sources07 as source

SR = audio.SR
BANDS = {"body": (180, 900), "edge": (2350, 4750), "hf": (4000, 14000)}
PLUGINS = {"Pro-DS", "Pro-C 2", "ValhallaPlate", "Pro-Q 4", "Saturn 2", "ValhallaVintageVerb"}
C_HOST = "cover.studio_plugins"
H_HOST = "cover.fusion_vst"
HOSTS = (C_HOST, H_HOST)
# Keys are also used to reject partial runs.
STAGES = {
    "C_deharsh": "C 动态高频收敛 · 保留静态均衡与响度匹配",
    "DS": "Pro-DS · 主唱",
    "C2": "Pro-C 2 · 主唱",
    "C_carve": "C 中央避让 · 伴奏",
    "H_coord": "H 频带协调 · 主唱",
    "Q4": "Pro-Q 4 · 含静态与动态均衡",
    "Saturn": "Saturn 2 · 仅低通支路",
    "H_ride": "H 短时音量 · 主唱",
    "Plate": "ValhallaPlate · H 主唱混响中移除长尾",
    "Verb_v": "VintageVerb · H 主唱混响中移除早反射",
    "Verb_b": "VintageVerb · 移除伴奏发送返回",
    "bus": "Pro-C 2 · H 总线联动增益",
    "K_centre": "K 中央避让",
    "K_ride": "K 乐句电平与前后距离",
    "K_return": "K 混响跟随 · 保留 H 的混响",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def energy(x):
    return float(np.mean(x*x, dtype=np.float64))


def db(a, b):
    return 10*np.log10(np.maximum(a, 1.e-16)/np.maximum(b, 1.e-16))


def pair(off, on):
    """Absolute RMS, band power ratios and active 100 ms deltas. No endpoint cuts."""
    check(off.shape == on.shape and off.ndim in (1, 2) and len(on) >= SR and
          (on.ndim == 1 or on.shape[1] == 2) and np.isfinite(off).all() and
          np.isfinite(on).all(), "长度、声道或电平异常")
    hop = SR//10
    def levels(x):
        a = np.pad(x.reshape(len(x), -1), ((0, -len(x) % hop), (0, 0)))
        return np.mean(a.reshape(len(a)//hop, -1)**2, 1, dtype=np.float64)
    before, after = energy(off), energy(on)
    check(min(before, after) > 1.e-14, "全曲无信号")
    a, b = levels(off), levels(on)
    active = a > max(1.e-12, a.max()*.001)
    delta = db(a, b)
    strongest = int(np.argmax(np.where(active, abs(delta), -1.)))
    out = dict(frames=len(on), off_sha256=sha(off), on_sha256=sha(on),
               off_rms_dbfs=float(db(before, 1)), on_rms_dbfs=float(db(after, 1)),
               delta_db=float(db(before, after)), residual_db_rel_on=float(db(energy(off-on), after)),
               active_blocks=int(active.sum()), abs_delta_p95_db=float(np.percentile(abs(delta[active]), 95)),
               max_abs_at_s=strongest/10, signed_at_max_db=float(delta[strongest]))
    for label, band in BANDS.items():
        sos = signal.butter(2, band, btype="bandpass", fs=SR, output="sos").astype("f")
        x, y = (energy(signal.sosfilt(sos, data, axis=0)) for data in (off, on))
        out[label+"_db"] = float(db(x, y))
    return out


def plugin_host(module, folder):
    """Same VST hosts, presets, compensation and validation. Observe float boundaries."""
    taps = {}
    if module == C_HOST:
        # Both inserts operate on duplicated mono. Crop only the host's padding.
        original = sp.validate
        def observe(x, y, name):
            original(x, y, name)
            if name in ("Pro-DS", "Pro-C 2"):
                taps["DS" if name == "Pro-DS" else "C2"] = pair(
                    x[0, SR//2:-SR], y[0, SR//2:-SR])
        with patch.object(sp, "validate", observe):
            sp.process(folder)
    elif module == H_HOST:
        spec = source.read(folder/"cfg.json")
        old_late, old_send, old_match = p.late_return, h.normalize_return, p.match

        class Probe(fv.Inserts):
            def tone(self, x):
                y = super().tone(x)
                taps["Q4"] = pair(x, y)
                return y

            def tape(self, x):
                y = super().tape(x)
                taps["Saturn"] = pair(x, y)
                return y

            def glue(self, x, threshold):
                gain, err = super().glue(x, threshold)
                taps["bus"] = pair(x, x*gain[:, None])
                return gain, err

        def ride(x, reference, **kw):
            y = old_match(x, reference, **kw)
            curve = np.load(folder/"ride.npy", allow_pickle=False)
            taps["H_ride"] = pair(y, p.apply_frames(y, 10**(curve/20)))
            return y

        def returns(x, raw, amount):
            early = old_late(x, raw, amount)
            plate = np.load(folder/"late.npy", mmap_mode="r", allow_pickle=False)
            tail = plate*np.float32(spec["late"])
            both = x[:, None]+early+tail
            taps["Plate"] = pair(x[:, None]+early, both)
            taps["Verb_v"] = pair(x[:, None]+tail, both)
            return early

        def send(raw, band, amount):
            reply = old_send(raw, band, amount)
            taps["Verb_b"] = pair(band, band+reply)
            return reply

        with patch.object(fv, "Inserts", Probe), patch.object(p, "late_return", returns), \
             patch.object(h, "normalize_return", send), patch.object(p, "match", ride):
            fv.run(folder)
    else:
        raise ValueError("未知宿主")
    source.write(folder/"tap.json", taps)

def trace_h(inputs, dry, taps):
    old_run = subprocess.run
    shape, carve, coordinate, smooth = p.shape, p.carve, h.coordinate, p.smooth

    def launch(cmd, **kw):
        if len(cmd) < 3 or cmd[-3] != "-m" or cmd[-2] not in HOSTS:
            return old_run(cmd, **kw)
        host, job = cmd[-2:]
        print("VST3", host, flush=True)
        result = old_run([*cmd[:-2], "training.mix_ab07", "--host", host, job], **kw)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf8", "replace")[-200:])
        taps.update(source.read(Path(job)/"tap.json"))
        return result

    def dynamic(*args):
        on = shape(*args)
        # 1.7 is the frozen shape() smoother on the excessive edge only.
        hits = []
        def inactive(x, width):
            if width == 1.7:
                hits.append(width)
                return np.zeros_like(x)
            return smooth(x, width)
        with patch.object(p, "smooth", inactive):
            off = shape(*args)
        check(len(hits) == 1, "动态高频路径已改变")
        taps["C_deharsh"] = pair(off[0], on[0])
        return on

    def observe(fn, key):
        def call(x, other):
            result = fn(x, other)
            taps[key] = pair(x, result[0])
            return result
        return call

    with patch.object(subprocess, "run", launch), patch.object(p, "shape", dynamic), \
         patch.object(p, "carve", observe(carve, "C_carve")), \
         patch.object(h, "coordinate", observe(coordinate, "H_coord")):
        _, wet, direct, back, row = h.render(
            inputs["song"], inputs["band"], dry, inputs["guide"], inputs["hz"],
            7, 0., .08, compress=True, original_lead=inputs["lead"])
    production = row["production"]
    check(not production["fallbacks"] and set(production["plugins"]) == PLUGINS
          and "Pro-C 2 · 总线" in production["plugin_settings"], "插件降级 "+str(production["fallbacks"]))
    return wet, direct, back, production


def trace_k(inputs, wet, direct, back, production, taps):
    # K has no nonlinearity after the stem summation. Keep raw float bus levels.
    args = (inputs["song"], inputs["guide"], inputs["lead"],
            wet, direct, back, production, 0., .08)
    gain, depth, active, stats = k.perspective(
        direct, back, inputs["guide"], inputs["song"], inputs["lead"])
    zeros = np.zeros_like(gain)
    def render(mode):
        with ExitStack() as ctx:
            # k.finish writes return_db and centre into the perspective statistics.
            # Give each render its own dict so the last bypass cannot relabel ON.
            g, d = (zeros, zeros) if mode == "K_ride" else (gain, depth)
            state = (g, d, active, stats.copy())
            ctx.enter_context(patch.object(k, "perspective", return_value=state))
            ctx.enter_context(patch.object(p, "master", lambda song, b, w: (w+b, {})))
            if mode == "K_centre":
                ctx.enter_context(patch.object(k, "spacing", lambda x, b, a: (b, [])))
            if mode == "K_return":
                ctx.enter_context(patch.object(k, "space_gain", return_value=zeros))
            return k.finish(*args)
    base, _, _, _, info = render("on")
    for key in ("K_centre", "K_ride", "K_return"):
        taps[key] = pair(render(key)[0], base)
    return info["production"]["whole"]


def frozen_inputs(i):
    source.freeze()
    inputs, row = source.load(i)
    folder = source.BASE/str(i)
    path = folder/"dry"/"E.npy"
    meta = source.read(path.with_suffix(".json"))
    dry = np.load(path, mmap_mode="r", allow_pickle=False)
    plan = row["plan"]
    check(meta["input"] == source.digest(folder/"source.json") and not meta["disabled"]
          and meta["seed"] == 2026 and meta["sha256"] == source.digest(path)
          and meta["pcm"] == sha(dry) and dry.dtype == np.float32 and
          dry.shape == (row["n"],) and np.isfinite(dry).all(), "E 干声来源或时间轴变化")
    check(plan["voice_semitones"] == plan["backing_semitones"] == 7
          and row["back"]["analysis_passes"] == 1 and not row["back"]["fallbacks"]
          and meta["pitch"] == sha(inputs["hz"]) and meta["guide"] == sha(inputs.get("ref", inputs["guide"])),
          "音高、导唱或 J 伴奏变化")
    plugins = {**sp.PATHS, **fv.FX}
    check(set(plugins) == PLUGINS and all(f.is_file() for f in plugins.values()), "插件不完整")
    hashes = dict(source=row["source"], baseline=row["baseline"], input=meta["input"],
                  E=meta["sha256"], E_meta=source.digest(path.with_suffix(".json")),
                  files=row["files"], probe=source.digest(Path(__file__)),
                  vst3={name: source.digest(file) for name, file in plugins.items()})
    return folder, inputs, dry, hashes

def markdown(title, result):
    lines = [f"# 《{title}》混音保护逐项消融", "",
             "整曲 E 干声和 J 伴奏均升 7 半音，启用压缩，混响 8%，增益 0 dB。六款本机插件均生效，无内置回退。",
             "以下为旁路减启用，单位 dB。正数表示撤去该项后更响。全曲均方根和分频带能量都在相同前级上测量，不做等响补偿。",
             "前十二项只测所在处理级的局部差异。插件延迟由原宿主补偿，去掉宿主首尾填充。Pro-Q 4 旁路整个实例。",
             "最后三项用同一份 H 浮点分轨重算 K，每次仅关一个控制，比较恒定输出增益前的立体声混音。关闭乐句时同时撤去其距离控制，其他机制照常响应。",
             "P95 对旁路电平距最响块 30 dB 以内的 100 毫秒块，统计绝对差的第 95 百分位。三段滤波使用二阶巴特沃斯带通。",
             "不同处理级不能按数值相加或排名。该表用于定位作用位置，不能证明主观改善，也不纳入干声晋级评分。", "",
             "| 旁路项 | 全频 | 180–900 Hz | 2350–4750 Hz | 4–14 kHz | 全频 P95 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, label in STAGES.items():
        r = result["probes"][name]
        lines.append(f'| {label} | {r["delta_db"]:+.4f} | {r["body_db"]:+.4f} | {r["edge_db"]:+.4f} | '
                     f'{r["hf_db"]:+.4f} | {r["abs_delta_p95_db"]:.4f} |')
    return "\n".join(lines+["", "[输入指纹、各级旁路与启用信号指纹及实测参数](mix_ab07.json)", ""])


def main(i):
    folder, inputs, dry, hashes = frozen_inputs(i)
    taps = {}
    wet, direct, back, production = trace_h(inputs, dry, taps)
    print("K", i, flush=True)
    whole = trace_k(inputs, wet, direct, back, production, taps)
    check(set(taps) == set(STAGES) and all(v["frames"] == len(dry) for v in taps.values()),
          "缺少消融或时间轴不一致")
    check(taps["DS"]["on_sha256"] == taps["C2"]["off_sha256"] and
          len({t["on_sha256"] for k, t in taps.items() if k.startswith("K_")}) == 1,
          "插件或 K 参照发生变化")
    check(frozen_inputs(i)[3] == hashes, "运行时输入已经改变")
    result = dict(inputs=hashes, frames=len(dry), pitch=7, gain=0, room=.08, compress=True,
                  plugins=production["plugins"], settings=production["plugin_settings"],
                  fallbacks=production["fallbacks"], whole=whole, sign="off - on",
                  bands=BANDS, labels=STAGES, probes=taps)
    source.write(folder/"mix_ab07.json", result)
    (folder/"混音消融.md").write_text(markdown(("浪漫血液", "黑色幽默")[i], result), "utf8")
    print("OK", i, len(taps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("song", nargs="?", type=int, choices=[0, 1])
    parser.add_argument("--host", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.host:
        plugin_host(args.host[0], Path(args.host[1]))
    elif args.song is not None:
        main(args.song)
    else:
        parser.error("请选择 0 或 1")
