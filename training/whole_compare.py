"""Rebuild the H/K whole-song comparison without running separation or VC."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import soundfile as sf

from assets import ROOT, digest, stage06_preset
from cover import audio, whole


BASE = ROOT / "训练记录" / "制作04-整曲融合"
SHARED = BASE / "共享输入"
SOURCE = ROOT / "输入" / "整曲对照" / "林俊杰 - 浪漫血液.m4a"
SHA = "a74b99107c6c43e620fdf94f6d973bd4afd8d3530f1c089168d8488273798e01"
TAKE = ROOT / "输出" / "浪漫血液_K整曲融合"
NAMES = ("05_AI干声.wav", "06_AI人声混音轨.wav", "07_混音用伴奏.wav")
PLUGINS = {"Pro-DS", "Pro-C 2", "Pro-Q 4", "Saturn 2", "ValhallaPlate", "ValhallaVintageVerb"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n", "utf8")


def load():
    reports = list((BASE/"H").glob("*/处理记录.json"))
    require(len(reports) == 1, "需要唯一 H 整曲基准")
    folder = reports[0].parent
    row = read(reports[0])
    shared = read(SHARED/"参数.json")
    n = row["samples_per_channel"]
    require(digest(SOURCE) == row["input_sha256"] == SHA and row["full_song"] and
            row["offset_seconds"] == 0 and 272.50 < n/audio.SR < 272.58, "原曲或时长不符")
    e = stage06_preset()
    require(row["model_sha256"] == e["weights"] and row["index_sha256"] == e["index"]
            and row["index_rate"] == .52 and row["voice_preset"] == "stage06", "需要 E 版")
    require(row["mix_mode"] == "fusion" and row["backing_mode"] == "parts"
            and row["quality"] == "full" and row["lead_only"] and row["dereverb"]
            and row["lift"] and row["auto_guide"] and row["compress"] and shared["compress"]
            and row["voice_semitones"] == row["backing_semitones"] == shared["steps"] == 5
            and row["vocal_gain_db"] == shared["gain"] == 0 and row["room"] == shared["room"] == .08,
            "H 或 J 的设置不符")
    require(not row["production"]["fallbacks"] and set(row["production"]["plugins"]) == PLUGINS
            and "Pro-C 2 · 总线" in row["production"]["plugin_settings"] and
            row["backing_processing"]["analysis_passes"] == 1, "混音插件或伴奏分析降级")
    x = {}
    for k in ("song", "lead", "guide", "dry", "band", "hz"):
        name = SHARED/(k+".npy")
        require(shared["files"][k] == digest(name), "共享输入不符 "+k)
        a = np.load(name, mmap_mode="r", allow_pickle=False)
        require(np.isfinite(a).all() and (a.ndim == 1 if k == "hz" else
                a.shape == ((n,) if k == "dry" else (n, 2))), "共享输入无效 "+k)
        x[k] = a
    for key, name in zip(("direct", "wet", "back"), NAMES):
        path = folder/name
        a, sr = sf.read(path, dtype="float32")
        require(sf.info(path).subtype == "FLOAT" and sr == audio.SR and np.isfinite(a).all()
                and a.shape == ((n,) if key == "direct" else (n, 2)), "混音分轨无效 "+key)
        x[key] = a
    original = next(folder.glob("成品*.wav"))
    base = (x["back"]+x["wet"])*np.float32(audio.gain(row["mix_gain_db"]))
    require(np.max(abs(base - sf.read(original, dtype="float32")[0])) < 4.e-7, "H 分轨复加不符")
    return folder, row, x, base


def check_audio(path, n):
    info = sf.info(path)
    require(info.samplerate == audio.SR and info.frames == n and info.channels == 2
            and info.subtype == "PCM_24", "采样率、帧数或格式不符")
    a = sf.read(path, dtype="float32")[0]
    level = audio.loudness(a)
    peak = float(audio.true_peak(a))
    require(np.isfinite([level, peak]).all() and peak < -1.1, "响度或峰值无效")
    return dict(lufs=level, dbtp=peak, sha256=digest(path))


def pair(folder, baseline, candidate):
    levels = [audio.loudness(a) for a in (baseline, candidate)]
    target = min(levels)
    details = {}
    for name, audio_in, level in zip("HK", (baseline, candidate), levels):
        path = folder/(name+".wav")
        audio.save(path, audio_in*np.float32(audio.gain(target-level)), final=True)
        details[name] = check_audio(path, len(baseline))
        details[name]["trim_db"] = target-level
        require(abs(details[name]["lufs"]-target) < .01, "整曲等响偏差过大")
    require(details["H"]["sha256"] != details["K"]["sha256"], "版本重复")
    return details


def prepare(publish=False):
    require(not publish or not any(f.exists() for f in (TAKE, BASE/"试听")),
            "已有整曲对照，未覆盖。可用 --audit 复核。")
    folder, row, x, baseline = load()
    print("已核对共享输入和 H 的 32 位分轨", flush=True)
    start = time.monotonic()
    candidate, vocal, dry, music, metrics = whole.finish(
        x["song"], x["guide"], x["lead"], x["wet"], x["direct"], x["back"],
        row["production"], row["vocal_gain_db"], row["room"])
    elapsed = time.monotonic()-start
    # Side signal and dry stem polarity must survive the additional processing.
    change = music-x["back"]
    side_err = float(np.max(abs(change[:, 0]-change[:, 1])))
    require(side_err < 5.e-7 and np.all(dry*x["direct"] >= 0), "侧声道或干声极性不符")
    del change
    print(json.dumps(metrics["production"]["whole"], ensure_ascii=False), flush=True)
    if not publish:
        print("K 整曲响度及四倍真峰值", metrics["final_lufs"], metrics["true_peak_dbtp_4x"])
        return
    with TemporaryDirectory(dir=BASE) as tmp:
        out, listen = Path(tmp)/"K", Path(tmp)/"试听"
        out.mkdir()
        listen.mkdir()
        for name, a in zip(NAMES, (dry, vocal, music)):
            audio.save(out/name, a)
        audio.save(out/"成品_小灯E_浪漫血液_K.wav", candidate, final=True)
        k = dict(row, **metrics)
        k.update(mix_mode="whole", shared_stems=[],
                 derived_from=str(folder.relative_to(ROOT)), remix_seconds=round(elapsed, 2),
                 elapsed_seconds=round(row["elapsed_seconds"]+elapsed, 2))
        write(out/"处理记录.json", k)
        files = pair(listen, baseline, candidate)
        require(abs(files["H"]["lufs"]-files["K"]["lufs"]) < .01, "等响差超过 0.01 LU")
        note = dict(files=files, frames=len(baseline), hz=audio.SR, side_error=side_err,
                    base=str(folder.relative_to(ROOT)), take=str(TAKE.relative_to(ROOT)),
                    input_sha256=SHA, shared=digest(SHARED/"参数.json"),
                    code={s:digest(ROOT/s) for s in ("cover/whole.py", "cover/fusion.py",
                          "cover/production.py", "cover/parts.py", "training/whole_compare.py")})
        note["stems"] = {name:{p.name:digest(p) for p in d.iterdir()
                       if p.name in NAMES or p.name.startswith("成品") or p.name=="处理记录.json"}
                       for name, d in (("H", folder), ("K", out))}
        write(listen/"验收.json", note)
        out.rename(TAKE)
        listen.rename(BASE/"试听")
        print(json.dumps(files, ensure_ascii=False))


def audit():
    listen = BASE/"试听"
    check = read(listen/"验收.json")
    folder, row, _, _h = load()
    require(check["shared"] == digest(SHARED/"参数.json") and
            check["frames"] == row["samples_per_channel"], "共享输入或时长已改变")
    levels = []
    for key, directory in (("H", folder), ("K", TAKE)):
        details = check_audio(listen/(key+".wav"), check["frames"])
        levels.append(details["lufs"])
        require(details["sha256"] == check["files"][key]["sha256"], "试听文件已改变")
        for path in [directory/n for n in (*NAMES, "处理记录.json")] + [next(directory.glob("成品*.wav"))]:
            require(digest(path) == check["stems"][key][path.name], "混音文件已改变 "+path.name)
        data = read(directory/"处理记录.json")
        mix = sf.read(next(directory.glob("成品*.wav")), dtype="float32")[0]
        wet, band = (sf.read(directory/name, dtype="float32")[0] for name in NAMES[1:])
        err = float(np.max(abs(mix-(wet+band)*np.float32(audio.gain(data["mix_gain_db"])))))
        cmp = sf.read(listen/(key+".wav"), dtype="float32")[0]
        trim = np.float32(audio.gain(check["files"][key]["trim_db"]))
        require(err < 4.e-7 and np.max(abs(cmp-mix*trim)) < 7.e-7, "分轨或等响增益不符")
        print(key, details, "分轨复加误差", err)
    require(abs(levels[0]-levels[1]) < .01, "试听响度差过大")
    print("整曲响度差", abs(levels[0]-levels[1]), "LU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--publish", action="store_true", help="保存新 K 成品与 H/K 等响对照")
    group.add_argument("--audit", action="store_true", help="复核现有对照")
    args = parser.parse_args()
    if args.audit:
        audit()
    else:
        prepare(args.publish)
