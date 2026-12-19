"""Publish the fixed +7 comparisons after full-song scoring and all six K renders.

python -m training.publish11
python -m training.publish11 --verify

No synthesis or rendering occurs here. Failed musical gates stay in the report
and do not block the listening test. Inconsistent files or technical failures do.
"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import soundfile as sf

from assets import digest
from cover import audio
from training import classic09, mix11, report11, sources11 as src, transient11 as audit
from training.transient11 import require

BASE = src.BASE
AUDITION = BASE/"试听"
ARMS = {"dry":("E","G"), "mix":("E","G","G2")}


def _scoring():
    from training import eval11
    sealed = src.read(BASE/"选轮.json")
    report = src.read(BASE/"整曲评分.json")
    if sealed.get("scope")=="mixed_only":
        from training.mixed11 import selection
    else:
        selection=eval11.selection
    require(sealed == selection(eval11.inputs()[1]), "选轮、基准或训练记录改变")
    require(report["selection_sha256"] == digest(BASE/"选轮.json")
            and report["report_code_sha256"] == digest(Path(report11.__file__))
            and report["stamp"] == sealed["stamp"] and report["selected"] == sealed["mixed"],
            "整曲评分未使用冻结的选轮与评价程序")
    for song in report["songs"]:
        require(song["check"] == report11.q.song_check(song["E"],song["G"]),
                "整曲干声门槛记录错误")
    overall = report11.aggregate(report["songs"],sealed["mixed"]["check"])
    require(all(report[k] == v for k,v in overall.items()), "整曲汇总记录不一致")
    return sealed, report


def _protection(mixes, pcm):
    comp = mixes["G2"]["compression"]
    reps, delta = comp["reports"], comp["changes"]
    require(reps["dry"]["pcm"] == pcm and reps["K"] == mixes["G"]["direct"]
            and reps["K2"] == mixes["G2"]["direct"], "双级压缩对照声轨不符")
    tests = dict(fast=audit.guards(delta["fast"],comp["stage"]), dual=audit.guards(delta["dual"]))
    signal = (delta["dual"]["spike_reduction_mean_db"] or 0.) > .05
    passed = signal and all(t["passed"] for t in tests.values())
    require(comp["tests"] == tests and comp["passed"] == passed and comp["effective"] == signal,
            "压缩验收记录与冻结标准不符")
    reasons = [f"{name}.{k}" for name,test in tests.items() for k in test["reasons"]]
    if not signal:
        reasons.append("dual.effect")
    return dict(passed=passed,reasons=reasons)


def _inputs(i, sealed, song):
    folder = BASE/str(i)
    arrays, source = src.load(i)
    n = source["n"]
    require(song["i"] == i and song["title"] == src.NAMES[i] and song["seconds"] == n/audio.SR
            and song["input"] == digest(folder/"source.json") and song["backing"] == source["files"]["band"],
            "整曲评分和 J 伴奏、参考、曲名或时长不配对")
    proofs = {k:{} for k in ARMS}
    mixes = {}
    for arm, key in (("E","E"), ("G","mixed")):
        spec = sealed[key]
        _, identity = report11._dry(i,arm,spec,source,arrays)
        stem = src.read(folder/"dry"/(arm+".json"))
        require(stem["model_sha256"] == spec["sha256"] and stem["index_sha256"] == spec["index_sha256"]
                and stem["epoch"] == spec["epoch"] and stem["steps"] == spec["steps"]
                and song[arm]["signature"] == identity and song[arm]["legacy"]["dry_sha256"] == identity["pcm"],
                f"{arm} 模型、索引、轮次或评分音轨不一致")
        proofs["dry"][arm] = dict(input=identity["sha256"], manifest=identity["manifest"],
                                  model=identity["model"], epoch=spec["epoch"], index=spec["index_sha256"])
        # The verification path never calls a plugin host, even for a missing file.
        mixes.update(mix11.mix(i,arm,verify=True))
    require(song["E"]["signature"]["device"] == song["G"]["signature"]["device"]
            and proofs["dry"]["E"]["model"] != proofs["dry"]["G"]["model"], "对照设备或权重异常")
    for arm in ARMS["mix"]:
        data = mixes[arm]
        dry = proofs["dry"]["G" if arm == "G2" else arm]
        test = data["test"]
        require(test["passed"] and test["frames"] == n and np.isfinite(test["lufs"])
                and test["dbtp"] <= -1.1 and test["rebuild_error"] <= 5.e-7
                and data["voice"] == dry["input"] and data["source"] == song["input"]
                and data["band"] == song["backing"], f"{arm} 混音技术验收或来源错误")
        proofs["mix"][arm] = dict(input=data["sha256"],manifest=digest(folder/"mix"/(arm+".json")),
                                  model=dry["model"],epoch=dry["epoch"],index=dry["index"])
    protection = _protection(mixes,song["G"]["signature"]["pcm"])
    return dict(n=n,source=song["input"],band=song["backing"],proofs=proofs,protection=protection)


def _groups():
    sealed, result = _scoring()
    rows = [_inputs(i,sealed,song) for i,song in enumerate(result["songs"])]
    score = result["check"]
    accepted = score["passed"] and all(r["protection"]["passed"] for r in rows)
    for i, row in enumerate(rows):
        single = result["songs"][i]["check"]
        comp = row["protection"]
        status = dict(technical_passed=True,score_passed=score["passed"],song_passed=single["passed"],
                      compression_passed=comp["passed"],accepted=accepted,score_reasons=score["reasons"],
                      song_reasons=single["reasons"],compression_reasons=comp["reasons"])
        for kind, arms in ARMS.items():
            versions = {arm:dict(row["proofs"][kind][arm],file=f"{i}/{arm}_{kind}.wav") for arm in arms}
            yield f"{i}/{kind}", dict(title=src.NAMES[i],seconds=row["n"]/audio.SR,frames=row["n"],
                                    status=status,versions=versions,source=row["source"],band=row["band"],
                                    score_sha256=digest(BASE/"整曲评分.json"),pitch=7)


def _measure(path, kind, n, proof):
    value = np.load(path,mmap_mode="r",allow_pickle=False)
    require(value.shape == ((n,) if kind == "dry" else (n,2)) and value.dtype == np.float32
            and np.isfinite(value).all() and digest(path) == proof["input"]
            and digest(path.with_suffix(".json")) == proof["manifest"], "输入已改变或格式不符")
    samples = np.repeat(value[:,None],2,axis=1) if kind == "dry" else value
    return dict(lufs=float(audio.loudness(samples)),peak=float(audio.true_peak(samples)))


def _check_wave(path, source, item, target, n, *, remeasure):
    require(digest(path) == item["sha256"] and item["frames"] == n, "试听文件指纹或时长错误")
    info = sf.info(path)
    require(info.frames == n and info.channels == 2 and info.samplerate == audio.SR == 44100
            and info.format == "WAV" and info.subtype == "PCM_24", "试听文件必须为 44.1 kHz 双声道 24 位 WAV")
    out,_ = sf.read(path,dtype="float32",always_2d=True)
    # One constant gain for the full song. The source can differ only by the
    # last 24-bit quantization step, including the TPDF dither of audio.save.
    inp = np.load(source,mmap_mode="r",allow_pickle=False)
    if inp.ndim == 1:
        inp = inp[:,None]
    scale = np.float32(audio.gain(item["gain_db"]))
    hop = 10*audio.SR
    for a in range(0,n,hop):
        error = abs(out[a:a+hop] - inp[a:a+hop]*scale).max()
        require(error <= 2.5/8388608, "成品不等于原声轨加整曲常量增益")
    level,peak = item["output_lufs"],item["output_peak"]
    if remeasure:
        require(abs(audio.loudness(out)-level) < 1.e-6 and abs(audio.true_peak(out)-peak) < 1.e-6,
                "成品响度或峰值记录不一致")
    require(np.isfinite([level,peak]).all() and peak <= -1.1 and abs(level-target) <= .005,
            "试听成品真峰值或响度错误")


def _pair(key, group, destination, previous=None):
    """Target all versions jointly, including the third mix. No mastering limiter."""
    _, kind = key.split("/")
    if previous is not None:
        require(set(previous["versions"]) == set(group["versions"]), "试听分组缺失或多余")
    for arm, entry in group["versions"].items():
        entry.update(_measure(BASE/key/(arm+".npy"),kind,group["frames"],entry))
    # A 0.15 dB safety margin accounts for dither and the iterative LUFS match.
    target = classic09.paired_target(-16., group["versions"])
    for arm, entry in group["versions"].items():
        source, path = BASE/key/(arm+".npy"),destination/entry["file"]
        if previous is None:
            path.parent.mkdir(parents=True,exist_ok=True)
            classic09.emit(source,path,entry,target,group["frames"])
        else:
            old = previous["versions"][arm]
            entry.update({k:old[k] for k in ("sha256","gain_db","frames","output_lufs","output_peak")})
        _check_wave(path,source,entry,target,group["frames"],remeasure=previous is not None)
    levels = [entry["output_lufs"] for entry in group["versions"].values()]
    spread = max(levels)-min(levels)
    require(spread <= .01, "同一首歌组内响差超过 0.01 LU")
    group.update(target_lufs=target,spread=spread)
    require(previous is None or group == previous, "试听验收报告或对照条件改变")
    print(group["title"],kind,"LUFS",round(target,4),"ΔLU",round(spread,6),
          "评分",group["status"]["song_passed"],"压缩",group["status"]["compression_passed"],flush=True)
    return group


def verify():
    previous = src.read(AUDITION/"验收.json")
    groups = dict(_groups())
    require(set(previous) == set(groups), "整曲试听分组不完整")
    for key,group in groups.items():
        _pair(key,group,AUDITION,previous[key])
    return groups


def publish():
    if (AUDITION/"验收.json").exists():
        return verify()
    groups = dict(_groups())
    with TemporaryDirectory(prefix="audition11-",dir=BASE) as tmp:
        dest = Path(tmp)
        for key,group in groups.items():
            _pair(key,group,dest)
        # No UI manifest until all ten files and comparisons have passed.
        files = [entry["file"] for g in groups.values() for entry in g["versions"].values()]
        require(len(files) == len(set(files)) == 10, "须完整输出两首歌共十个声轨")
        for name in files:
            path = AUDITION/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() or path.is_symlink():
                require(not path.is_symlink() and digest(path) == digest(dest/name), "已有不同的试听文件")
            else:
                (dest/name).replace(path)
        src.write(AUDITION/"验收.json",groups)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    results = verify() if args.verify else publish()
    print("试听技术验收通过", AUDITION/"验收.json", flush=True)
    print("综合门槛", results["0/dry"]["status"]["accepted"],flush=True)
