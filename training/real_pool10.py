"""Re-cut the 174 reviewed human clips in their original channels and sample rate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import signal
from scipy.io import wavfile
import soundfile as sf

from assets import ROOT, digest
from training.p0_holdout import occupied, read, require


DEST = ROOT / "训练记录/数据集10/真人候选"
MEDIA = ROOT / "训练素材"
PLAN = ROOT / "训练记录/新训163/特征/plan.json"
LABELS = MEDIA / "发声分类/分类结果.json"
STAGE07 = ROOT / "训练记录/架构07/数据/核验.json"
LOCKED = {
    PLAN: "1f853aff9612342075316bc03b7912b29cf4e496c7d070c38bcb839dfa2cc43f",
    LABELS: "a377822142ca85c94c33f7e0a8b41378187e88457f8506a9558ced1c359deb1b",
    STAGE07: "16d346bd61216f9be02e3bacc67e146e0375bee2f0951fff75a474419baa24f3",
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def frames(t):
    n = int(round(float(t)*100))
    require(n >= 0 and abs(n - t*100) < .00001, "起止时间须对齐 10 ms")
    return n


def check_groups(rows, protected):
    require(not (occupied(rows) & occupied(protected)), "真人留出或对照曲发生交叉")
    used = defaultdict(list)
    for r in rows:
        a, b = frames(r["start"]), frames(r["end"])
        require(b > a, "无效的时间区间")
        used[r["source_sha256"]].append((a, b))
    for spans in used.values():
        spans.sort()
        require(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])), "同源切片重叠")


def known_dereverb(record, sha, source_sha):
    require(record["sha256"] == sha and record["source"] == source_sha, "前序分轨记录不匹配")
    stages = [record.get("dry_model",""), *record.get("models",[])]
    return any(stage.startswith("dereverb_") for stage in stages)


def reviewed():
    for path, expected in LOCKED.items():
        require(digest(path) == expected, "核准来源清单已变化 " + relative(path))
    f = read(STAGE07)
    old = [x for x in read(LABELS) if x["group"] == "train"]
    added = {x["id"]:x for x in f["approved"]}
    inputs = {relative(MEDIA/x["file"]): x for x in read(PLAN)}
    rows = []
    labels = old + f["labels"]
    require(len(old) == 163 and len(added) == 11 and
            sorted(x["id"] for x in labels) == [f"T{i:03d}" for i in range(1,175)] and
            {Path(x["path"]).name for x in labels} == set(f["worklist"]), "架构 07 主训练集发生变化")
    for label in labels:
        uid = label["id"]
        require(label["origin"] == "真人歌曲分轨" and label["reviewed"] and
                label["status"] == "已入训" and not label["duplicate_of"], "历史听评分组冲突 "+uid)
        if "source_id" in label:
            source = added[label["source_id"]]
        else:
            source = inputs[label["input_file"]]
            require(source["sha256"] == label["input_sha256"], "素材摘要记录不符 "+uid)
        require(source["split"] == "train" and source["origin"] == label["origin"] and
                source["title"] == label["title"] and source["url"] == label["song_source"] and
                source.get("source_sha256",source["sha256"]) == label["source_sha256"],
                "训练来源冲突 "+uid)
        offset = frames(source.get("offset_s", 0))
        a, b = frames(label["start"])-offset, frames(label["end"])-offset
        # T167 used only 3.81 s of the 3.94 s review cut. Keep its approved endpoint.
        require(any(frames(i) <= a < b <= frames(j) for i,j in source["regions"]),
                "选段不在已训练区间 "+uid)
        if source.get("stem_file"):
            require(digest(ROOT/source["stem_file"]) == source["stem_sha256"], "分轨已变化 "+uid)
        tags = label.get("tags", sorted({s["label"] for s in label["spots"]}))
        stem = source.get("stem_file", "")
        prior = bool(stem and known_dereverb(read((ROOT/stem).with_suffix(".json")),
                                              source["stem_sha256"],label["source_sha256"]))
        rows.append(dict(id=uid, title=source["title"], bvid=source["bvid"], url=source["url"],
                         origin=source["origin"], split="train", reviewed=True,
                         source_sha256=label["source_sha256"], input_file=relative(MEDIA/source["file"]),
                         input_sha256=source["sha256"], start=label["start"], end=label["end"],
                         offset_s=label["start"], source_end_s=label["end"], duration=(b-a)/100,
                         input_start=a/100, input_end=b/100, tags=tags, spots=label["spots"],
                         previous_clip=label["path"], previous_sha256=label["sha256"],
                         prior_dereverb=prior, stem_file=stem or None, stem_sha256=source.get("stem_sha256")))
    rows.sort(key=lambda r:r["id"])
    check_groups(rows, f["references"]+f["comparison"])
    return rows


def decode(path):
    if path.suffix.lower() == ".wav":
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    else:
        opts = ["-v", "error", "-select_streams", "a:0", "-show_entries",
                "stream=sample_rate,channels", "-of", "json", str(path)]
        stream, = json.loads(subprocess.check_output(["ffprobe", *opts]))["streams"]
        sr = int(stream["sample_rate"])
        # Decode the complete source before taking a slice to preserve the AAC priming delay.
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                                       "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"])
        data = np.frombuffer(raw, dtype="<f4").reshape(-1,stream["channels"])
    require(sr >= 44100 and sr%100 == 0 and data.shape[1] in (1,2), "采样率或声道不符")
    return data, sr


def cut(x, sr, a, b):
    i, j = frames(a)*(sr//100), frames(b)*(sr//100)
    require(0 <= i < j <= len(x), "真人切片越界")
    y = np.ascontiguousarray(x[i:j])
    require(np.isfinite(y).all() and np.max(np.abs(y)) > 1.e-5, "真人切片静音或无效")
    return y


def alignment(y, sr, target):
    """Cross-check prior alignment, ignoring the short high-pass filter transients."""
    mono = y.mean(1)
    new = signal.resample_poly(mono, 40000, sr)
    require(new.shape == target.shape and len(new)>1600,"历史目标时长不符")
    new = signal.sosfiltfilt(signal.butter(5, 48, "high", fs=40000, output="sos"), new)
    return float(np.corrcoef(new[800:-800], target[800:-800])[0,1])


def encode(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf8")


def persist(path, data, verify):
    if verify:
        require(path.read_bytes()==encode(data), "复验记录与现场不一致 "+path.name)
    else:
        tmp=path.with_suffix(".part")
        tmp.write_bytes(encode(data))
        tmp.replace(path)


def build(verify=False):
    rows = reviewed()
    groups = defaultdict(list)
    for item in rows:
        groups[item["input_file"]].append(item)
    folder=DEST/"wav"
    if not verify:
        folder.mkdir(parents=True,exist_ok=True)
    require(folder.resolve()==folder,"真人候选目录被重定向")
    for source, group in groups.items():
        path=ROOT/source
        before=digest(path)
        require(all(r["input_sha256"]==before for r in group), "素材已改变 "+source)
        x,sr=decode(path)
        for row in group:
            uid=row["id"]
            y=cut(x,sr,row["input_start"],row["input_end"])
            target=ROOT/row["previous_clip"]
            require(digest(target)==row["previous_sha256"], "历史训练片已变化 "+uid)
            with np.load(target,allow_pickle=False) as z:
                score=alignment(y,sr,z["audio"])
            require(score>=.98, f"未对齐历史训练波形 {uid} {score}")
            file=folder/(uid+".wav")
            if not verify and not file.exists():
                tmp=file.with_suffix(".part")
                wavfile.write(tmp,sr,y)
                tmp.replace(file)
            saved,rate=sf.read(file,dtype="float32",always_2d=True)
            require(sr==rate and sf.info(file).subtype=="FLOAT" and np.array_equal(saved,y),
                    "未能逐样本保留真人输入 "+uid)
            row.update(file=relative(file), sha256=digest(file), sr=sr, channels=y.shape[1],
                       samples=len(y), regions=[[0,row["duration"]]], peak=float(np.max(np.abs(y))),
                       rms_dbfs=round(float(10*np.log10(np.mean(y*y,dtype="float64"))),5),
                       pcm_sha256=hashlib.sha256(y).hexdigest(), previous_corr=round(score,7))
        require(digest(path)==before,"导出过程中素材发生变化")
        del x, y
    require(len(set(x["pcm_sha256"] for x in rows))==len(rows), "重复波形")
    require({f.stem for f in folder.glob("*.wav")}=={x["id"] for x in rows}, "目录混入其他 WAV")
    meta=dict(clips=len(rows), seconds=round(sum(x["duration"] for x in rows),2),
              unique_sources=len({x["source_sha256"] for x in rows}),
              formats=dict(Counter(f"{r['sr']}Hz_{r['channels']}ch" for r in rows)),
              min_previous_corr=min(r["previous_corr"] for r in rows),
              prior_dereverb_known=sum(x["prior_dereverb"] for x in rows),
              peak=max(x["peak"] for x in rows), rms_dbfs_percentiles=np.percentile(
                  [x["rms_dbfs"] for x in rows],[10,50,90]).round(3).tolist(),
              manifest_sha256=hashlib.sha256(encode(rows)).hexdigest(),
              sources={relative(p):v for p,v in LOCKED.items()})
    persist(DEST/"manifest.json",rows,verify)
    persist(DEST/"summary.json",meta,verify)
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    print(build(verify=parser.parse_args().verify))
