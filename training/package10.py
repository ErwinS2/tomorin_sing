"""Portable, audio-only edition of the mixed 40 kHz corpus. No trainer invocation."""
from pathlib import Path
import json
import csv
import shutil
import hashlib
import zipfile
import subprocess

import soundfile as sf
import numpy as np

from assets import ROOT, digest, stage06_preset
from training.assemble10 import HOME, read, require, CLASSES
from training.dry10 import save_json

DEST=ROOT/"训练素材/混合10"
ARCHIVE=HOME/"小灯混合数据集10.zip"


def interval(spans):
    best=max(spans,key=lambda s:s["duration_s"],default=None)
    return dict(sum=round(sum(s["duration_s"] for s in spans),2),
                best=[best["start_s"],best["end_s"]] if best else None)


def package():
    rows=read(HOME/"入选.json")
    stats=read(HOME/"数据汇总.json")
    report=read(HOME/"特征/核验.json")
    require(report["selection_sha256"]==digest(HOME/"入选.json") and
            report["index_sha256"]==digest(HOME/"voice.index"),"特征与清单冲突")
    require(len(rows)==253 and report["frames"]==77820 and report["vectors"]==26062,
            "版本或数量变化")
    require(all(r["source"]["model_sha256"]==stage06_preset()["weights"]
                for r in rows if r["kind"]=="synthetic"),"合成来源版本不符")
    DEST.mkdir(parents=True, exist_ok=True)
    roster,html,csvrows,markers=[],[],[],[]
    for r in rows:
        path=Path("audio")/r["kind"]/(r["id"]+".wav")
        f=DEST/path
        f.parent.mkdir(exist_ok=True,parents=True)
        src=ROOT/r["file"]
        if f.exists():
            require(digest(f)==r["sha256"],"已交付音频被更改 "+str(path))
        else:
            shutil.copyfile(src,f)
        require(digest(f)==digest(src)==r["sha256"],"音频校验失败")
        y,sr=sf.read(f,dtype="float32")
        with np.load(HOME/"特征/train"/(r["id"]+".npz"),allow_pickle=False) as arrays:
            require(sr==40000 and np.array_equal(y,arrays["audio"]) and
                    np.any(arrays["f0"]>0) and np.isfinite(arrays["cues"]).all(),
                    "音频与实际训练目标不符 "+r["id"])
        m=r["after"]
        kind=r["kind"]
        detail={k:r[k] for k in ("id","title","kind","origin","label","split","sha256","source_sha256",
                                  "sr","frames","duration_s","start_s","end_s","bvid","url","retrieval",
                                  "register_verified","high_spans","light_spans","signal","after")}
        detail.update(file=path.as_posix(),source_clip_sha256=r["source"]["sha256"],
                      shift=r["source"].get("pitch_shift"),guide=r["source"].get("guide_id"),
                      model_sha256=r["source"].get("model_sha256"),
                      original_spots=r.get("spots",[]))
        roster.append(detail)
        html.append(dict(id=r["id"],title=r["title"],category=CLASSES[kind],kind=kind,
                         seconds=r["duration_s"],path=path.as_posix(),high=interval(r["high_spans"]),
                         light=interval(r["light_spans"])))
        csvrows.append([r["id"],path.as_posix(),CLASSES[kind],r["title"],r["duration_s"],
                        r["label"],m["voiced_s"],m["clear_c5_s"],m["e5_s"],m["falsetto_s"],
                        m["falsetto_on_c5_s"],"是" if kind=="real" else "否",
                        r["signal"]["dereverb"]["method"] if kind!="synthetic" else "E输出干声",
                        r["bvid"],r["start_s"],r["end_s"],detail["shift"],r["url"],r["sha256"]])
        for name,label in (("high_spans","清晰高音"),("light_spans","假声倾向")):
            for s in r[name]:
                require(0<=s["start_s"]<s["end_s"]<=r["duration_s"],"越界标记 "+r["id"])
                markers.append([r["id"],r["title"],CLASSES[kind],label,s["start_s"],s["end_s"],
                                s["duration_s"],s["median_hz"],s["corr"],path.as_posix()])
    require(set(p.relative_to(DEST).as_posix() for p in DEST.rglob("*.wav"))==
            set(r["file"] for r in roster),"存在其他音频")
    save_json(DEST/"manifest.json",roster)
    save_json(DEST/"统计.json",stats)
    for name,columns,records in [
        ("片段清单.csv","编号 文件 来源 曲名 时长秒 类别 可测有声秒 清晰C5以上秒 E5以上秒 假声倾向秒 假声与C5重合秒 真人检索 去混响方式 BV 原曲起秒 原曲止秒 E合成移调半音 来源链接 SHA256",csvrows),
        ("声区时间表.csv","编号 曲名 来源 标记 片内起秒 片内止秒 时长秒 中位频率Hz 周期相关 文件",markers)]:
        with (DEST/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(columns.split())
            w.writerows(records)
    template=Path(__file__).with_name("pool10_player.html").read_text("utf8")
    page=template.replace("__POOL_DATA__",json.dumps(html,ensure_ascii=False,allow_nan=False).replace("<","\\u003c"))
    subprocess.run(["node","--check"],input=page.split("<script>")[1].split("</script>")[0].encode(),check=True)
    (DEST/"逐段试听.html").write_text(page,"utf8")
    shutil.copyfile(HOME/"数据集10说明.md",DEST/"数据集10说明.md")
    paths=sorted(p for p in DEST.rglob("*") if p.is_file() and p.name!="校验.json")
    checks={p.relative_to(DEST).as_posix():digest(p) for p in paths}
    save_json(DEST/"校验.json",checks)
    paths.append(DEST/"校验.json")
    temp=ARCHIVE.with_suffix(".zip.part")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:
            z.write(p,p.relative_to(DEST).as_posix())
    with zipfile.ZipFile(temp) as z:
        require(z.testzip() is None and all(hashlib.sha256(z.read(f)).hexdigest()==h
                                             for f,h in checks.items()),"打包校验失败")
    temp.replace(ARCHIVE)
    print("verified",len(rows),len(markers),ARCHIVE.stat().st_size,digest(ARCHIVE),flush=True)


if __name__=="__main__":
    package()
