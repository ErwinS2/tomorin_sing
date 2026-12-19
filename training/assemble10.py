"""Publish the mixed RVC dataset roster only after verifying all candidate audio."""
from collections import Counter,defaultdict
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from assets import ROOT,digest
from training import clean10, dry10, p0_holdout as holdout, register10

HOME = clean10.HOME
CLASSES = dict(real="真人", ai="外部AI", synthetic="E定向合成")
SOURCE_SIZE = {"real":174,"ai":75,"synthetic":27}
NOTES = ("voiced_s","clear_voiced_s","g4_s","a4_s","c5_s","clear_c5_s","agreed_c5_s",
         "d5_s","e5_s","f5_s","falsetto_s","falsetto_on_c5_s")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(file):
    return json.loads(file.read_text("utf8"))


def classify(row, teacher):
    """Keep every original singer take. Admit complementary high and light passages."""
    a=row["after"]
    if row["kind"]=="real":
        return "真人全量",None
    if row["kind"]=="ai" and row["title"] in ("恋人","无数"):
        return None,"原投稿的生成方式或音色归属待确认"
    if row["kind"]=="synthetic" and teacher[row["id"]]["hit_pct"] < 80 and not (
            a["high_candidate"] or a["falsetto_candidate"]):
        return None,"高音不连续且偏音较多"
    if a["voiced_s"]<.32:
        return None,"可测有声段过短"
    if a["falsetto_candidate"] and a["high_candidate"]:
        return "高音及假声倾向",None
    if a["falsetto_candidate"]:
        return "假声倾向",None
    if a["high_candidate"]:
        return "高音",None
    if a["a4_s"]>=.65 and a["clear_c5_s"]>=.10:
        return "上行与过渡",None
    return None,"高音或轻声证据不足"


def totals(rows):
    def sums(k):
        return {field:round(sum(r[k][field] for r in rows),2) for field in NOTES}
    def median(key):
        v=[r["signal"][key] for r in rows if r["signal"][key] is not None]
        return round(float(np.median(v)),3) if v else None
    return dict(clips=len(rows),seconds=sum(r["frames"] for r in rows)/100,
                recordings=len(set(r["source_sha256"] for r in rows)),
                songs=len(set(holdout.song_key(r["title"]) for r in rows)),
                labels=dict(Counter(r["label"] for r in rows)),
                before=sums("before"),after=sums("after"),
                high_clips=sum(r["after"]["high_candidate"] for r in rows),
                falsetto_clips=sum(r["after"]["falsetto_candidate"] for r in rows),
                attenuation_db=dict(quiet_median=median("quiet_db"),active_median=median("active_db")),
                reduced_strength=[r["id"] for r in rows if r["signal"]["dereverb"]["strength"]<1.],
                review=[r["id"] for r in rows if r["signal"]["dereverb"].get("review")])


def validate_groups(rows, protected):
    require(not (holdout.occupied(rows)&holdout.occupied(protected)), "留出或对照冲突")
    for key in ("id","sha256"):
        require(len({r[key] for r in rows})==len(rows),"重复 "+key)
    by=defaultdict(list)
    for r in rows:
        by[r["source_sha256"]].append(r)
        require(round((r["end_s"]-r["start_s"])*100)==r["frames"],"原片与目标时标差异 "+r["id"])
    for group in by.values():
        for a,b in combinations(group,2):
            require(min(a["end_s"],b["end_s"])-max(a["start_s"],b["start_s"])<=.0001,
                    "同源片段重叠 "+a["id"]+" "+b["id"])


def original_records():
    from training.data07 import reserved
    refs, songs=reserved()
    raw=list(clean10.candidates())
    require(Counter(k for k,_ in raw)==SOURCE_SIZE, "候选尚未收齐或片数变化")
    rows=[dict(r,start_s=r.get("start_s",r.get("start")),end_s=r.get("end_s",r.get("end")),
               frames=round(100*r.get("duration_s",r.get("duration")))) for _,r in raw]
    validate_groups(rows,refs+songs)
    require(sum(r["frames"] for r in rows if r["id"].startswith("T"))==52066,"真人时长变化")
    return refs,songs,raw


def assemble():
    refs,songs,raw=original_records()
    ref_audio=[]
    for r in refs:
        wave,sr=sf.read(ROOT/r["path"],always_2d=True,dtype="float32")
        ref_audio.append(holdout.mono(wave.mean(1),sr))
    summary=read(HOME/"假声合成/核验.json")
    teacher={r["id"]:r for r in summary["detail"]}
    require(summary["manifest_sha256"]==digest(HOME/"假声合成/清单.json"),"生成清单变更")
    ai=read(HOME/"AI候选/核验.json")
    for file,sha in ai["sums"].items():
        require(sha==digest(HOME/"AI候选"/file),"外部 AI 清单变更")
    require(digest(HOME/"真人候选/manifest.json")=="adaadd821c6c3d2ed1a7976f3a3232b32226cf59c0fe72f65ecb641711a2bd53","真人清单变更")
    selected=[]
    deferred=[]
    for kind,r in raw:
        uid=r["id"]
        row=read(clean10.META/(uid+".json"))
        require(row["kind"]==kind and row["source"]==r and row["id"]==uid and
                digest(ROOT/r["file"])==r["sha256"] and digest(ROOT/row["file"])==row["sha256"],
                "来源或音频发生变化 "+uid)
        require(row["processing_sha256"]==digest(Path(clean10.__file__)) and
                row["register_sha256"]==digest(Path(register10.__file__)), "净化版本不一致 "+uid)
        path=ROOT/row["file"]
        y,sr=sf.read(path,dtype="float32")
        require(sr==40000 and y.shape==(row["frames"]*400,) and np.isfinite(y).all()
                and 0.1<np.max(np.abs(y))<=.93 and sf.info(path).subtype=="FLOAT", "目标音频无效 "+uid)
        if kind!="synthetic" and not r.get("prior_dereverb",False):
            require(dry10.cached(r),"去混响校验失败 "+uid)
        label,reason=classify(row,teacher)
        if not label:
            deferred.append(dict(id=uid,title=r["title"],reason=reason,kind=kind,seconds=row["duration_s"]))
            continue
        wave=holdout.mono(y,sr)
        corr=max(holdout.correlation(wave,ref) for ref in ref_audio)
        # Check both directions when the complete reference is shorter than this take.
        corr=max(corr,max(holdout.correlation(ref,wave) for ref in ref_audio))
        require(corr<.8,"疑似留出录音切片 "+uid)
        row.update(label=label, retrieval=kind=="real", reference_peak=round(corr,6),
                   high_spans=row["after"]["high_spans"], light_spans=row["after"]["falsetto_spans"],
                   register_verified=False)
        if kind=="synthetic":
            row["guide_pitch_hit"]=teacher[uid]["hit_pct"]
        if kind=="real":
            row["spots"]=r.get("spots",[])
        selected.append(row)
    validate_groups(selected,refs+songs)
    groups={k:totals([r for r in selected if r["kind"]==k]) for k in CLASSES}
    groups["all_ai"]=totals([r for r in selected if r["kind"]!="real"])
    groups["all"]=totals(selected)
    require(groups["real"]["clips"]==174 and groups["real"]["seconds"]==520.66,"真人片段缺失")
    require(groups["all_ai"]["after"]["clear_c5_s"]>=60 and groups["all_ai"]["after"]["falsetto_s"]>=15,
            "AI补充不足，应检查来源清单")
    audit=dict(groups=groups,excluded=deferred,reference_ids=[r["id"] for r in refs],
               protected_songs=[r["title"] for r in refs+songs],
               max_reference_correlation=max(r["reference_peak"] for r in selected),
               ai_fraction=round(groups["all_ai"]["seconds"]/groups["all"]["seconds"],6),
               input_counts=SOURCE_SIZE,register=register10.RULES,
               recipe_sha256=digest(Path(__file__)))
    dry10.save_json(HOME/"数据汇总.json",audit)
    dry10.save_json(HOME/"入选.json",selected)
    return audit


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sources-only", action="store_true")
    args=p.parse_args()
    if args.sources_only:
        print("Validated candidates",len(original_records()[2]))
    else:
        a=assemble()
        print({k:(v["clips"],v["seconds"]) for k,v in a["groups"].items()})
        print(a["groups"]["all_ai"])
