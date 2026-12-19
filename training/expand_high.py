"""Prepare an independent second dataset. Never change the validated 60-epoch run."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import unicodedata

from assets import ROOT, digest
from train import require_features

RECORDS=ROOT/"训练记录"
MATERIALS=ROOT/"训练素材"
BASE=RECORDS/"精训"/"特征"
TARGET=RECORDS/"高音增补"/"特征"


def read(p):
    return json.loads(p.read_text("utf8"))


def write(p,data):
    p.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),"utf8")


def quality_reasons(q,real):
    """Use the same conservative thresholds for both augmentation passes."""
    meta=q["metadata"] if real else q
    risk=meta["harmonic_peak"] if real else meta["risk"]
    reasons=[]
    if not math.isfinite(risk) or risk<0 or risk>=.016:
        reasons.append("二基频指标偏高")
    if real:
        if not math.isfinite(meta["high_sim"]) or meta["high_sim"]<.26:
            reasons.append("极长元音，声纹辨别力有限")
        if any("残余" in s for s in meta["risk"]):
            reasons.append("残响或残余")
        if any("成员和声" in s for s in meta["risk"]):
            reasons.append("原曲有其他成员和声")
    return reasons


def curate():
    ranges=defaultdict(list)
    used=set()
    for row in read(BASE/"plan.json"):
        ranges[row["bvid"]].extend(row["regions"])
        used.add(row["sha256"])
    kept,reserved=[],[]
    for kind,name in (("高音真人","精选.json"),("高音AI","候选清单.json")):
        folder=MATERIALS/kind
        entries=read(folder/name)
        for q in entries:
            path=folder/q["file"]
            if (not path.is_relative_to(folder) or path.resolve()!=path or path.suffix.lower()!=".wav"
                    or digest(path)!=q["sha256"] or q["sha256"] in used):
                raise ValueError("路径、哈希或重复片段 "+q["file"])
            if (q["bvid"]=="BV1bgcDzkEke" or
                    any(s in q["title"] for s in ("茜","安静","安靜","搁浅","擱淺"))):
                raise ValueError("评估曲不能加入训练")
            used.add(q["sha256"])
            for a,b in q["regions"]:
                a,b=round(q["offset_s"]+a,3),round(q["offset_s"]+b,3)
                if any(a<y and b>x for x,y in ranges[q["bvid"]]):
                    raise ValueError("来源时段交叠 "+q["file"])
                ranges[q["bvid"]].append([a,b])
            real=kind=="高音真人"
            reason=quality_reasons(q,real)
            q=dict(q,file=path.relative_to(MATERIALS).as_posix(),split="train")
            if reason:reserved.append(dict(q,reason=reason))
            else:kept.append(q)
    return kept,reserved


def build(device):
    import torch
    from training.prepare import prepare
    require_features(BASE)
    additions,reserved=curate()
    target=TARGET.parent
    if target.exists():raise FileExistsError(target)
    target.mkdir()
    write(target/"备用.json",reserved)
    plan=MATERIALS/"高音增补.json"
    if plan.exists():raise FileExistsError(plan)
    write(plan,additions)
    torch.set_num_threads(3)
    stage=target/"提取"
    report=prepare(plan,stage,device)
    require_features(stage)
    # Prefix the new feature names to avoid conflicts. Keep the base assets
    # read-only. A hard link is only used for immutable, checksummed features.
    (TARGET/"train").mkdir(parents=True)
    (TARGET/"holdout").mkdir()
    prev=read(BASE/"audit.json")
    for entries,source,prefix in ((prev,BASE,""),(report,stage,"high_")):
        for row in entries:
            for seg in row["fragments"]:
                if "clip" not in seg:continue
                src=source/"train"/seg["clip"]
                if src.resolve()!=src or src.parent!=source/"train":raise ValueError(src)
                seg["clip"]=prefix+src.name
                dest=TARGET/"train"/seg["clip"]
                try:os.link(src,dest)
                except OSError:shutil.copyfile(src,dest)
                if digest(dest)!=digest(src):raise ValueError("特征校验失败")
    combined=read(BASE/"plan.json")+additions
    write(TARGET/"plan.json",combined)
    write(TARGET/"audit.json",prev+report)
    (TARGET/"READY").write_text(digest(TARGET/"audit.json"),"ascii")
    require_features(TARGET)
    require_features(BASE)
    print("备用",len(reserved))
    for block in (report,prev+report):
        print({k:round(sum(r[k] for r in block),2) for k in ("clips","seconds","g4_s","c5_s")})


NEW_DATA=RECORDS/"新声联合"
INCREMENT=RECORDS/"新声增量"
NEW_PLAN=MATERIALS/"新声联合.json"
TEST_SONGS=ROOT/"输入"/"华语对照"/"曲目.json"


def _normalized(title):
    title=unicodedata.normalize("NFKC",title).casefold()
    match=re.search(r"[《「]([^》」]+)[》」]",title)
    return "".join(c for c in (match[1] if match else title) if c.isalnum())


def _inside(parent,name):
    path=parent/name
    if (Path(name).is_absolute() or not path.is_relative_to(parent) or
            path.resolve()!=path or not path.is_file()):
        raise ValueError(f"素材或特征路径不符 {name}")
    return path


def _holdouts():
    from training.rounds import HOLDOUT_BV, HOLDOUT_SHA
    songs=read(TEST_SONGS)
    names={"茜","安静","安靜","搁浅","擱淺","花海"}
    ids={HOLDOUT_BV}
    hashes={HOLDOUT_SHA,digest(MATERIALS/"分离"/"茜-双模型.wav")}
    if len(songs)!=20:
        raise ValueError("华语对照曲目不完整")
    for song in songs:
        names.add(_normalized(song["title"]))
        ids.update(re.findall(r"BV[A-Za-z0-9]{10}",song["url"]))
        src=_inside(TEST_SONGS.parent,song["file"])
        if digest(src)!=song["sha256"]:
            raise ValueError("对照曲文件变化 "+src.name)
        hashes.add(song["sha256"])
    for song in (ROOT/"输入").iterdir():
        if song.is_file() and song.suffix.lower() in (".m4a",".wav",".flac",".mp3"):
            hashes.add(digest(song))
    return names,ids,hashes


class _Sources:
    def __init__(self):
        self.test_titles,self.test_ids,self.test_hashes=_holdouts()
        self.clips=set()
        self.by_title=defaultdict(set)
        self.by_id={}
        self.intervals=defaultdict(list)

    def check(self,src):
        f=_inside(MATERIALS,src["file"])
        sha=digest(f)
        if sha!=src["sha256"] or src.get("split","train")!="train":
            raise ValueError("来源校验失败 "+src["file"])
        identifier=src["bvid"]
        raw=src.get("source_sha256",sha)
        if (not re.fullmatch(r"[0-9a-f]{64}",raw) or
                not re.fullmatch(r"BV[A-Za-z0-9]{10}",identifier) or identifier not in src["url"]):
            raise ValueError("源音频签名或视频编号异常 "+f.name)
        song=_normalized(src["title"])
        if not song:
            raise ValueError("缺少曲目名称 "+f.name)
        offset=src.get("offset_s",0)
        ranges=[(round(a+offset,4),round(b+offset,4)) for a,b in src["regions"]]
        if not ranges or any(not 0<=a<b<math.inf for a,b in ranges):
            raise ValueError("时段无效 "+f.name)
        if "source_end_s" in src and abs(src["source_end_s"]-ranges[-1][1])>.015:
            raise ValueError("片段时间与音源时间不符 "+f.name)
        if (song in self.test_titles or identifier in self.test_ids or
                {sha,raw}&self.test_hashes):
            return ["验证曲或对照曲"]
        if sha in self.clips:
            return ["片段哈希重复"]
        if self.by_id.get(identifier,raw)!=raw:
            return ["同一 BV 对应不同音频，需核对分 P"]
        if self.by_title[song] and raw not in self.by_title[song]:
            return ["同名歌曲来自不同音源，需排查重复版本"]
        previous=list(self.intervals[raw])
        for a,b in ranges:
            if any(a<y and b>x for x,y in previous):
                return ["原音轨存在时间重叠"]
            previous.append((a,b))
        self.clips.add(sha)
        self.by_title[song].add(raw)
        self.by_id[identifier]=raw
        self.intervals[raw]=previous
        return []


def _checked_base():
    require_features(TARGET)
    state=read(TARGET.parent/"状态.json")
    if (digest(TARGET/"plan.json")!=state["plan"] or digest(TARGET/"audit.json")!=state["audit"]
            or state.get("clips")!=212 or state.get("ai")!=9):
        raise ValueError("基线数据与已验证高音增补记录不符")
    plan=read(TARGET/"plan.json")
    rows=read(TARGET/"audit.json")
    sources=_Sources()
    counts=defaultdict(int)
    clips=set()
    for q,row in zip(plan,rows,strict=True):
        if (sources.check(q) or row["split"]!="train" or row["sha256"]!=q["sha256"]
                or row["name"]!=Path(q["file"]).name or row["clips"]!=len(row["fragments"])):
            raise ValueError("基线来源、数量或划分冲突 "+q["file"])
        counts[q["origin"]]+=row["clips"]
        for segment,region in zip(row["fragments"],q["regions"],strict=True):
            if (segment["flags"] or segment["clip"] in clips or
                    [segment["start"],segment["end"]]!=region):
                raise ValueError("基线时段或文件名冲突 "+q["file"])
            clips.add(segment["clip"])
    if counts!={"真人歌曲分轨":203,"AI翻唱":9} or len(clips)!=212:
        raise ValueError("基线计数异常")
    return plan,rows,sources


def _new_sources(sources):
    additions,reserved=[],[]
    for folder,manifest,origin in (("新声真人","精选.json","真人歌曲分轨"),
                                    ("新声AI","候选清单.json","AI翻唱")):
        home=MATERIALS/folder
        for q in read(_inside(home,manifest)):
            f=_inside(home,q["file"])
            if (q.get("origin")!=origin or f.suffix.lower()!=".wav" or
                    len(q["regions"])!=1 or q.get("split","train")!="train"):
                raise ValueError("片段来源、范围或格式不正确 "+q["file"])
            item=dict(q,file=f.relative_to(MATERIALS).as_posix(),split="train")
            reasons=sources.check(item)+quality_reasons(item,origin=="真人歌曲分轨")
            if reasons:
                reserved.append(dict(item,reason=reasons))
            else:
                additions.append(item)
    return additions,reserved


def extract_new():
    """Extract only the new, accepted recordings. Leave original NPZ files untouched."""
    import torch
    from training.prepare import prepare
    torch.set_num_threads(2)
    _,_,sources=_checked_base()
    additions,reserved=_new_sources(sources)
    stage=INCREMENT/"提取"
    if INCREMENT.resolve()!=INCREMENT or NEW_DATA.resolve()!=NEW_DATA:
        raise ValueError("输出目录不能重定向")
    INCREMENT.mkdir(exist_ok=True)
    path=INCREMENT/"清单.json"
    local=[dict(q,file=Path(os.path.relpath(MATERIALS/q["file"],INCREMENT)).as_posix()) for q in additions]
    if path.exists() or path.is_symlink():
        if path.resolve()!=path or read(path)!=local:
            raise ValueError("增量清单已变化，拒绝复用旧特征")
    else:
        write(path,local)
    if not stage.exists():
        prepare(path,stage,"cpu")
    if stage.resolve()!=stage or read(_inside(stage,"plan.json"))!=local:
        raise ValueError("特征来源和本轮计划不一致")
    require_features(stage)
    print(f"增量候选 {len(additions)}，初审备用 {len(reserved)}",flush=True)
    return stage,additions,reserved


def _feature(folder,fragment):
    import numpy as np
    from scipy.signal import resample_poly

    name=fragment["clip"]
    if name!=Path(name).name or not name.endswith(".npz"):
        raise ValueError("特征名异常")
    file=_inside(folder/"train",name)
    frames=round((fragment["end"]-fragment["start"])*100)
    with np.load(file,allow_pickle=False) as z:
        wav,f0,phone=z["audio"],z["f0"],z["phone"]
    if (wav.shape!=(frames*400,) or f0.shape!=(frames,) or phone.shape!=(frames,768)
            or not all(np.isfinite(arr).all() for arr in (wav,f0,phone))
            or not (0<np.max(np.abs(wav))<=1) or np.min(f0)<0):
        raise ValueError("特征内容与音频片段不符 "+name)
    # A mono 8 kHz copy is enough for a time-shifted near-duplicate screen.
    pcm=resample_poly(wav,1,5)
    return file,digest(file),pcm/max(np.linalg.norm(pcm),1e-8)


def _near_copy(clip,bank):
    import numpy as np
    from scipy.signal import correlate
    # Both whole clips are L2-normalized. A high peak requires unusually
    # similar waveform, timing and energy, not merely the same song or singer.
    best=(0.0,None)
    for name,other in bank.items():
        v=float(np.max(np.abs(correlate(clip,other,method="fft"))))
        if v>best[0]:
            best=(v,name)
    return best


def _totals(plan,rows):
    result={}
    for key in ("全部","真人歌曲分轨","AI翻唱"):
        group=[r for s,r in zip(plan,rows,strict=True) if key in ("全部",s["origin"])]
        result[key]={k:round(sum(r[k] for r in group),2)
                     for k in ("clips","seconds","voiced_s","g4_s","c5_s")}
    return result


def build_new():
    if NEW_PLAN.exists() or NEW_PLAN.is_symlink() or (NEW_DATA/"特征").exists():
        raise FileExistsError("新声联合已存在，不会覆写")
    stage,additions,reserved=extract_new()
    plan,rows,_=_checked_base()
    before=len(rows)
    strict=read(BASE.parent/"逐段白名单.json")
    checks={}
    bank={}
    files={}
    for row in rows:
        for segment in row["fragments"]:
            path,sha,pcm=_feature(TARGET,segment)
            if path.name in strict and strict[path.name]["sha256"]!=sha:
                raise ValueError("精训历史特征 SHA-256 不一致 "+path.name)
            bank[path.name]=pcm
            files[path.name]=(path,sha)
    if len(set(files)&set(strict))!=178:
        raise ValueError("精训哈希清单缺失")
    for q,row in zip(additions,read(stage/"audit.json"),strict=True):
        if (row["sha256"]!=q["sha256"] or row["split"]!="train" or
                row["name"]!=Path(q["file"]).name):
            raise ValueError("增量素材与特征不符 "+q["file"])
        reasons=[s for f in row["fragments"] for s in f["flags"]]
        if (len(row["fragments"])!=1 or row["clips"]!=1 or
                [[f["start"],f["end"]] for f in row["fragments"]]!=q["regions"]):
            reasons.append("提取后片段数量或边界有变")
        if reasons:
            reserved.append(dict(q,reason=reasons))
            continue
        segment=row["fragments"][0]
        path,sha,pcm=_feature(stage,segment)
        sim,other=_near_copy(pcm,bank)
        checks[q["file"]]={"peak_correlation":round(sim,6),"closest":other}
        if sim>=.95:
            reserved.append(dict(q,reason=["与已有波形高度重复 "+other]))
            continue
        name="new_"+path.name
        if name in files:
            raise ValueError("同名特征 "+name)
        bank[name]=pcm
        files[name]=(path,sha)
        segment["clip"]=name
        rows.append(row)
        plan.append(q)
    if len(plan)==before:
        raise ValueError("没有合格的增量素材")
    NEW_DATA.mkdir(exist_ok=True)
    target=NEW_DATA/"特征"
    (target/"train").mkdir(parents=True)
    (target/"holdout").mkdir()
    links=0
    for name,(source,sha) in files.items():
        dest=target/"train"/name
        try:
            os.link(source,dest)
            links+=1
        except OSError:
            with source.open("rb") as src,dest.open("xb") as dst:
                shutil.copyfileobj(src,dst)
        if digest(dest)!=sha:
            raise ValueError("特征复制校验失败 "+name)
    result={"base":_totals(plan[:before],rows[:before]),
            "increment":_totals(plan[before:],rows[before:]),
            "merged":_totals(plan,rows),"reserved":len(reserved),"hard_links":links,
            "test_manifest_sha256":digest(TEST_SONGS),
            "base_audit_sha256":digest(TARGET/"audit.json"),
            "base_plan_sha256":digest(TARGET/"plan.json")}
    write(NEW_DATA/"备用.json",reserved)
    write(NEW_DATA/"筛查记录.json",dict(summary=result,correlations=checks,
                                   feature_sha256={k:v[1] for k,v in files.items()}))
    write(target/"plan.json",plan)
    write(target/"audit.json",rows)
    write(NEW_PLAN,plan)
    if digest(target/"plan.json")!=digest(NEW_PLAN):
        raise ValueError("合并清单写入不一致")
    require_features(TARGET)
    (target/"READY").write_text(digest(target/"audit.json"),"ascii")
    require_features(target)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)



if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--new-voices",action="store_true",help="仅用 CPU 合并新声联合")
    args=parser.parse_args()
    if args.new_voices:
        os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",
                          MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2")
        build_new()
    else:
        build(args.device)
