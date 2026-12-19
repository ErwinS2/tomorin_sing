"""Build a verified audition-only inventory. Do not modify any training manifest."""
import csv
from collections import Counter
import json
import numpy as np
import soundfile as sf
import soxr
from assets import digest,ROOT
from training.low_scan import BASE,OUT,SOURCES,read,save
from training.low_measure import interval,characterize
from training.vocal_features import RAW,HOME
from training.low_listen import pack

# New stream time = old stream time + offset, found by cross-correlation of multiple phrases.
# Re-extracting an old rejected vocal may improve it, but it cannot count as new material.
ALIGNED={"BV1Vi4y1z7vu":("BV1sF4m1K7rQ",1.692),
         "BV1qfS4BhENx":("BV1ArmcBcEZR/?p=5",0.0),
         "BV1S84y1U7qe":("BV1URUhBdEg4",0.0)}
GRADES={"a":"优先复核","s":"补充备选","q":"隔离待核","r":"同录复查"}


def old_times(r,old):
    sid=r["stem"].split("_")[0]
    if sid not in ALIGNED:return []
    key,offset=ALIGNED[sid]
    a,b=r["start"]-offset,r["end"]-offset
    return [m["id"] for m in old if key in m["song_source"]
            and max(m["start"],a)+.005<min(m["end"],b)]


def classify(r,n,old,match,titles):
    r=r.copy()
    sid=r["stem"].split("_")[0]
    src=read(SOURCES/(sid+".json"))
    spot=r["low"]
    rejected=r["measurements"]["reject"]
    old_ids=old_times(r,old)
    status=GRADES[n["grade"]]
    if match["sha256"]!=r["sha256"]:raise ValueError("相似度未更新")
    if old_ids:status="同录复查"
    elif (rejected or not spot or spot["frames"]<50 or
          match["part_peak"]>=.8 or match["peak"]>=.95):status="隔离待核"
    group="人声分轨" if r["kind"]=="voice" else "混音分离"
    processed="提主唱、去混响" if r["kind"]=="voice" else "七模型分离、提主唱、去混响"
    message="。".join([src["uploader"]+" 上传",processed,
        "、".join(rejected) if rejected else "通过原有分离质量初筛"])
    if old_ids:message+="。与 "+ "、".join(old_ids)+" 取自同一录音的重叠时段，另列复查"
    if match["part_peak"]>=.8:message+="。局部声音相似 "+match["part_nearest"]+"，可能受长元音同音高影响"
    r.update(match=match,same_take_overlap=old_ids,group=group,status=status,path=r["listen"],
             title=titles[sid],reason=n["reason"],vowel=n["vowel"],reviewed=True,
             duplicate_of="",note=message+"。本机候选，未入训。",tags=[],spots=[],hz=None)
    if n["vowel"]!="—":r["tags"].append("元音 "+n["vowel"])
    if spot:
        r["hz"]=spot["hz"]
        count=spot["frames"]
        if count>=50:
            r["tags"].append("稳定低音")
            if count>=100:r["tags"].append("持续至少 1 秒")
        else:r["tags"].append("不足半秒")
        r["tags"].append("低于 235 Hz" if spot["hz"]<235 else "235 Hz 至 C4 以下")
        r["spots"].append(dict(label="低音 %.2f 秒"%(count/100),start=spot["start"],end=spot["end"]))
    else:r["tags"].append("未形成稳定低音")
    if old_ids:r["tags"].append("同录重叠")
    if rejected:r["tags"]+=rejected
    return r


def references(old):
    out=[]
    for key,comment in [
            ("W012","上轮现场参照。末尾带一点气，低处仍然结实。"),
            ("T039","已入训。由高处下行到较圆的低音。"),
            ("T008","已入训。较轻的低位元音，观察唱法和力度差别。"),
            ("T050","已入训。下行时尾部音量减弱。"),
            ("T112","已入训。音高较稳，仍能听到换字，不能只靠基频筛长元音。"),
            ("R091","原隔离参考。低位延长较明显，注意旧分轨叠录。")]:
        r=next(row.copy() for row in old if row["id"]==key)
        with np.load(RAW/(r["sha256"]+".npz")) as data:spot=interval(data)
        assert spot
        y,sr=sf.read(ROOT/r["listen"],always_2d=True)
        spot.update(characterize(y.mean(1),sr,spot))
        r.update(low=spot,hz=spot["hz"],tags=["旧录音"],reason=comment,
                 group="原素材参照",status="参照",vowel="—",
                 spots=[dict(label="低音 %.2f 秒"%(spot["frames"]/100),start=spot["start"],end=spot["end"])])
        out.append(r)
    return out


def collect():
    old=[r for r in read(HOME/"分类结果.json") if not r["duplicate_of"]]
    notes=read(BASE/"听评.json")
    match=read(BASE/"相似度.json")
    titles=read(BASE/"曲名.json")
    rows=[]
    for path in sorted((BASE/"检测").glob("*_dry.json")):
        data=read(path)
        key=data["id"]
        if digest(ROOT/data["listen"])!=data["sha256"]:raise ValueError(key)
        r=classify(data,notes[key],old,match[key],titles)
        rows.append(r)
    assert len(rows)==len(notes)==len(match)
    print(Counter(r["status"] for r in rows))
    for status in ["优先复核","补充备选","隔离待核","同录复查"]:
        sub=[r for r in rows if r["status"]==status]
        print(status," ".join(r["id"] for r in sub),
              round(sum(r["duration"] for r in sub),2),round(sum(r["low"]["frames"]/100 for r in sub if r["low"]),2),
              round(sum(r["low"]["voiced_s"] for r in sub if r["low"]),2))
    rows.sort(key=lambda r:list(GRADES.values()).index(r["status"]))
    allrows=rows+references(old)
    save(BASE/"低音清单.json",allrows)
    with (BASE/"低音分类.csv").open("w",encoding="utf-8-sig",newline="") as file:
        out=csv.writer(file)
        out.writerow(["编号","歌曲","状态","元音","时长秒","片内起点","片内终点","目标区间秒","双重确认秒","基频 Hz",
                      "音高跨度音分","周期相关","动态 dB","120–1100 Hz 能量占比 %","源片起点","源片终点",
                      "整段相似度","局部相似度","重叠旧段","听评","备注","来源","音频"])
        for r in allrows:
            s=r.get("low") or {}
            m=r.get("match",{})
            out.writerow([r["id"],r["title"],r["status"],r["vowel"],r["duration"],s.get("start"),s.get("end"),
                          s.get("frames",0)/100,s.get("voiced_s"),r["hz"],s.get("span_cents"),s.get("periodicity"),
                          s.get("dynamic_db"),s.get("low_band_pct"),r["start"],r["end"],m.get("peak"),
                          m.get("part_peak")," ".join(r.get("same_take_overlap",[])),r["reason"],r["note"],
                          r["song_source"],r["listen"]])
    pack()
    return allrows

def reel(rows,ids):
    y=[]
    table={r["id"]:r for r in rows}
    timeline=[]
    pos=0
    assert len(set(ids))==len(ids)
    for key in ids:
        r=table[key]
        assert r["status"] in ("参照","优先复核","补充备选") and key!="R091"
        z,sr=sf.read(ROOT/r["listen"],always_2d=True,dtype="float32")
        x=soxr.resample(z.mean(axis=1),sr,44100)
        s=r["low"]
        # The passage level, not the entire phrase, is matched for this comparison.
        sound=x[round(44100*s["start"]):round(44100*s["end"])]
        ref=np.sqrt(np.mean(sound**2))
        volume=min(.13/max(ref,1.e-6),.86/max(abs(x)))
        if pos:
            pause=np.zeros(19845,dtype="float32")
            y.append(pause)
            pos+=len(pause)
        x*=volume
        fade=np.linspace(0,1,220)
        x[:220]*=fade
        x[-220:]*=fade[::-1]
        y.append(x)
        timeline.append(dict(id=key,title=r["title"],status=r["status"],at_s=round(pos/44100,3),
                             focus=round(pos/44100+s["start"],3),seconds=s["frames"]/100,
                             hz=s["hz"],gain_db=round(float(20*np.log10(volume)),2),note=r["reason"]))
        pos+=len(x)
    dest=BASE/"低音长元音串听.wav"
    sf.write(dest,np.concatenate(y),44100,subtype="PCM_24")
    assert sf.info(dest).frames==pos
    save(BASE/"串听标记.json",dict(sha256=digest(dest),seconds=round(pos/44100,3),timeline=timeline))
    print(round(pos/44100,3),[(t["id"],t["at_s"]) for t in timeline])
    md=["# 低音长元音串听", "", "[播放串听](低音长元音串听.wav) · [逐段循环听](低音复听.html)", "",
        "每段保留起音和上下文。只对串听副本按目标区间平均电平近似匹配增益，峰值留有余量。间隔 0.45 秒。", "",
        "| 起点（秒） | 低音开始（秒） | 编号 | 歌曲 | 持续（秒） | 基频（Hz） | 听评 |","|---:|---:|---|---|---:|---:|---|"]
    for m in timeline:
        md.append("| {at_s:.2f} | {focus:.2f} | {id} | {title} | {seconds:.2f} | {hz:.1f} | {note} |".format(**m))
    (BASE/"串听时间表.md").write_text("\n".join(md)+"\n",encoding="utf8")


if __name__=="__main__":
    rows=collect()
    if (BASE/"串听顺序.json").is_file():
        reel(rows,read(BASE/"串听顺序.json"))
