"""Write lossless listening copies and verify the entire catalog independently of training."""
from collections import Counter
import csv
import json
import numpy as np
import soundfile as sf
import soxr
from assets import ROOT,digest
from training.vocal_catalog import pack
from training.vocal_features import HOME,read,save
from training.vocal_listen import bundle
from training.vocal_screen import run


def playlist(items,by_id):
    audio=[]
    marks=[]
    pos=0
    for label,ids in items.items():
        for key in ids:
            r=by_id[key]
            if r["duplicate_of"] or r["group"]=="pending":
                raise ValueError(key)
            y,sr=sf.read(ROOT/r["listen"],always_2d=True,dtype="float32")
            x=soxr.resample(y.mean(1),sr,44100) if sr!=44100 else y.mean(1)
            # Approximate active-level matching. Never change a training/source file.
            frames=x[:len(x)//441*441].reshape(-1,441)
            rms=np.sqrt((frames**2).mean(1))
            gain=min(.18/max(np.percentile(rms,88),1.e-6),.875/max(abs(x)))
            fade=np.linspace(0,1,220)
            x=x*gain
            x[:220]*=fade
            x[-220:]*=fade[::-1]
            if pos:
                gap=np.zeros(17640,"f")
                audio.append(gap)
                pos+=len(gap)
            marks.append(dict(id=key,category=label,at_s=round(pos/44100,3),duration=r["duration"],
                         title=r["title"],source=r["song_source"],status=r["status"],
                         take=r["reason"],gain_db=round(float(20*np.log10(gain)),2)))
            audio.append(x)
            pos+=len(x)
    path=HOME/"重点复听.wav"
    sf.write(path,np.concatenate(audio),44100,subtype="PCM_24")
    assert sf.info(path).frames==pos
    save(HOME/"重点复听.json",dict(seconds=round(pos/44100,3),sha256=digest(path),timeline=marks))
    lines=["# 重点复听","", "[播放串听](重点复听.wav) · [查看全部片段](逐段复听.html)", "",
           "仅在本串听中按活跃电平调整增益并加短淡入淡出，各段相隔 0.4 秒。点击编号可试听原片。", "",
           "| 起点（秒） | 复听重点 | 编号 | 歌曲 | 状态 | 听评 |","|---:|---|---|---|---|---|"]
    from urllib.parse import quote
    import os
    for m in marks:
        rel=quote(os.path.relpath(ROOT/by_id[m["id"]]["listen"],HOME).replace(chr(92),"/"))
        lines.append(f'| {m["at_s"]:.2f} | {m["category"]} | [{m["id"]}]({rel}) | {m["title"]} | {m["status"]} | {m["take"]} |')
    (HOME/"重点复听.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def check(rows):
    table={r["id"]:r for r in rows}
    if len(table)!=len(rows):raise ValueError("重复 ID")
    intervals={}
    for r in rows:
        if digest(ROOT/r["path"])!=r["sha256"]:raise ValueError(r["id"])
        info=sf.info(ROOT/r["listen"])
        if abs(info.duration-r["duration"])>.005:raise ValueError(r["id"])
        if any(not 0<=s["start"]<s["end"]<=r["duration"]+.0001 for s in r["spots"]):raise ValueError(r["id"])
        if r["duplicate_of"]:
            if table[r["duplicate_of"]]["group"]!="train":raise ValueError(r["id"])
            continue
        key=r.get("source_sha256") or r.get("song_source")
        if key and r["start"] is not None and r["end"] is not None:
            for a,b,k in intervals.setdefault(key,[]):
                if max(a,r["start"])+.005<min(b,r["end"]):
                    raise ValueError("同源交叠 "+k+" "+r["id"])
            intervals[key].append((r["start"],r["end"],r["id"]))
    html,paths=bundle()
    assert len(paths)==len(table) and all(path.is_file() for path in paths.values())
    assert all(r["id"].encode() in html for r in rows)
    return table


if __name__=="__main__":
    rows=run()
    by_id=check(rows)
    with (HOME/"分类表.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        out=csv.writer(fp)
        out.writerow(["编号","歌曲","状态","标签","片长秒","逐段复听","音高中位数 Hz","双测中低音秒","双测低于 C4 秒","同段","听评","来源备注","源片起点","源片终点","来源","文件"])
        for r in rows:
            out.writerow([r["id"],r["title"],r["status"],"、".join(r["tags"]),r["duration"],
              "是" if r["reviewed"] else "否",r["hz"],r["stats"]["low_s"],r["stats"]["below_c4_s"],
              r["duplicate_of"],r["reason"],r["note"],r["start"],r["end"],r["song_source"],r["listen"]])
    if (HOME/"串听顺序.json").exists():playlist(read(HOME/"串听顺序.json"),by_id)
    pack()
    print("已复听",sum(r["reviewed"] for r in rows),"条")
