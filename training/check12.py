"""Independent full-song pitch check. Kept separate from the anonymous player."""
from pathlib import Path
import json
import numpy as np
from training import scores07 as metric
from assets import digest

ROOT=Path(__file__).resolve().parents[1]/"训练记录"
BASE=ROOT/"三版盲听12"


def read(file):
    return json.loads(file.read_bytes())


def song(i):
    prev=ROOT/"架构11"
    old=prev if i<2 else prev/"加测"
    raw=(prev if i<2 else ROOT/"架构07")/str(i%2)
    prior=read(old/"整曲评分.json")["songs"][i%2]
    manifest=read(BASE/"试听"/str(i)/"dry.json")
    if prior["title"]!=manifest["title"] or prior["input"]!=digest(raw/"source.json"):
        raise ValueError("guide changed")
    guide,hz=(np.load(raw/(name+".npy"),allow_pickle=False,mmap_mode="r") for name in ("guide","hz"))
    ref=metric.prepare(guide,hz,steps=7)
    data={}
    for arm in ("E","G","E435"):
        path=(BASE/str(i) if arm=="E435" else old/str(i%2))/"dry"/(arm+".npy")
        dry=np.load(path,allow_pickle=False,mmap_mode="r")
        result=metric.evaluate_prepared(ref,dry) if arm=="E435" else prior[arm]["legacy"]
        if (result["reference"]!=ref.info or not result["eligible"] or
            result["dry_sha256"]!=metric._sha(dry) or digest(path)!=manifest["versions"][arm]["input"]):
            raise ValueError("reference or dry changed")
        data[arm]=dict(pitch=result["pitch"],upper=result["registers"][-1],
                       measured=result["dry_sha256"],frames=manifest["frames"])
    print(prior["title"],"verified full-song pitch",flush=True)
    return prior["title"],data


if __name__=="__main__":
    results=dict(song(i) for i in range(4))
    (BASE/"音高校验.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
    lines=["# 四首歌的音高校验 · 建议盲听后再看","",
           "三版使用同一导唱时间轴，目标基频为导唱升 7 半音。每首歌按导唱有效有声帧统计，偏差不超过 50 音分算命中，漏检也记入分母。高音区取该曲目标基频最高的三分之一。统计基于整曲浮点干声，沿用架构 07 的测量方法。E、G 复用经波形与参考校验的上轮测量。","",
           "音高命中率不能判断音色相似度、假声自然度或咬字。下表每格依次列出全曲和高音区的命中率。","",
           "| 曲目 | E435 | E | G |","|---|---:|---:|---:|"]
    for title,data in results.items():
        lines.append("| "+title+" | "+" | ".join(
            f'{data[a]["pitch"]["hit_pct"]:.2f}% / {data[a]["upper"]["hit_pct"]:.2f}%' for a in ("E435","E","G"))+" |")
    (BASE/"盲听后参考.md").write_text("\n".join(lines)+"\n","utf8")
