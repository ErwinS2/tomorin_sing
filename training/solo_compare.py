"""Compare the 20+2 runs on the same seven cached excerpts. No separation or voting writes."""
import argparse
import os
from statistics import mean
import torch

from assets import ROOT, digest
from training import mandarin, octave20
from training.longrun import atomic
from training.post_octave import EXPECTED, TITLES, STEPS, fingerprints, read, require, thermal
from training.verify_ballads import SCOPES

LOG = ROOT/"训练记录"
MODES = ("direct","fixed","post")
NAMES = ("纯净微调","增补权重配原净索引","增补权重配增补索引")


def compare(run):
    cfg = read(run/"配置.json")
    current = read(run/"评估-2.json")
    base = LOG/"纯净微调"
    prior = read(base/"评估-2.json")
    model = run/"模型"/"voice-2.pth"
    old = base/"模型"/"voice.index"
    new = run/"模型"/"voice.index"
    require(cfg["dataset"]=="独唱增补" and cfg["parent"]=="精训20"
            and cfg["learning_rate"]==2e-5 and cfg["segment_policy"]=="uniform"
            and cfg["audit_sha256"]==digest(LOG/"独唱增补"/"特征"/"audit.json"),"训练设置不符")
    require(digest(model)==current["model_sha256"] and digest(new)==current["index_sha256"]
            and digest(old)==EXPECTED[1] and prior["model_sha256"]==EXPECTED[0]
            and prior["source_sha256"]==current["source_sha256"],"权重、索引或验证曲不符")
    session=mandarin.Session(bundle=({"shared":(model,old),"new":(model,new)},{}))
    stats=[]
    for name,item in zip(TITLES,octave20.inputs(),strict=True):
        artist,title,start,sha,guide,back=item
        ref=read(ROOT/"输出"/"后移调对照"/(artist+" - "+title)/"对照.json")
        require(name==title and ref["start"]==start and ref["source"]==sha
                and ref["pcm_sha256"]==fingerprints(guide,back),"分轨片段不同")
        song=dict(title=title,start=start,pcm=ref["pcm_sha256"],scores={})
        for mode in MODES:
            mandarin.yield_to_studio()
            thermal.pause_if_hot(block=True)
            ids=ref["models"][mode]
            require((ids["model"],ids["index"])==EXPECTED and ref["rate"]==mandarin.RATE
                    and ref["room"]==.08,"旧试听参数变化")
            _,values,info=session.convert(guide.copy(),back.copy(),STEPS[mode],keys=("shared","new"))
            require(info.pop("pitch_plan")==ref["plans"][mode] and info==ref["guide"], "导唱参数变化")
            song["scores"][mode]=dict(base=ref["praat"][mode],**values)
        stats.append(song)
        print(title,len(stats),flush=True)
    report=dict(config=cfg,model=digest(model),base_model=EXPECTED[0],index=digest(new),
                shared_index=digest(old),songs=stats)
    lines=["# 两套 20+2 轮模型的升八度对照","",
        "同一精训 20 轮重建起点，均匀取段，学习率 0.00002。基线 139 段，增补版 153 段。每轮步数随训练集大小变化，不能把差异全部归因于新音频。两套模型各自搭配对应索引时，《茜》G4 以上命中率为 "
        +f"{prior['high_notes']['within_50_cents_pct']:.2f}% 和 {current['high_notes']['within_50_cents_pct']:.2f}%。","",
        "七首沿用相同的 16 秒乐句、导唱和伴奏。每首独立计算 Praat 干声与目标相差不超过 50 音分的帧占比，再按曲等权平均。每首只占一个样本，最高一成共约 10 秒。旧分数取自已经核对过分轨和模型的后移调组。","",
        "| 模型移调与后移调 | 音区 | "+" | ".join(NAMES)+" | 增补全套对基线的胜、平、负 |","|---|---|---:|---:|---:|---|"]
    for mode,label in zip(MODES,("12 + 0","9 + 3","0 + 12"),strict=True):
        for scope,text in SCOPES.items():
            a,b,c=([x["scores"][mode][k][scope]["within_50_cents_pct"] for x in stats]
                   for k in ("base","shared","new"))
            dif=[v-u for u,v in zip(a,c)]
            w=sum(d>0 for d in dif)
            l=sum(d<0 for d in dif)
            lines.append(f"| {label} | {text} | {mean(a):.2f}% | {mean(b):.2f}% | {mean(c):.2f}% | {w}、{len(dif)-w-l}、{l} |")
    lines.extend(["","本表不评价音色、咬字与自然度。一次短期微调无法证明长期训练效果。完整数据见同目录的 [逐曲测量](升八度复测.json)。",""])
    atomic(run/"升八度复测.json",report)
    (run/"升八度复测.md").write_text("\n".join(lines),"utf8")
    print("\n".join(lines))


def samples(run):
    import numpy as np
    from cover import audio
    from itertools import islice
    report=read(run/"升八度复测.json")
    a=LOG/"纯净微调"/"模型"
    b=run/"模型"
    bundle={"base":(a/"best.pth",a/"voice.index"),"new":(b/"voice-2.pth",b/"voice.index")}
    for key,(model,index) in bundle.items():
        expected=EXPECTED if key=="base" else (report["model"],report["index"])
        require((digest(model),digest(index))==expected,"试听模型改变")
    session=mandarin.Session(bundle=(bundle,{}))
    for row,item in zip(report["songs"][:2],islice(octave20.inputs(),2),strict=True):
        _,name,start,_,guide,back=item
        require((name,start,fingerprints(guide,back))==(row["title"],row["start"],row["pcm"]),"试听导唱改变")
        mandarin.yield_to_studio()
        thermal.pause_if_hot(block=True)
        mixes,stats,_=session.convert(guide,back,STEPS["fixed"],keys=("base","new"))
        for key in bundle:
            require(stats[key]==row["scores"]["fixed"][key],"试听与实测不符")
        volume=mandarin.match_loudness(mixes)
        require(abs(audio.loudness(mixes[0])-audio.loudness(mixes[1]))<.01,"响度不符")
        path=run/(name+" 增补前后.wav")
        audio.save(path,np.concatenate([mixes[0],np.zeros((mandarin.SR//2,2),"f"),mixes[1]]),final=True)
        print(path.name,volume,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",help="训练记录下的浏览器训练目录名")
    parser.add_argument("--samples",action="store_true",help="试听同一 +9 和 +3 设置下的增补前后变化")
    args=parser.parse_args()
    run=LOG/args.run
    require(run.resolve()==run and run.parent==LOG and run.name.startswith("浏览器-"),"训练目录不符")
    os.environ.setdefault("RVC_THERMAL_GUARD","1")
    torch.set_num_threads(4)
    if args.samples:
        samples(run)
    else:
        compare(run)
