"""Report actual per-song evidence separately from repeated validation terms."""
import math
import statistics
from training import quality11 as q
from training.data11 import quotas
from training.sources11 import BASE, read, write
from training.selected11 import resolve
from training.report11 import CHECKS
from assets import ROOT,digest


def split(score, chosen):
    held=chosen["summary"]["shifts"]["0"]
    full,reference=0.,0.
    for key,(_,weight,scale) in q.TERMS.items():
        if key in q.RECONSTRUCTION:
            reference+=weight*math.exp(-held[key]/scale)
        else:
            full+=weight*math.exp(-score["errors"][key]/scale)
    if abs(score["score"]-full-reference)>1.e-7:
        raise ValueError("评分拆解不一致")
    return dict(song=full,held=reference,total=score["score"])


def status(check):
    return "通过" if check["passed"] else "未通过（"+"、".join(CHECKS.get(k,k) for k in check["reasons"])+"）"


def summary():
    model,index,meta=resolve()
    chosen=read(BASE/"选轮.json")
    report=read(BASE/"整曲评分.json")
    audit=read(BASE/"试听"/"验收.json")
    if report["selection_sha256"]!=meta["selection"] or report["selected"]!=chosen["mixed"]:
        raise ValueError("选轮已经改变")
    epoch=meta["epoch"]
    progress=read(BASE/"mixed"/"进度.json")[epoch-1]
    coverage=progress["coverage"]
    take=[sum(items) for items in zip(*(quotas(i) for i in range(1,epoch+1)),strict=True)]
    if sum(take)!=3*meta["steps"] or progress["steps"]!=meta["steps"]:
        raise ValueError("采样总数异常")
    lines=[
      "# tomorin_sing · G 版整曲验收",
      "",
      f'混合组选中第 **{epoch} 轮**（{meta["steps"]} 步）。纯真人组暂停，未参与本次选轮和对比。'
      f'干声门槛{status(report["check"])}。保留 E＋J＋K 为默认基准。',
      "",
      "## 两首歌各自的表现",
      "",
      "两首歌的主唱和 J 伴奏均实际升 7 半音。每首歌只分析一次伴奏，两个模型使用同一次分离结果。"
      "整曲实测部分满分 77。其余 23 分来自同一组原调回唱，包括音色包络、声身和轻声保持。"
      "表内列出两部分，选轮及验收规则没有改变。工程分不能证明人耳偏好、真假声或歌词正确率。",
      "",
      "|歌|E 实测 /77|G 实测 /77|实测差|E 综合 /100|G 综合 /100|综合差|干声门槛|",
      "|---|---:|---:|---:|---:|---:|---:|---|"]
    rows=[]
    for row in report["songs"]:
        a=split(row["E"],chosen["E"])
        b=split(row["G"],chosen["mixed"])
        rows.append(dict(title=row["title"],E=a,G=b,delta=b["song"]-a["song"]))
        lines.append(f'|{row["title"]}|{a["song"]:.3f}|{b["song"]:.3f}|{b["song"]-a["song"]:+.3f}|'
                     f'{a["total"]:.3f}|{b["total"]:.3f}|{b["total"]-a["total"]:+.3f}|{status(row["check"])}|')
    avg=statistics.mean(r["delta"] for r in rows)
    lines+=[
      "", f'整曲实测两曲平均变化 **{avg:+.3f} / 77**。复用的回唱分 E 为 {a["held"]:.3f}，'
          f'G 为 {b["held"]:.3f}，固定差值 {b["held"]-a["held"]:+.3f} / 23。',
      "", "## 建议复听的位置", "",
      "先听干声，再对照相同 K 的混音，最后单独开关快压。下方是自动检测到的可能问题，尚未逐字核对歌词。"
      "弱字头指相对邻近元音的高频能量比导唱低超过 6 dB，偏强则高超过 6 dB。疑似丢失指短元音电平过低。"
      "偏强和听起来刺耳并不等同。旧版评分另外限制了音色能量比例的双向变化，旧门槛结果见[整曲评分](整曲评分.md)。",
      ""]
    def label(t):
        return f"{int(t//60)}:{t%60:05.2f}"
    for row in report["songs"]:
        e,g=row["E"],row["G"]
        x,y=(v["legacy"]["onsets"] for v in (e,g))
        lines+=[f'### 《{row["title"]}》', "",
             f'共 {x["eligible"]} 个有效字头。偏弱 {x["weak"]} → {y["weak"]}，'
             f'偏强 {x["strong"]} → {y["strong"]}，短元音疑似丢失 {x["lost"]} → {y["lost"]}。']
        risk=[v for v in g["events"] if v["lost"] or (v["level_db"] is not None and v["level_db"]< -6.)]
        risk.sort(key=lambda v:(not v["lost"],v["level_db"] or 0.))
        if risk:
            lines+=["优先复听 "+"、".join(label(v["time_s"])+("（疑似丢失）" if v["lost"] else "（偏弱）") for v in risk[:5])+"。"]
        if not row["i"]:
            import numpy as np
            from cover import transient11 as fast
            dry=np.load(BASE/"0/dry/G.npy",allow_pickle=False,mmap_mode="r")
            peak,local,top=fast._levels(dry)
            control,_=fast._control(peak,local,top,fast.PROFILE)
            def gain(t,tail=.08):
                a,b=[round(sec*fast.SR/fast.HOP) for sec in (t-.04,t+tail)]
                return float(control[max(0,a):b].max())
            strong=[ev for ev in g["events"] if ev["level_db"] is not None and ev["level_db"]>6.]
            hit=sum(gain(ev["time_s"])>.1 for ev in strong)
            lines+=["", "历史高音字头附近的自动测量如下。测量点由导唱确定，可能与字头起点相差数十毫秒。"
                    "正值越大，生成的辅音高频相对后续元音越突出。末列为 G 前置快压从复听位置前 40 毫秒到后 100 毫秒的最大衰减。",
                    "", "|复听位置|最近测量点|E 相对导唱|G 相对导唱|快压最大衰减|","|---|---:|---:|---:|---:|"]
            for name,t in (("开",206.69),("记",210.82),("很",217.14)):
                first,last=(min(v["events"],key=lambda z:abs(z["time_s"]-t)) for v in (e,g))
                def level(item):
                    return "缺测" if item["level_db"] is None else f'{item["level_db"]:+.2f} dB'
                lines.append(f'|{label(t)}「{name}」|{label(last["time_s"])}|{level(first)}|{level(last)}|{gain(t,.1):.2f} dB|')
            lines+=["",f'G 的 {len(strong)} 处偏强字头中，有 {hit} 处在测量窗内的快压降幅超过 0.1 dB。'
                    "快压根据主唱宽带峰值与局部峰均比触发。辅音比元音偏亮时，宽带峰值也可能很低。"]
        else:
            recovered=[ev for ev,v in zip(e["events"],g["events"],strict=True) if ev["lost"] and not v["lost"]]
            if recovered:
                lines+=["E 曾触发短元音疑似丢失而 G 未触发的位置有 "+"、".join(label(v["time_s"]) for v in recovered)+"。"]
        lines.append("")
    lines+=["## 训练与解释范围","",
        "混合组从官方 RVC v2 40 kHz 通用生成器和判别器独立重训 30 轮，共 2,550 步。"
        "检索库只用真人。稳定真人元音使用冻结 E 的八频带与两项谐波比例参考。"
        "纯真人对照组在第 8 轮保存可续训断点。本次仅比较 E 和 G 的完整方案，不能单独判断 AI 素材的贡献。",
        "", f'选中混合权重实际用了 {take[0]} 个真人窗、{take[1]} 个外部 AI 窗、{take[2]} 个 E 合成窗，'
             f'AI 共占 {sum(take[1:])/sum(take):.2%}。已接触 {coverage["clips"]} 段，'
             f'覆盖 {coverage["covered"]:,} / {coverage["frames"]:,} 帧。'
             "每次解码训练窗口 0.8 秒，乐句卷积感受野约 2.91 秒，训练提示限于原片段内。"
             "假声标签来自声学推断。", "",
        "五个检查点共用四段真人留出，合计 10.66 秒，来自两份录音。与 E 相比，训练素材、音色检索库、模型和推理保护均有变化。",
        "", "## 双级压缩与交付","",
        "原 K 保留动态均衡、去齿、Pro-C 2 慢压与空间处理。G2 在主唱上增加前置 3∶1 快压，"
        "预读 2 毫秒，释放 13 毫秒，最多减 2 dB。原 K 的 G 和双级 G2 共用同一份干声。干声对照未加两级压缩。",
        "", "|歌|候选突峰平均降幅|降幅 P95|压缩门槛|干声响差|混音响差|最高真峰值|",
        "|---|---:|---:|---|---:|---:|---:|"]
    for i,r in enumerate(rows):
        c=read(BASE/str(i)/"mix/G2.json")["compression"]
        d=c["changes"]["dual"]
        dry,mix=(audit[f"{i}/{k}"] for k in ("dry","mix"))
        peak=max(v["output_peak"] for part in (dry,mix) for v in part["versions"].values())
        passed="通过" if c["passed"] else "未通过"
        def db(value):
            return f"{value:.3f} dB" if value is not None else "不可测"
        lines.append(f'|[{r["title"]}]({i}/mix/双级压缩.md)|{db(d["spike_reduction_mean_db"])}|'
                     f'{db(d["spike_reduction_p95_db"])}|{passed}|{dry["spread"]:.5f} LU|{mix["spread"]:.5f} LU|{peak:.3f} dBTP|')
    lines+=["","各曲的两份干声、三份混音分别以固定增益匹配响度， WAV 为 44.1 kHz、双声道、24 位。"
        "压缩门槛衡量相对原 K 的变化，原 K 处理本身也可能改变弱字头。", "",
        "[等响音频](试听/) · [选轮](选轮.md) · [整曲评分](整曲评分.md) · [冻结标准](评分标准.md) · [数据复核](数据/数据复核.md) · [双级压缩历史试验](双级压缩/历史试验.md)",
        "", "## 在新歌曲中使用 G","",
        f'专用 [G 权重]({model.relative_to(BASE).as_posix()}) 和 [真人索引](../数据集10/voice.index) 通过项目的 G 解码器使用。'
        "工作室保持 E 默认。以下命令在项目目录运行，生成另一首歌时可替换输入文件名。"
        "仅比较原 K 时，把 `--dual-compress` 改为 `--compress`。", "",
        "```powershell",
        r'.\.venv\Scripts\python.exe sing.py "输入\周杰伦-搁浅.m4a" --voice stage11 --pitch 7 --literal-backing --room .08 --lift --auto-guide --dual-compress',
        "```", ""]
    write(BASE/"分数拆解.json",dict(rows=rows,mean_song_delta=avg,counts=take,coverage=coverage,
                selection=meta["selection"],manifest=digest(BASE/"试听/验收.json")))
    (BASE/"G版验收.md").write_text("\n".join(lines),encoding="utf8")
    print(rows,avg)


if __name__=="__main__":
    summary()
