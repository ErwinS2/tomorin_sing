"""Report the final E/F decision and reproducible examples at both ends of the distribution."""
from pathlib import Path
import numpy as np
from training import sources07 as src, scores07 as metrics, score_arms07 as audit
from training.final07 import AUDITION, final_weights, check, HOME
from training.ablate07 import ARMS
from training.sources07 import BASE, digest, read, write
from assets import ROOT

PLAY="http://127.0.0.1:17881/"
TASKS=("浪漫血液","黑色幽默")
GROUPS=dict(melody="旋律",period="周期性",articulation="咬字",attack="高频突起",phrase="乐句")
ERRORS=dict(not_hit_pct="音高未命中率 %",miss_pct="音高未检出率 %",period_mae="周期相关误差",
            level_db="字头相对能量误差 dB",timing_ms="高频重心时差 ms",attack_db="双向突起误差 dB",
            attack_p90_db="过强突起 P90 dB",phrase_db="乐句电平误差 dB")
MORE=dict(envelope_db="谱包络误差 dB",presence_db="高频平衡误差 dB")


def links(i,t=None,n=10):
    location="" if t is None else f"&at={max(0,t-3):.3f}&end={max(0,t-3)+n:.3f}"
    return " · ".join(f"[{label}]({PLAY}?song={i}&track={k}{location})" for k,label in
                       (("dry","干声"),("mix","混音")))


def spots(i,results):
    x,info=src.load(i)
    ref=metrics.prepare(x["guide"],x["hz"],7)
    outs={}
    for key in ("E","F"):
        path=BASE/str(i)/"dry"/(key+".npy")
        check(digest(path)==results[key]["evidence"]["audio"],"字头指标无法与干声配对")
        outs[key]=metrics.p0._features(np.load(path,mmap_mode="r",allow_pickle=False))
    amp=np.median(ref.feature["rms"][ref.valid])
    scales={k:float(np.median(v["rms"][ref.valid])/amp) for k,v in outs.items()}
    candidates=[]
    lost=[]
    counts={v:dict(weak=0,strong=0,lost=0,eligible=0,untimed=0) for v in ("E","F")}
    for j in ref.points:
        e=metrics.p0._event(j,ref.feature,ref.valid,outs,scales)
        if e["eligible"]:
            for v,c in counts.items():
                c["eligible"]+=1
                c["weak"]+=int(e[v]["weak_risk"])
                c["strong"]+=int(e[v]["strong_risk"])
                c["lost"]+=int(e[v]["anchor_lost"])
                c["untimed"]+=int(e[v]["centroid_delta_ms"] is None)
            if e["F"]["anchor_lost"] or e["E"]["anchor_lost"]:
                def rms(data,start):
                    return np.sqrt(np.mean(data["rms"][start:start+3]**2))
                def attenuation(v,at):
                    observed=rms(outs[v],at)
                    expected=rms(ref.feature,at)*scales[v]
                    return float(20*np.log10(observed/expected))
                anchor=round(e["anchor_s"]*100)
                repaired=any(a["start_s"]<=e["anchor_s"]<a["end_s"]
                            for a in info["sep"]["guide_integrity"].get("regions",[]))
                lost.append(dict(time=float(e["time_s"]),anchor=e["anchor_s"],
                                 level={v:attenuation(v,anchor) for v in "EF"},
                                 next_level={v:attenuation(v,anchor+6) for v in "EF"},
                                 repaired=repaired,uv=int((x["hz"][anchor:anchor+3]==0).sum()),
                                 versions="、".join(v for v in "EF" if e[v]["anchor_lost"])))
        k=round(e["anchor_s"]*100)
        if (not e["eligible"] or ref.groups[k]!=2 or e["time_s"]+7>info["seconds"]
                or any(e[v]["anchor_lost"] for v in ("E","F"))):
            continue
        e["difference"]=abs(e["F"]["signed_db"])-abs(e["E"]["signed_db"])
        candidates.append(e)
    candidates.sort(key=lambda e:e["difference"])
    for v,c in counts.items():
        check(all(val==results[v]["metrics"]["onsets"][k] for k,val in c.items()),"字头计数变化")
    if not candidates:
        return [],lost
    first=candidates[0]
    rest=[e for e in candidates[1:] if abs(first["time_s"]-e["time_s"])>=10]
    return [first]+rest[-1:],lost


def check_outputs():
    src.freeze()
    info=final_weights()
    check(info["checkpoint"]==digest(HOME/"模型"/"resume.pt"),"训练断点已改变")
    results=read(BASE/"配对评分.json")
    hold=read(BASE/"独立回唱.json")
    audio=read(AUDITION/"验收.json")
    check(results["complete"] and results["engine"]==audit._engine() and
          results["baseline"]==digest(BASE/"基准.json") and
          hold["weights"]["F"]==info["weights"],"评分与权重不符")
    for i in ("0","1"):
        arms=results["songs"][i]["arms"]
        check(set(arms)==set(ARMS)|{"F"},"消融缺项")
        folder=BASE/i
        probe=read(folder/"mix_ab07.json")
        check(not probe["fallbacks"] and len(probe["probes"])==15 and
              probe["inputs"]["E"]==arms["E"]["evidence"]["audio"] and
              probe["inputs"]["input"]==digest(folder/"source.json"),"插件消融不匹配")
        for v in ("E","F"):
            master=read(folder/"mix"/(v+".json"))
            check(not master["metrics"]["production"]["fallbacks"] and master["test"]["passed"] and
                  master["voice"]==arms[v]["evidence"]["audio"] and
                  master["plugins"]==probe["inputs"]["vst3"],"混音降级或干声不匹配")
            for mode in ("dry","mix"):
                group=audio[i+"/"+mode]
                entry=group["versions"][v]
                check(group["spread"]<=.01 and entry["output_peak"]<=-1.1 and
                      entry["frames"]==results["songs"][i]["samples"] and
                      entry["sha256"]==digest(AUDITION/i/(v+"_"+mode+".wav")) and
                      entry["input"]==(master["sha256"] if mode=="mix" else master["voice"]),"成品不匹配")
    check(metrics.aggregate([results["songs"][i]["arms"]["F"]["pair"] for i in ("0","1")])
          ==results["overall"]["F"],"无法复算结论")
    return results,hold,audio,info


def report():
    r,h,a,info=check_outputs()
    decision=r["overall"]["F"]
    title="F 达到本轮工程晋级要求" if decision["passed"] else "F 未达到晋级要求，保留 E 为默认音色"
    summary=["# tomorin_sing · 架构 07 整曲验收","",f"**{title}。** 两曲等权，"
             f"E {decision['baseline']:.3f}，F {decision['score']:.3f}，变化 {decision['delta']:+.3f} 分。",
             "","| 整曲，均升 7 半音 | 秒 | E | F | 变化 | 单曲未达项 | 等响复听 |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    songs=[r["songs"][str(i)]["arms"] for i in range(2)]
    for i,song in enumerate(songs):
        p=song["F"]["pair"]
        why="、".join(map(audit._why,p["reasons"])) or "无"
        seconds=a[f"{i}/dry"]["seconds"]
        summary.append(f"| {TASKS[i]} | {seconds:.3f} | {p['baseline']:.3f} | {p['score']:.3f} | "
                       f"{p['delta']:+.3f} | {why} | {links(i)} |")
    summary.extend(["","平均改善至少要达到 0.20 分，并有两类指标各提高至少 0.05 分。两首歌还须分别通过全部保护门槛。"
             "下表及上表的差值均在舍入前计算。","",
             "双击 [架构07整曲对照.bat](架构07整曲对照.bat) 可重开本机播放器。X 原位切换，D 切干声，M 切完整混音。支持随机盲听。",
             "","## 干声评分","",
             "五类加权分的等权变化为"+"，".join(k+f" {decision['contributions'][v]:+.3f}" for v,k in GROUPS.items())+"。",
             "数据用混音前浮点干声计算。下表八项均为误差，数值越低越好。总分越高越好。",
             "","| 误差 | 浪漫血液 E | 浪漫血液 F | 黑色幽默 E | 黑色幽默 F |",
             "| --- | ---: | ---: | ---: | ---: |"])
    for key,label in ERRORS.items():
        vals=[s[v]["metrics"]["errors"][key] for s in songs for v in "EF"]
        summary.append(f"| {label} | "+" | ".join(f"{v:.4f}" for v in vals)+" |")
    summary.extend(["","[冻结评分标准](训练记录/架构07/评分标准.md) · [分歌指标和保护消融](训练记录/架构07/消融与候选验收.md) · [逐条门槛](训练记录/架构07/配对评分.json)",
                    "","### 高音字头复听","",
                    "从每首歌可测且未丢元音的高音区字头中，选双向突起绝对误差变化最小和最大的两处，间隔至少 10 秒。按后续元音的导唱目标音高分组。下表为相对导唱的有符号突起，正值偏强，负值偏弱。极端片段只供定位，不参与选轮或调参。",
                    "","| 歌名 | 字头时间 | E，dB | F，dB | 绝对误差变化，dB | 10 秒循环 |",
                    "| --- | --- | ---: | ---: | ---: | --- |"])
    missing=[]
    for i,song in enumerate(songs):
        extremes,lost=spots(i,song)
        missing.extend((i,item) for item in lost)
        for x in extremes:
            t=x["time_s"]
            summary.append(f"| {TASKS[i]} | {int(t//60)}:{t%60:05.2f} | {x['E']['signed_db']:+.2f} | "
                           f"{x['F']['signed_db']:+.2f} | {x['difference']:+.2f} | {links(i,t)} |")
    summary.extend(["","### 咬字风险复核","",
                    "下表按导唱锁定同一批可测字头。字头比后续短元音相对偏弱或偏强超过 6 dB 分开计数。短元音参考窗相对能量偏低会计为丢失，同时计入重心不可测。两个计数可以指向同一处，不能当作两次漏字。",
                    "","| 歌名 | 版本 | 可测字头 | 偏弱 | 偏强 | 元音丢失风险 | 重心不可测 |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for i,song in enumerate(songs):
        for v in "EF":
            c=song[v]["metrics"]["onsets"]
            summary.append(f"| {TASKS[i]} | {v} | {c['eligible']} | {c['weak']} | {c['strong']} | {c['lost']} | {c['untimed']} |")
    if missing:
        summary.extend(["","以下窗口由导唱上的 Praat 标定。电平按有效帧中位数归一化，比较各自与同时刻导唱的差值。每个窗口长 30 毫秒，另查 60 毫秒后的电平。RMVPE 无声帧数表示模型输入音高为零的帧数。两套检测器分歧、局部衰减和听感上的吞字需要分别核实。","",
                        "| 位置 | 触发版本 | RMVPE 无声帧 | 导唱修复区 | E / F 电平差 dB | 60 毫秒后 E / F 电平差 dB | 复听 |",
                        "| --- | --- | ---: | --- | ---: | ---: | --- |"])
        for i,item in missing:
            t=item["anchor"]
            values=[" / ".join(f"{item[k][v]:+.1f}" for v in "EF") for k in ("level","next_level")]
            summary.append(f"| {TASKS[i]} {int(t//60)}:{t%60:05.2f} | {item['versions']} | {item['uv']} / 3 | "
                           f"{'是' if item['repaired'] else '否'} | {values[0]} | {values[1]} | {links(i,t)} |")
    if missing:
        summary.extend(["","两个检测器对发声状态的判断可能不同。优先核查这些位置的导唱、清浊过渡和声源增益。局部能量偏低本身不能确定是音高提取、声源还是后处理造成的。"])
    summary.extend(["","## 保护开关","",
        f"每曲在 E 上逐项检查 {len(ARMS)-1} 个干声条件。‘字头检索保护’是整组撤去，另有两行拆开检索回退分支。声源、声道和增益控制可能相互影响，各行不能相加。相邻有声帧差分属于替换实验。去混响、导唱检测与修复属于上游实验，重做原调测音，保留 E 的合成切点和噪声种子。",
        ""])
    order=sorted(((v["delta"],k) for k,v in r["overall"].items() if k!="F"))
    summary.extend(["| 条件 | 两曲平均分变化 |","| --- | ---: |"])
    for change,k in order:
        status="两曲未触发" if all(s[k]["evidence"]["identity"] for s in songs) else f"{change:+.4f}"
        summary.append(f"| {audit.LABELS[k]} | {status} |")
    coverage=info["coverage"]
    check(coverage["covered"]==coverage["frames"] and all(s["target_met"]==s["total"] for s in info["events"].values()),"训练材料未覆盖")
    eligible=[audit.LABELS[k] for _,k in order if r["overall"][k]["passed"]]
    summary.extend(["","双曲验收通过的消融条件为"+("、".join(eligible) or "零项")+"。未触发或分差小都不足以支持删除。E 上单项消融的结果不能直接当作 F 上的因果结论。",
        "","## 模型、资料与训练","",
        f"从已核验的 RVC v2 40 kHz 通用 G/D 独立训练 {info['epoch']} 轮、{info['steps']} 步，批量 3，种子 2026。F 没有继承 E 的权重及优化器。固定末轮参与验收。E 与 F 使用各自匹配的索引，检索率 52%。因此比较反映训练集、索引、训练方法和架构的联合变化。",
        "",f"共抽取 {coverage['draws']:,} 个训练窗口，覆盖全部 {coverage['covered']:,} 个标注帧，{len(info['events'])} 类发声事件达到预设采样目标。训练覆盖率用于检查抽样情况，不能代替泛化评估。",
        "","| 方向 | 本轮实现 |","| --- | --- |",
        "| 音高与发声状态 | 音高可信度使用周期对比监督，与周期强度、气声和发声力度分开预测。音高变化只比较相邻有声帧。 |",
        "| 声源与声道 | 基频及谐波、气声噪声分别控制。三组音域权重混合 13 个实际频率控制点。 |",
        "| 咬字 | 5 毫秒分辨率的八类声学弱标签，参与内容编码和高频控制。未引入逐字歌词对齐。 |",
        "| 推理路径训练 | 跨曲检索扰动和特征扰动，每步监督先验分支的谱形、周期与时序，每四步对先验输出做一次对抗与特征匹配。 |",
        "| 抗混叠 | 解码器各级上采样前及最终输出卷积前修正非线性折点，保留末端抗混叠。 |",
        "| 乐句表达 | 2.91 秒扩张卷积残差控制与全曲提示共同调整强弱、气息与收尾，保留弱导唱跟随。 |",
        "| 训练材料 | 163 段扩至 174 段，共 520.66 秒。新增 11 段来自已有真人录音。模拟检索排除了同曲和同录音。无合成训练材料。 |",
        "| 重叠保护 | 逐个旁路并复核适用条件。F 按发音类别区分清晰摩擦声和疑似过强噪声，降低误抑制的风险。 |",
        "","[数据审查](训练记录/架构07/数据/数据审查.md) · [训练配置](训练记录/架构07/独立重训/训练配置.json) · [训练完成记录](训练记录/架构07/独立重训/训练完成.json)",
        "","### 独立回唱","",
        "两份留出录音、4 段共 10.66 秒，原调、零检索，录音等权。现场录音有同曲异演历史。只用于额外验证，未用于选择轮次或晋级。负差表示误差下降。",
        "","| 误差 | E | F | F 减 E |","| --- | ---: | ---: | ---: |"])
    means=h["recording_mean_errors"]
    labels={**ERRORS,**MORE}
    for k in means["E"]:
        vals=[means[v][k] for v in ("E","F","F_minus_E")]
        summary.append(f"| {labels.get(k,k)} | "+" | ".join("—" if v is None else f"{v:.4f}" for v in vals)+" |")
    summary.extend(["","[回唱数据](训练记录/架构07/独立回唱.json)中的音色、音高和字头代理指标均无法确认声音身份、歌词识别率与个人偏好。训练集仍可能残留历史演唱者误认。",
        "","## 混音与等响交付","",
        "两版共用一次完整分离、同一条原调音高与同一份 J 的 +7 伴奏。工作室手动 +7 通常会选等价调的 −5 伴奏，本次实验强制 J 实际上移 7 半音。K 使用 0 dB 人声增益、8% 混响、轻压缩和六款本机插件，均无降级。两种声音触发的自适应参数可不同。原始混音已通过人声与伴奏复加校验。",
        "","每对仅施加各自恒定的全曲增益，保留动态，最终采用 44.1 kHz 立体声 24 位 PCM，干声为双声道相同信号。以下数据回读自成品。",
        "","| 曲目与音轨 | E，LUFS | F，LUFS | 差值绝对值，LU | E，dBTP | F，dBTP |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for i in range(2):
        for key,name in (("dry","干声"),("mix","混音")):
            item=a[f"{i}/{key}"]
            m,n=[item["versions"][v] for v in "EF"]
            summary.append(f"| {TASKS[i]} {name} | {m['output_lufs']:.4f} | {n['output_lufs']:.4f} | {item['spread']:.6f} | "
                           f"{m['output_peak']:.3f} | {n['output_peak']:.3f} |")
    summary.extend(["","每曲另做 15 项混音保护检查。前 12 项比较同一上游信号在本处理级的变化，最后 3 项在 K 总线分别旁路。此处衡量作用量，不作主观质量排名。",
        "","[浪漫血液混音检查](训练记录/架构07/0/混音消融.md) · [黑色幽默混音检查](训练记录/架构07/1/混音消融.md) · [WAV 验收及指纹](训练记录/架构07/试听/验收.json) · [清理记录](训练记录/架构07/清理记录.json)",
        "","清理了已核对历史试听的可再生伴奏缓存，并将《浪漫血液》的 4 个[等同输入](训练记录/架构07/等同输入合并.json)与制作 04 共享存储。两个目录的文件名均保留，勿就地改写硬链接。保留了各次训练断点与消融所需的浮点干声。",
        "","## 复核","",
        "在项目根目录可独立重算干声评分和验收报告。需要原始浮点干声及冻结的规则文件。",
        "","```powershell",".\\.venv\\Scripts\\python.exe -B -m training.score_arms07 --complete --recheck",
        ".\\.venv\\Scripts\\python.exe -B -m training.report07","```",""])
    (ROOT/"架构07整曲对照.md").write_text("\n".join(summary),"utf8")
    print(title,decision["delta"])


if __name__=="__main__":
    report()
