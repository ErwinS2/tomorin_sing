"""Report the fixed baseline hotspots separately from re-detected contrasts."""
from pathlib import Path
import json
import statistics
from training.guard11_listen import HERE, PORT, catalog

ROOT = HERE.parent
URL = f"http://127.0.0.1:{PORT}/"


def read(file):
    return json.loads(file.read_text("utf8"))


def report():
    catalog()
    meta = read(HERE/"验收.json")
    docs = [read(ROOT/str(i)/"复核.json") for i in range(4)]
    playlist = meta["playlist"]
    events = [e for r in docs for e in r["events"]]
    hot = [e for e in events if e["G"].get("flag")]
    lines = [
        "# G 版字头抗噪消融",
        "",
        f"[打开整曲试听]({URL}) · [离线页面](试听/index.html) · [等响记录](试听/验收.json)",
        "",
        "四首歌均升 7 半音。使用混合数据集 10 的 G 版第 15 轮、真人检索 52% 和种子 2026。保留原导唱、基频、分段和设备。每个分段只生成一次，四个消融分支共用同一条解码器输出。未重训、重新分离或改动默认模型。没有伴奏、混响和混音压缩。",
        "",
        "## 两项保护单独与合用",
        "",
        "P 恢复频谱尖峰抑制，保留 2.4 dB 上限。N 恢复谐波间降噪，保留音高稳定度、气声和清辅音限制。两者只解除字头保护对各自强度的削弱。弱字补偿、发音与音量控制、后处理参数均保持 G 的设置。",
        "",
        "T 是从原版 G 独立分出的局部降噪实验。检测起音附近相对导唱电平和频谱占比都过高的频段。用约 27 毫秒短窗和 3.33 毫秒步长，尽量保留谐波、自然擦音和低频，单个频点最多衰减 8 dB。没有将导唱的波形或相位混回。T 在《搁浅》上调整，其余三首共用同一算法。",
        "",
        "最初试过把局部降噪接在 PN 后。《浪漫血液》209.70 秒的辅音相对元音从 G 的 −5.84 dB 变到 N 的 −6.06 dB、PN 的 −6.08 dB，越过偏弱门槛。最终用 G 单独接局部降噪，四首都按同一设置重算。各曲保留叠加实验统计。因为这些歌曲参与了方案选择，这组结果只代表本次回归检查。",
        "",
        f"用导唱固定 {len(events)} 个可评估字头。其中 {sum(r['measured'] for r in docs)} 个满足有声段频谱比较条件，原 G 标出 {len(hot)} 处。下表将每个分支放在同一批 G 的峰值时刻比较，每个字头只计一次。负值代表高频非谐波成分相对人声的占比降低。重新扫描会重新找各版的局部峰值。",
        "",
        "|方案|固定点平均变化 dB|中位变化 dB|下降 ≥1 dB|上升 ≥1 dB|重扫标记|偏弱|疑似丢字|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    summary = {}
    for k,label in playlist["arms"].items():
        changes = [e[k]["fixed_db"]-e["G"]["fixed_db"] for e in hot]
        s = dict(n=len(changes),avg=statistics.mean(changes),median=statistics.median(changes),
                 better=sum(v<=-1 for v in changes),worse=sum(v>=1 for v in changes),
                 flags=sum(e[k].get("flag",False) for e in events),
                 weak=sum(e[k]["weak_risk"] for e in events),lost=sum(e[k]["anchor_lost"] for e in events),
                 new_weak=sum(len(d["stats"][k]["weak_new"]) for d in docs),
                 new_lost=sum(len(d["stats"][k]["lost_new"]) for d in docs),
                 new_flags=sum(len(d["stats"][k]["noise_new"]) for d in docs),
                 early=sum(r["stats"][k]["unvoiced"] for r in docs))
        summary[k]=s
        lines.append(f"|{k} · {label}|{s['avg']:+.3f}|{s['median']:+.3f}|{s['better']}|{s['worse']}|{s['flags']}|{s['weak']}|{s['lost']}|")
    a,b=summary["G"],summary["T"]
    lines += [
        "",
        "## 逐曲复核",
        "",
        "|整曲试听|有效字头|G 标记|T 标记|固定点均值变化 dB|新增偏弱 / 丢字|响度 LUFS|组内最大响差 LU|",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for i,(r,s) in enumerate(zip(docs,meta["songs"])):
        g,t=r["stats"]["G"],r["stats"]["T"]
        lines.append(f"|[{r['title']}]({URL}?song={i}&arm=T)|{r['anchors']}|{g['flagged']}|{t['flagged']}|{t['hotspots_mean_db']:+.3f}|{len(t['weak_new'])} / {len(t['lost_new'])}|{s['target_lufs']:.2f}|{s['spread']:.7f}|")
    lines += [
        "",
        f"原 G 有 {a['weak']} 处偏弱。逐字比较后 T 新增偏弱 {b['new_weak']} 处，新增疑似丢字 {b['new_lost']} 处。另查未确认有声的前导段，短促高频突起由 {a['early']} 处变为 {b['early']} 处。T 重扫时新增 {b['new_flags']} 个相对反差标记。局部参照变轻也会使反差变大。",
        "",
        "## 建议复听",
        ""
    ]
    for i,(r,s) in enumerate(zip(docs,playlist["songs"])):
        links = " · ".join(f"[{x['label']} {int(x['at']//60)}:{x['at']%60:05.2f}]({URL}?song={i}&arm=T&at={x['at']})" for x in s["spots"])
        lines += [f"- **{r['title']}**　{links} · [逐字数据]({i}/复核.json)"]
    lines += ["","《黑色幽默》历史弱字头的 30 毫秒相对电平，负值越大表示越弱。",""]
    for t,level in docs[3]["stats"]["G"]["old"].items():
        new=docs[3]["stats"]["T"]["old"][t]
        lines.append(f"- {float(t):.2f} 秒　G {level:.2f} dB → T {new:.2f} dB，变化 {new-level:+.3f} dB")
    copies = sum(s["identical"] for s in meta["songs"])
    peak = max(z["output_peak"] for s in meta["songs"] for z in s["versions"].values())
    lines += [
        "","## 读数边界","",
        "频谱指标采用 40 毫秒 Hann 窗。导唱的基频估计与缓存相差不超过 50 音分，自相关至少 0.6，且周围 4–14 kHz 能量占比低于 10%。在字头起始至 80 毫秒间，求目标谐波之外的 4–14 kHz 功率占 170 Hz–14 kHz 的比值。这个比值比附近导唱及随后 90–180 毫秒有声段中位值均高至少 6 dB，且达到 −30 dB 时才标记。音高误差、换音和正常气声也可能被选中。此项不等同于人耳确认的电流音。",
        "",
        "前导段另查没有可靠有声判断的帧，要求高频电平、占比和局部突出度同时异常。偏弱沿用历史的辅音对后续元音比例差低于 −6 dB，疑似丢字沿用局部元音比导唱低超过 18 dB。两项都无法代替逐字听辨。",
        "",
        f"重算 G 有 {copies}/4 首与归档逐样本相同。20 条音频均为 44.1 kHz 双声道 24 位 WAV，整曲只施加常量增益和量化抖动。全组最大真峰值 {peak:.2f} dBTP。试听页的优先选项不影响工作室默认设置。",
        ""
    ]
    (ROOT/"字头消融.md").write_text("\n".join(lines),"utf8")
    (ROOT/"汇总.json").write_text(json.dumps(summary,indent=2,allow_nan=False),"utf8")
    print(summary)


if __name__=="__main__":
    report()
