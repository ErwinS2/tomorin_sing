"""Four-song E/G comparison. A preselected pair and a historical regression pair stay distinct."""
import argparse
import statistics
from assets import digest
from training.sources11 import BASE,read,write
from training.extra11 import BASE as EXTRA
from training.summary11 import split,status
from training.p0_holdout import require


def help_frames(tag):
    data=read(BASE/"留出评分"/(tag+".json"))
    scores=[]
    for shift,key in ((0,"light_loss_pct"),(7,"high_not_hit_pct")):
        count=hits=0
        for row in data["clips"]:
            if row["shift"]!=shift: continue
            n=row["counts"][key]
            if n:
                count+=n
                hits+=round(n*(1.-row["errors"][key]/100.))
        scores.append(f"{hits}/{count}")
    return scores


def pair(folder,selected):
    report=read(folder/"整曲评分.json")
    manifest=read(folder/"试听/验收.json")
    require(report["selection_sha256"]==digest(BASE/"选轮.json") and report["selected"]==selected["mixed"],"权重签名错误")
    rows=[]
    for i,r in enumerate(report["songs"]):
        media=[manifest[f"{i}/{k}"] for k in ("dry","mix")]
        require(all(v["score_sha256"]==digest(folder/"整曲评分.json") and v["status"]["technical_passed"]
                    and v["spread"]<=.01 and v["pitch"]==7 for v in media),"成品或分数不一致")
        e,g=[split(r[k],selected[key]) for k,key in (("E","E"),("G","mixed"))]
        def fields(k):
            parts=r[k]
            o=parts["legacy"]["onsets"]
            return dict(weak=o["weak"],strong=o["strong"],lost=o["lost"],
                        high=100-parts["errors"]["high_not_hit_pct"],
                        residue=parts["spectral"]["residue_p90_db"])
        comp=read(folder/str(i)/"mix/G2.json")["compression"]
        require(comp["passed"]==media[1]["status"]["compression_passed"],"压缩验收不符")
        rows.append(dict(title=r["title"],E=e,G=g,delta=g["song"]-e["song"],dry=status(r["check"]),
                         legacy=status(r["legacy"]),before=fields("E"),after=fields("G"),
                         compression=comp["passed"],peak=comp["changes"]["dual"]["spike_reduction_mean_db"],
                         loudness=[v["spread"] for v in media],secs=r["seconds"]))
    return rows


def main(port):
    selected=read(BASE/"选轮.json")
    chosen=selected["mixed"]
    require(chosen["epoch"]==15 and chosen["group"]=="mixed","需要冻结的第 15 轮")
    new=pair(BASE,selected)
    old=pair(EXTRA,selected)
    rows=new+old
    url=f"http://127.0.0.1:{port}/listen11/"
    def links(i):
        return " · ".join(f"[{title}]({url}?song={i}&mode={mode}&track={track})"
             for title,mode,track in (("干声","model","dry"),("同 K","model","mix"),
                                      ("双压开关","compression","mix"),("成品","final","mix")))
    lines=["# tomorin_sing · G 版四首整曲对比","",
           f"同一份混合组第 15 轮权重，主唱和 J 伴奏均升 7 半音。[打开本机工作室]({url})，按 X 原位切换。",
           "", "## 补测两首旧歌", "",
           "沿用旧 E 干声、原 K 成品和完整分轨。每首歌内，G 与 E 的设备、导唱、随机种子、调号和分段相同。"
           "《浪漫血液》使用 CPU，《黑色幽默》使用显卡。这两首参与过字头保护及双级压缩开发，属于回归检查，单独列示。",
           "", "|曲目|E 整曲 /77|G 整曲 /77|实测变化|E 综合 /100|G 综合 /100|干声门槛|试听|",
           "|---|---:|---:|---:|---:|---:|---|---|"]
    for i in (2,3,0,1):
        r=rows[i]
        a,b=r["E"],r["G"]
        if i==0:
            lines+=["", "## 原先两首验收曲", "",
                    lines[8],lines[9]]
        lines.append(f'|{r["title"]}|{a["song"]:.2f}|{b["song"]:.2f}|{r["delta"]:+.2f}|'
                     f'{a["total"]:.2f}|{b["total"]:.2f}|{r["dry"]}|{links(i)}|')
    lines+=["", f'整曲实测部分满分 77。原先两曲平均变化 {statistics.mean(x["delta"] for x in new):+.2f} 分，'
             f'补测两曲平均变化 {statistics.mean(x["delta"] for x in old):+.2f} 分。'
             f'综合分另外包含共用的原调回唱结果（E {a["held"]:.2f}，G {b["held"]:.2f}，满分 23）。'
             "不把四次复用当作四份独立证据，工程分不直接等于听感。",
             "", "## 咬字、刺声与双压", "",
             "前三列计数及音高命中、非谐波能量均按 E → G 排列，使用混音前浮点人声。"
             "偏弱或偏强是辅音高频相对后续元音的比例与导唱相差超过 6 dB。非谐波能量取稳态高频相对能量 P90，数值降低只表明这类能量减少。"
             "最后两列用同一条 G 干声，对比原 K 和在 K 前增加快压的处理。",
             "", "|曲目|偏弱|偏强|疑似丢失|C5 以上命中 %|非谐波 dB|候选峰平均降幅|压缩验收|",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in old+new:
        def fmt(k,n=0):
            return f'{r["before"][k]:.{n}f} → {r["after"][k]:.{n}f}'
        p="通过" if r["compression"] else "未通过"
        avg=f'{r["peak"]:.3f} dB' if r["peak"] is not None else "未检出"
        lines.append(f'|{r["title"]}|{fmt("weak")}|{fmt("strong")}|{fmt("lost")}|'
                     f'{fmt("high",2)}|{fmt("residue",2)}|{avg}|{p}|')
    risks=read(EXTRA/"黑色幽默短元音.json")
    lines+=["", "### 《黑色幽默》两处历史弱字头","",
            "按有效人声的中位电平作对齐，再比较字头后的 30 毫秒短元音与导唱的响度差。低于 −18 dB 触发疑似丢失。"
            "F 仅用于检查旧问题，工作室仍为 E/G 两版盲听。", "",
            "|位置|E 干声|F 干声|G 干声|","|---|---:|---:|---:|"]
    for j,t in enumerate(risks["seconds"]):
        label=f"{int(t//60)}:{t%60:05.2f}"
        lines.append(f'|[{label}]({url}?song=3&mode=model&track=dry&at={t-1.5:.2f}&end={t+1.7:.2f})|'
                     +"|".join(f'{risks["arms"][k]["db"][j]:+.2f} dB' for k in ("E","F","G"))+"|")
    lines+=["","## G 改了什么","",
            "1. 保留 F 的发声状态与音高可信度分离、谐波和气声双声源、分音区共鸣、5 毫秒咬字提示、内部抗混叠、乐句规划、推理路径训练与跨曲真人检索。",
            "2. E 只对真人稳定元音提供八个频带与两项谐波比例参考。G 从官方通用底模重训。弱发音分支区分静音、清辅音和短时漏检，减少多个保护层叠加衰减。",
            "3. 单独惩罚异常高频和窄带突出，用连续的假声倾向调节气声、谐波和力度。保留自然爆破音。双级压缩属于混音，干声分不含这项处理。",
            "", "## AI 素材的作用", "",
            "纯真人组与混合组使用相同的官方底模、架构、随机种子、E 教师和真人检索库。"
            "纯真人组停在第 8 轮第 680 步，未进行本次试听。后续训练若继续，才会形成隔离合成音频影响的同轮次对照。",
            "", "混合组在 174 段真人素材之外加入 53 段外部 AI 翻唱和 26 段 E 合成。"
            "清晰 C5 以上覆盖从 59.41 秒增至 159.68 秒，假声倾向从 18.69 秒增至 46.40 秒。"
            "第 15 轮累计 3,825 个训练窗口中，AI 为 1,109 个（28.99%）。",
            "", "|真人选轮片段|原调轻声候选保持且音高命中|+7 时 C5 以上音高命中|","|---|---:|---:|"]
    for name,key in (("E","E"),("G","mixed-15")):
        lines.append("|"+name+"|"+"|".join(help_frames(key))+"|")
    lines+=["","上述统计单位是 10 毫秒帧。相邻帧并不独立，轻声候选合计只有 1.06 秒，来自参与选轮的真人片段。"
            "可以确认训练覆盖增加，并观察到 G 整体的变化。不能把 E 与 G 的差异单独归给 AI 音频，也不能据此认定生理假声正确。",
            "", "[补测原始评分](加测/整曲评分.md) · [补测音频](加测/试听/) · [原两曲验收](G版验收.md) · [选轮](选轮.md) · [数据核验](数据/数据复核.md)", ""]
    write(BASE/"四曲对比.json",dict(rows=rows,selection=digest(BASE/"选轮.json")))
    (BASE/"G版四曲对比.md").write_text("\n".join(lines),"utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("port",type=int)
    main(p.parse_args().port)
