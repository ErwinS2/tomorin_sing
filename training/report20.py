"""Check the saved parents and the independent pitch/ordering controls, offline."""
from __future__ import annotations

import argparse
import json
from assets import ROOT, digest
from training.validation20 import selection
from training.verify_ballads import check_song, require

HERE = ROOT/"训练记录"/"纯净微调"
BALLADS = HERE.parent/"慢情歌对照"
ARMS = ("direct20", "directNew", "split20", "splitNew")


def read(path):
    return json.loads(path.read_text("utf8"))


def check_weights(folder):
    import torch
    s = read(folder/"状态.json")
    require(s["status"]=="done", "需要已完成的实验")
    data = [read(folder/f"评估-{e}.json") for e in range(0,s["completed"]+1,2)]
    chosen = max(data[1:],key=selection)
    require(chosen["epoch"]==s["best"], "选优规则或历史数据不一致")
    for r in data:
        require(r["index_sha256"]==s["index_sha"] and r["dataset_sha256"]==s["audit"],"历史记录不一致")
        require([v["sha256"] for v in r["development"]]==[v["sha256"] for v in data[0]["development"]],
                "开发集导唱不一致")
    for row, cp, weight in ((chosen,"best-resume.pt","best.pth"),(data[-1],"resume.pt","voice.pth")):
        model = folder/"模型"/weight
        path = folder/"模型"/cp
        require(digest(model)==row["model_sha256"] and digest(path)==row["checkpoint"],"推理权重或断点不一致")
        state = torch.load(path, weights_only=True, map_location="cpu",mmap=True)
        require(state["parent"]["sha256"]==s["parent"] and state["signature"]==s["signature"]
                and state["parent"]["anchor"]["baseline"]==s["base_model"]
                and state["epoch"]==row["epoch"] and state["steps"]==row["epoch"]*70
                and state.get("segment_policy","uniform")==s.get("segment_policy","uniform")
                and state["offset"]==0,"训练起点或断点不一致")
        expected = 2e-5 * .999875 ** (row["epoch"]-1)
        for opt in ("opt_g","opt_d"):
            require(all(p["lr"]==expected for p in state[opt]["param_groups"]), "学习率错误")
        weights = torch.load(model, weights_only=True,map_location="cpu",mmap=True)["weight"]
        require(len(weights)==457 and all(torch.equal(state["g"][k].half(),w) for k,w in weights.items()),
                "推理参数与断点不符")
    return data, s["best"]


def dev_report(focus):
    import torch
    torch.set_num_threads(3)
    text=["# 20 轮起点的纯真人微调", "",
          "以原版联合精训 20 轮的全部 457 个推理张量为起点。训练专用编码器、判别器和随机状态由重跑补全，两套优化器清空历史。继续使用 RVC v2 40 kHz 和 FP32，两套 AdamW 的学习率均从 0.00002 开始，每轮乘 0.999875。每轮 139 条、70 步。", "",
          "两组使用完全相同的真人片段、索引和独立导唱。零步为原权重配新索引。表内前五项均为偏差不超过 50 音分的帧占比，漏检计为失败。《茜》按 G4 及以上计算，另两首以 16 秒片段全部有效帧计算。候选筛选取五项等权平均，保留一位小数，同分取较早轮次。极高音与最长缺失另列。", "",
          "命中率不能判定歌手身份、咬字、音色和声音饱满程度。两首中文歌在两种升调下重复使用，只作为开发集。新增 20 首慢情歌没有参加选模。", ""]
    for title,folder in [("常规随机取段",HERE)]+([("增加持续高音抽样",HERE/"高音取段")] if focus else []):
        reports,best = check_weights(folder)
        text.extend(["## "+title,"",f"本组候选为 **20+{best} 轮**。已校验候选及末轮的训练断点、推理参数、父模型、学习率和步数。最高训练显存分配约 {max(r['peak_train_mib'] for r in reports)} MiB。", "",
          "| 新增轮数 | 茜 G4+ | 安静 +5 | 安静 +12 | 搁浅 +5 | 搁浅 +12 | 均值 | 搁浅 +12 最高一成 | 搁浅 +12 最长漏检 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in reports:
            line=[r["high_notes"]["within_50_cents_pct"]]+[v["all"]["within_50_cents_pct"] for v in r["development"]]
            last=r["development"][-1]
            text.append(f"| {r['epoch']} | "+" | ".join(f"{n:.2f}%" for n in line)+
              f" | {sum(line)/5:.3f}% | {last['upper_decile']['within_50_cents_pct']:.2f}% | {last['all']['longest_undetected_ms']} ms |")
        text.append("")
    (HERE/"开发集对照.md").write_text("\n".join(text)+"\n","utf8")


def octave_report(partial):
    rows=read(BALLADS/"升八度实测.json")
    require(len(rows)==7 or (partial and rows),"升八度对照不完整")
    old=digest(HERE.parent/"精训"/"模型"/"best.pth")
    new=digest(HERE/"模型"/"best.pth")
    idx=digest(HERE/"模型"/"voice.index")
    expected={k:(old if k.endswith("20") else new,idx) for k in ARMS}
    text=["# 人声升八度，伴奏原调", "",
          "两种权重都使用纯净索引。每首同一段导唱与原调伴奏，模型直升 12 半音，或让后处理使用保留共振峰的移调分担一部分。在自动分担估计无需保护时，实验采用固定的模型升 9、后处理升 3。", "",
          "表格列出 Praat 在全部有效帧上相差不超过 50 音分的占比。检测上限 1050 Hz，和声、噪声及超出上限的极高音会影响测量。每首先盲听，再看数值。", "",
          "| 曲目 | 模型 + 后处理 | 原 20 直升 | 原 20 分担 | 微调直升 | 微调分担 |",
          "|---|---:|---:|---:|---:|---:|"]
    spread,peak=0.,-100.
    for row in rows:
        folder=ROOT/"输出"/"升八度对照"/(row["artist"]+" - "+row["title"])
        require(read(folder/"对照.json")==row, "升八度对照清单不一致")
        gap,tp=check_song(folder,row,expected,ARMS)
        spread,peak=max(gap,spread),max(peak,tp)
        for k,plan in row["plans"].items():
            require(plan["backing_semitones"]==0 and plan["rvc_semitones"]+plan["vocal_post_semitones"]==12
                    and (plan["vocal_post_semitones"]>0)==k.startswith("split"), "移调方式不一致")
        p=row["plans"]["split20"]
        scores=[row["praat"][k]["all"]["within_50_cents_pct"] for k in
                ("direct20","split20","directNew","splitNew")]
        text.append(f"| {row['title']} | {p['rvc_semitones']} + {p['vocal_post_semitones']} | "+
                    " | ".join(f"{n:.2f}%" for n in scores)+" |")
    text.extend(["",f"已核验 {len(rows)*4} 条 16 秒立体声 PCM 24 位试听，曲内最大响度差 {spread:.4f} LU，最高真峰值 {peak:.3f} dBTP。",""])
    (BALLADS/"升八度对照.md").write_text("\n".join(text),"utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--focus",action="store_true")
    parser.add_argument("--octaves",action="store_true")
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    dev_report(args.focus)
    if args.octaves:
        octave_report(args.partial)
    print("校验通过")
