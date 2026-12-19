"""Recheck dataset 10 register proxies, two withheld songs and 30-epoch window budgets on CPU."""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import fft
import torch

from cover import audio
from training import data11 as d, register10


def review_labels(data):
    detail = []
    for p, r in data.rows.items():
        wave, hz, _ = data.clips.get(p)
        measured = register10.analyze(wave, 40000, labels=r["after"]["source_labels"])
        d.require(measured == r["after"] and measured["high_spans"] == r["high_spans"]
                  and measured["falsetto_spans"] == r["light_spans"] and not r["register_verified"],
                  "声区标签与实际波形不符 "+r["id"])
        hint = data._light[p].numpy()
        d.require(not np.any(hint[hz<392]) and hint.min()>=0 and hint.max()<=np.float32(.85),
                  "假声软标签越界 "+r["id"])
        detail.append(dict(id=r["id"], kind=r["kind"], frames=len(hz), risks=d.risks(r),
                           dereverb_review=r["signal"]["dereverb"].get("review", False),
                           guide_pitch_hit=r.get("guide_pitch_hit"),
                           register=measured["falsetto_confidence"],
                           light_marked=round(measured["falsetto_s"]*100),
                           light_frames=int((hint>0).sum()), light_spans=len(r["light_spans"]),
                           high_spans=len(r["high_spans"]),
                           high_clear=round(measured["clear_c5_s"]*100),
                           high_agree=round(measured["agreed_c5_s"]*100)))
    groups = {}
    for k in d.KINDS:
        group = [r for r in detail if r["kind"]==k]
        groups[k] = dict(clips=len(group), register=dict(Counter(r["register"] for r in group)),
                         risks=[r["id"] for r in group if r["risks"]],
                         **{key:sum(r[key] for r in group) for key in
                            ("frames","light_marked","light_frames","light_spans",
                             "high_spans","high_clear","high_agree")})
    return dict(groups=groups, detail=detail)


def rehearsal(data):
    sampler = d.AttackSampler(data)
    gen = torch.Generator(device="cpu").manual_seed(d.SEED)
    exposure = Counter()
    stage_counts = []
    for first, last, goals in d.STAGES:
        counts = Counter()
        for epoch in range(first,last+1):
            paths = data.order(epoch)
            d.require(len(paths)==255, "抽样数异常")
            exposure.update(p.name for p in paths)
            counts.update(data.rows[p]["kind"] for p in paths)
            for i in range(0,d.DRAWS,d.BATCH):
                batch = paths[i:i+d.BATCH]
                d.require(len(set(batch))==3, "同批次重复片段")
                ns = [sampler.clips[p.name].length for p in batch]
                sampler.start_batch()
                for p,n in zip(batch,ns,strict=True):
                    sampler.register(p,n,0,n)
                sampler.select(torch.rand(d.BATCH,generator=gen),torch.tensor(ns)-d.attacks.SIZE+1)
            if epoch==15:
                sampler = d.AttackSampler(data,sampler.state())
        target = (100,0,0) if data.real_only else goals
        total = counts.total()
        hits = [counts[k] for k in d.KINDS]
        d.require(all(abs(n-p*total/100)<=1 for n,p in zip(hits,target,strict=True)), "分组抽样比例漂移")
        stage_counts.append(dict(first=first,last=last,goals=list(target),counts=hits,
                                 pct=[round(n*100/total,3) for n in hits]))
    result = d.summarize(sampler,sampler)
    d.require(result["draws"]==7650 and result["frames"]==result["covered"]
              and len(exposure)==len(data.files) and min(exposure.values())>=20
              and all(x["total"]==x["target_met"] for x in result["events"].values()),
              "裁窗覆盖未达标")
    return dict(**result, steps=result["draws"]//d.BATCH,
                plan_sha256=d.configuration(data)["schedule_sha256"],
                stages=stage_counts, visits=dict(sorted(exposure.items())))


def recording_scan(queries, song):
    """Screen one-second offsets as in p0, suppressing near-silent music windows."""
    size = d.p0.SR
    # A difference of long power-prefix sums can lose all precision in the
    # digital fade-out. Use local sums and exclude music below -80 dBFS.
    ones = np.ones(size)
    sums = np.convolve(song, ones, "valid")
    var = np.convolve(song*song, ones, "valid")-sums*sums/size
    valid = var >= size*1.e-8
    d.require(valid.any(), "对照曲全静音")
    scale = np.sqrt(np.where(valid,var,np.inf))
    nfft = fft.next_fast_len(len(song)+size-1,real=True)
    spectrum = fft.rfft(song,nfft)
    peak = dict(value=0., windows=0, music_silence_gate_dbfs=-80,
                skipped_lags=int((~valid).sum()), active_lags=int(valid.sum()))
    for uid, clip in queries.items():
        times = sorted(set(range(0,len(clip)-size+1,size//2)) | {len(clip)-size})
        for t in times:
            q = clip[t:t+size]
            q = q-q.mean()
            dots = fft.irfft(spectrum*fft.rfft(q[::-1],nfft),nfft)[size-1:len(song)]
            scores = np.abs(dots)/scale/max(float(np.linalg.norm(q)),1e-6)
            j = int(np.argmax(scores))
            peak["windows"] += 1
            if scores[j]>peak["value"]:
                segment = song[j:j+size]
                z = segment-segment.mean()
                exact = abs(np.dot(z,q))/(np.linalg.norm(z)*max(float(np.linalg.norm(q)),1e-6))
                d.require(abs(scores[j]-exact)<1e-6, "波形查重数值复算失败")
                peak.update(value=float(exact),id=uid,query_s=t/size,song_s=j/size)
    return peak


def holdout(data):
    refs, past = d.data07.reserved()
    queries = {r["id"]:d.p0.mono(data.clips.get(p)[0],40000) for p,r in data.rows.items()}
    result = {}
    for record in d.check_holdout(list(data.rows.values())):
        song = audio.decode(d.ROOT/record["path"],0,None)
        x = d.p0.mono(song.mean(1),audio.SR)
        peak = recording_scan(queries,x)
        d.require(peak["value"] < .8, "疑似与评测录音重合 "+record["title"])
        result[record["title"]] = peak
        print(record["title"],peak,flush=True)
    return dict(references=[r["id"] for r in refs], previous=[r["title"] for r in past],
                metadata_intersections=0, max_correlation=result)

def markdown(report):
    mix = report["mix"]
    real = report["real"]
    groups = report["register"]["groups"]
    scan = report["holdout"]["max_correlation"]
    rows = [
        "# G 版训练数据复核", "",
        "数据集 10 共 253 段，778.20 秒。歌手身份及发声方式沿用原素材记录，本次核验使用波形、特征和元数据，没有新增人工确认。",
        "",
        "## 声区和来源", "",
        "| 来源 | 片段 | 时长（秒）| 清晰 C5 及以上（秒） | 双算法均判为 C5 及以上（秒） | 假声倾向候选（秒） | RMVPE 复核后可用（秒） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k,label in zip(d.KINDS,("真人","外部 AI","E 合成"),strict=True):
        group = groups[k]
        values = " | ".join(f"{group[x]/100:.2f}" for x in
                           ("frames","high_clear","high_agree","light_marked","light_frames"))
        rows.append(f'| {label} | {group["clips"]} | {values} |')
    risks = [r for r in report["register"]["detail"] if r["risks"]]
    rows.extend(["",
        "复算 253 段 40 kHz 波形，全部与原声区记录一致。Praat 自相关与互相关用于音高复核。假声倾向来自音高、周期性和谐波比，仍可能受到共鸣峰和分离处理影响。只在 RMVPE 达到 G4 且与片段参考音高相差小于 20% 时给予正向软标签，未标注帧不强制判成真声。高音与假声时长可重叠。",
        "",
        f"保留全部 79 段 AI 辅助素材，其中 {len(risks)} 段降低重复频率。触发条件为净化后有声时间减少至少 0.15 秒、活跃段能量下降超过 0.8 dB，或合成音高命中率低于 90%。",
        "",
    ])
    for r in risks:
        hit = "" if r["guide_pitch_hit"] is None else f'，参考音高命中率 {r["guide_pitch_hit"]}%'
        rows.append(f'- {r["id"]} {"/".join(r["risks"])}{hit}，共抽取 {mix["visits"][r["id"]+".npz"]} 次')
    rows.extend(["", "## 分层抽样与覆盖", "",
        "以下比例按 0.8 秒解码窗口的抽取次数计算。每轮 255 次，每批 3 段，两组各 30 轮，共计每组 2,550 步。",
        "",
        "| 轮次 | 真人 | 外部 AI | E 合成 |", "|---|---:|---:|---:|"])
    for stage in mix["stages"]:
        detail = " | ".join(f"{n}（{pct:.2f}%）" for n,pct in zip(stage["counts"],stage["pct"],strict=True))
        rows.append(f'| {stage["first"]}–{stage["last"]} | {detail} |')
    totals = [sum(stage["counts"][i] for stage in mix["stages"]) for i in range(len(d.KINDS))]
    rows.append("| 全程 | "+" | ".join(f'{n}（{100*n/mix["draws"]:.2f}%）' for n in totals)+" |")
    rows.extend(["",
        "用独立 CPU 随机序列模拟裁窗，第 15 轮后从采样状态恢复。下面的覆盖率用于验证采样器，实际训练以各组日志为准。",
        ""])
    for label,arm in (("混合组",mix),("纯真人组",real)):
        lo,hi = min(arm["visits"].values()),max(arm["visits"].values())
        hits = sum(x["target_met"] for x in arm["events"].values())
        rows.append(f'- {label}每段抽取 {lo}–{hi} 次，覆盖 {arm["covered"]}/{arm["frames"]} 帧，{hits} 个起音或声区等事件达到规定次数。')
    rows.extend(["", "## 检索库与评测隔离", "",
        "训练扰动和推理索引均仅使用 174 段真人的 26,062 个向量。训练时逐个排除同曲、同 BV 与同源文件后再取 8 个近邻。38,959 个查询的 311,672 对近邻均已核查。",
        "",
        "四段真人留出、上轮两首对照及本轮两首整曲均未发现曲名、BV 或来源摘要冲突。另将训练波形按一秒窗口、半秒步长与两首原曲逐采样点比对，跳过音量低于 -80 dBFS 的近静音区间，以免片尾静音放大数值误差。筛查阈值为 0.8。该查重可发现重复录音，无法排除元数据缺失的变调、改编或翻唱。",
        ""])
    for k,x in scan.items():
        rows.append(f'- 《{k}》扫描 {x["windows"]} 个窗口，最大绝对归一化互相关 {x["value"]:.4f}，对应片段 {x["id"]}。')
    return "\n".join(rows)+"\n"


def main():
    torch.set_num_threads(2)
    mixed = d.Corpus()
    report = dict(seed=d.SEED, manifest_sha256=d.digest(d.MANIFEST), mix=rehearsal(mixed))
    print("混合组采样通过",flush=True)
    report["register"] = review_labels(mixed)
    print(report["register"]["groups"],flush=True)
    report["holdout"] = holdout(mixed)
    del mixed
    report["real"] = rehearsal(d.Corpus(real_only=True))
    print("真人组采样通过",flush=True)
    d.f10.write(d.HOME/"采样审查.json",report)
    (d.HOME/"数据复核.md").write_text(markdown(report),encoding="utf8")


if __name__ == "__main__":
    main()
