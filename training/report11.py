"""Frozen-choice diagnostics. Import and call only from training.eval11 select / full."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from assets import digest
from training import quality11 as q, sources11 as src
from training.p0_holdout import require, read

BASE = src.BASE
CATEGORIES = {
    "timbre":"音色与共鸣", "diction":"咬字与完整性", "pitch":"音准", "harshness":"刺声与伪影",
    "period":"周期稳定", "register":"高音与声区", "dynamics":"乐句动态",
}
CHECKS = {
    "lost":"元音丢失", "weak":"弱字头", "pitch":"音高命中", "body":"声身偏差", "soft":"弱唱衰减",
    "period":"周期误差", "edge_p90_db":"中高频能量", "residue_p90_db":"高频非谐波",
    "eligible":"参考覆盖", "untimed":"重心缺测", "high":"高音命中", "score":"单曲分差",
    "body_0":"低音区声身", "body_1":"中音区声身", "body_2":"高音区声身",
    "song_0":"搁浅", "song_1":"普通朋友", "net_gain":"两曲净增", "selection":"选轮保护",
}


def _status(check):
    return "通过" if check["passed"] else "未通过（"+"、".join(CHECKS.get(k,k) for k in check["reasons"])+ "）"


def selection_text(row):
    a = row["E"]["summary"]
    lines = [
        "# G 版真人留出选轮", "",
        f'混合组第 {row["mixed"]["epoch"]} 轮进入整曲对照，选轮保护{_status(row["mixed"]["check"])}。'
        f'纯真人组第 {row["real"]["epoch"]} 轮，选轮保护{_status(row["real"]["check"])}。', "",
        "仅使用两份录音中的四段真人片段，共 10.66 秒。原调和升 7 半音共享相同片段。"
        "每种调的参考范围如下，单位为 10 毫秒帧或字头事件。", "",
        "|调|有声|C5 以上|轻声候选保持|换声附近|弱唱|稳态采样|字头|快速字头|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k,v in a["counts"].items():
        fields = ["not_hit_pct","high_not_hit_pct","light_loss_pct","transition_not_hit_pct",
                  "soft_loss_db","edge_excess_db","timing_ms","rapid_ms"]
        lines.append("|"+k+"|"+"|".join(str(v[f]) if v[f] else "不计" for f in fields)+"|")
    lines.extend([
        "", "原调声身与轻声指标用于检测音色变化，升调只做压力测试。统计总数包含两种调。"
        "留出片段和快速字头很少，分数接近时尤其需要谨慎解读。", "",
        "|组别|轮|步|得分|音高命中 %|声身误差 dB|偏弱字头|丢失|选轮保护|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for label, group in (("E", [row["E"]]), ("纯真人",row["candidates"]["real"]),
                         ("混合",row["candidates"]["mixed"])):
        for item in group:
            m = item["summary"]
            status = _status(item["check"]) if "check" in item else "基准"
            lines.append(f'|{label}|{item["epoch"]}|{item["steps"]}|{m["score"]:.3f}|'
                         f'{100.-m["errors"]["not_hit_pct"]:.2f}|{m["errors"]["body_mae_db"]:.3f}|'
                         f'{m["onsets"]["weak"]}|{m["onsets"]["lost"]}|{status}|')
    lines.extend(["", "## 同步数混合组减纯真人组", "",
                  "以下均为分数差，正数为混合组该项得分更高。此对照比较整套混合课程，"
                  "不单独归因于某一种 AI 音源或单项改动。", "",
                  "|轮|总分|"+"|".join(CATEGORIES.values())+"|", "|---|"+"---:|"*(1+len(CATEGORIES))])
    for pair in row["same_step"]:
        lines.append(f'|{pair["epoch"]}|{pair["delta"]:+.3f}|' +
                     "|".join(f'{pair["points"][k]:+.3f}' for k in CATEGORIES)+"|")
    lines.extend(["", "参阅[冻结标准](评分标准.md)、[分数和指纹](选轮.json)及[逐片报告](留出评分/)。",
                  "E 和两组新模型均使用各自配套的真人索引，检索比例为 52%。两首整曲不参与选轮。", ""])
    return "\n".join(lines)


def _dry(i, arm, selected, source, arrays):
    folder = BASE/str(i)
    path = folder/"dry"/(arm+".npy")
    meta = read(path.with_suffix(".json"))
    plan = meta["plan"]
    require(meta["input"] == digest(folder/"source.json") and meta["sha256"] == digest(path)
            and meta["seed"] == 2026 and meta["frames"] == source["n"], "干声签名或种子变更")
    require(meta["guide"] == q.legacy._sha(arrays.get("ref", arrays["guide"]))
            and meta["pitch"] == q.legacy._sha(arrays["hz"]), "干声参考或基频不符")
    require(plan["rvc_semitones"] == plan["voice_semitones"] == plan["backing_semitones"] == 7
            and plan["vocal_post_semitones"] == 0 and plan["synthesis_seed"] == 2026
            and plan["index_rate"] == .52 and plan["rvc_sample_rate"] == 40000
            and not plan["phrasing"] and plan["retrieval_mode"] == "base"
            and plan["noise_scale"] == .66666, "干声推理预设与基准不符")
    for key,value in (("model_sha256",selected["sha256"]),("epoch",selected["epoch"]),
                      ("index_sha256",selected["index_sha256"])):
        if arm == "G" or key in meta:
            require(meta[key] == value, f"{arm} 干声使用的模型或索引不一致 {key}")
    y = np.load(path,allow_pickle=False,mmap_mode="r")
    require(y.shape == (source["n"],) and y.dtype == np.float32 and
            q.legacy._sha(y) == meta["pcm"], "干声格式、时长或 PCM 不符")
    return y, dict(manifest=digest(path.with_suffix(".json")),sha256=meta["sha256"],
                   device=meta["device"],pcm=meta["pcm"],model=selected["sha256"])


def _song(i, saved):
    arrays, source = src.load(i)
    plan = source["plan"]
    require(plan["rvc_semitones"] == plan["backing_semitones"] == 7
            and plan["vocal_post_semitones"] == 0 and source["back"]["analysis_passes"] == 1
            and not source["back"]["fallbacks"], "升调与 J 基准不符")
    require(source["n"] == len(arrays["guide"]) == len(arrays["band"]), "参考长度不一致")
    # Keep the original guide as target even where the actual inference uses enhanced input.
    panel = q.prepare(arrays["guide"], arrays["hz"], 7)
    result = dict(i=i, title=src.NAMES[i], seconds=source["n"]/44100,
                  input=digest(BASE/str(i)/"source.json"), backing=source["files"]["band"])
    for arm,key in (("E","E"), ("G","mixed")):
        selected = saved[key]
        dry, signature = _dry(i,arm,selected,source,arrays)
        r = q.evaluate(panel,dry)
        r.update(q.song_points(r,selected["summary"]))
        result[arm] = dict(signature=signature, **r)
        print(result["title"], arm, r["score"], r["legacy"]["score"], flush=True)
    a,b = result["E"], result["G"]
    require(a["signature"]["device"] == b["signature"]["device"], "两版推理设备不同")
    result["check"] = q.song_check(a,b)
    result["legacy"] = q.legacy.compare(a["legacy"],b["legacy"])
    return result


def aggregate(songs, selected):
    require(len(songs) == 2 and tuple(r["title"] for r in songs) == tuple(src.NAMES),
            "两首整曲必须齐备且顺序正确")
    old = q.legacy.aggregate([r["legacy"] for r in songs])
    checks = [r["check"] for r in songs]
    means = {k:sum(item[k] for item in checks)/2 for k in ("baseline","score","delta")}
    gates = dict(selection=selected["passed"], net_gain=means["delta"] >= .20,
                 song_0=checks[0]["passed"], song_1=checks[1]["passed"])
    contributions = {k:sum(item["contributions"][k] for item in checks)/2 for k in CATEGORIES}
    return dict(check=q.legacy._decision(gates,contributions=contributions,**means),legacy=old)


def full_text(report):
    d, old = report["check"], report["legacy"]
    selected = report["selected"]
    lines = [
        "# G 版干声整曲验收", "",
        f'**{_status(d)}。** E 均分 {d["baseline"]:.3f}，G 均分 {d["score"]:.3f}，'
        f'差值 {d["delta"]:+.3f}。G 采用混合组第 {selected["epoch"]} 轮。'
        + ("尚需独立验证混音与主观听感。" if d["passed"] else "保留 E 为基准。"), "",
        "两曲均升 7 半音。所有测量使用未压缩、未加混响、未作试听等响增益的干声。"
        "新分中 23 分沿用选轮时的原调回唱，包括音色与轻声保持，余下 77 分来自每首歌曲。"
        "声音身份相似度、真假声、主观刺耳感和字词正确率均未得到直接测量。", "",
        "|曲目|秒|E 新分|G 新分|差值|新门槛|E 旧分|G 旧分|旧门槛|",
        "|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for row in report["songs"]:
        m,n = row["check"], row["legacy"]
        lines.append(f'|{row["title"]}|{row["seconds"]:.2f}|{m["baseline"]:.3f}|{m["score"]:.3f}|'
                     f'{m["delta"]:+.3f}|{_status(m)}|{n["baseline"]:.3f}|{n["score"]:.3f}|{_status(n)}|')
    lines.extend(["", f'架构 07 口径均分 {old["baseline"]:.3f} → {old["score"]:.3f}，'
                  f'差值 {old["delta"]:+.3f}，原门槛{_status(old)}。旧门槛单列供历史比较。', "",
                  "## 分项得分", "", "|项目|搁浅 E|搁浅 G|普通朋友 E|普通朋友 G|平均变化|",
                  "|---|---:|---:|---:|---:|---:|"])
    fields = [(r,k) for r in report["songs"] for k in ("E","G")]
    for key,title in CATEGORIES.items():
        lines.append("|"+title+"|"+"|".join(f'{r[k]["points"][key]:.3f}' for r,k in fields)+
                     f'|{d["contributions"][key]:+.3f}|')
    for r in report["songs"]:
        a,b = r["E"],r["G"]
        counts = a["counts"]
        boundary = "轻声候选" if a["boundary"] == "light" else "C5"
        lines.extend(["",f'## 《{r["title"]}》风险复核', "",
                      f'参考共 {counts["not_hit_pct"]} 个有声帧，{counts["high_not_hit_pct"]} 个 C5 以上帧，'
                      f'{counts["soft_loss_db"]} 个弱唱帧，{counts["transition_not_hit_pct"]} 个{boundary}边缘帧，'
                      f'{counts["edge_excess_db"]} 个稳态采样。字头 {counts["timing_ms"]} 处，'
                      f'其中快速字头 {counts["rapid_ms"]} 处。', "",
                      "|指标|E|G|变化|", "|---|---:|---:|---:|"])
        def values(x):
            o = x["legacy"]["onsets"]
            e = x["errors"]
            return {"偏弱字头数":o["weak"],"偏强字头数":o["strong"],"元音丢失数":o["lost"],
                    "重心缺测数":o["untimed"],"字头时差 ms":e["timing_ms"],"快速字头时差 ms":e["rapid_ms"],
                    "弱唱超额衰减 dB":e["soft_loss_db"],"异常跳变 P95 dB":e["jumps_p95_db"],
                    "音高命中 %":100-e["not_hit_pct"],"C5 以上命中 %":100-e["high_not_hit_pct"],
                    "边缘命中 %":100-e["transition_not_hit_pct"],"周期误差":e["period_mae"],
                    "中高频相对能量 P90 dB":x["spectral"]["edge_p90_db"],
                    "非谐波相对能量 P90 dB":x["spectral"]["residue_p90_db"],
                    **{name+"声身 dB":g["body_db"] for name,g in
                       zip(("低音区","中音区","高音区"),x["legacy"]["registers"],strict=True)}}
        x,y = values(a),values(b)
        for key,u in x.items():
            v = y[key]
            if u is None or v is None:
                lines.append(f"|{key}|缺测|缺测|无法比较|")
            elif isinstance(u,int):
                lines.append(f"|{key}|{u}|{v}|{v-u:+d}|")
            else:
                lines.append(f"|{key}|{u:.4f}|{v:.4f}|{v-u:+.4f}|")
    lines.extend(["", "详见[预先冻结的标准](评分标准.md)、[选轮对照](选轮.md)与[逐字头数据](整曲评分.json)。",
                  "数值为工程代理指标，判定均按舍入前的数值计算。", ""])
    return "\n".join(lines)


def full_report(saved):
    selected = saved["mixed"]
    songs = [_song(i,saved) for i in (0,1)]
    report = dict(songs=songs, selected=selected, selection_sha256=digest(BASE/"选轮.json"),
                  report_code_sha256=digest(Path(__file__)), stamp=saved["stamp"],
                  **aggregate(songs,selected["check"]))
    text = full_text(report)
    src.write(BASE/"整曲评分.json",report)
    (BASE/"整曲评分.md").write_text(text,encoding="utf-8")
    print(report["check"],flush=True)
    return report
