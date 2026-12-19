"""Incremental CPU audit of original pre-mix 07 dry stems.

Run python -m training.score_arms07 while arms arrive, then add
--complete --recheck for a fresh, mandatory two-song verification.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import parselmouth
import scipy
import soxr

from training import scores07 as score
from training import sources07 as source

RULE_DIGEST = "b561fda7dfca128c3e29d542823df116dd011191c009a8d3a3380e96f46022ad"
NAMES = ("浪漫血液", "黑色幽默")
LABELS = dict(E="E 基准", F="F 重训候选", onset="关闭末端字头保护", lift="关闭弱唱补偿",
              guide="关闭导唱增强", integrity="关闭导唱完整性检查", repair="关闭局部音高修复",
              retrieval="关闭字头检索保护", unvoiced="关闭无声帧检索降权",
              ceiling="关闭高频上限", noise="关闭起音随机性控制", timing="关闭内容时序修正",
              spikes="关闭尖峰抑制", gaps="关闭谐波间降噪", source_attack="关闭声源起音衰减",
              antialias="关闭末端抗混叠", motion="改用相邻有声帧差分", dereverb="绕过去混响",
              fades="关闭清浊边界淡变",smooth="关闭音域自适应平滑",stable="取消稳态邻帧门控",
              clean="撤去周期增强与残噪抑制",rest="关闭间隙静音门",follow="关闭导唱响度跟随",
              cue="单关嘶声与清浊检索回退",boundary="单关字头边界检索回退")
GATES = dict(eligible="参考覆盖或输出有效性", score="单曲总分", off_pitch="偏音", not_hit_pct="未命中",
             miss_pct="未检出", period_mae="周期性", level_db="辅音强弱", timing_ms="辅音重心",
             attack_db="双向突起", attack_p90_db="突起 P90", phrase_db="乐句电平",
             lost="元音丢失", untimed="重心不可测", weak="辅音偏弱", strong="辅音偏强",
             quiet="间隙残留", song_0=NAMES[0], song_1=NAMES[1], net_gain="平均增益不足", breadth="收益集中")


def _validate(flag, message):
    if not flag:
        raise ValueError(message)


def _fingerprint(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


def _engine():
    rules = source.digest(score.RULES)
    _validate(rules == RULE_DIGEST, "评分规则与冻结版本不一致")
    return dict(rules=rules, scores=source.digest(Path(score.__file__)),
                p0=source.digest(Path(score.p0.__file__)), numpy=np.__version__,
                scipy=scipy.__version__, praat=parselmouth.__version__, soxr=soxr.__version__)


def _inputs(i):
    path = source.BASE/str(i)/"source.json"
    key = source.digest(path)
    x, row = source.load(i)
    n = row["n"]
    s, back, plan = row["sep"], row["back"], row["plan"]
    _validate(key == source.digest(path) and source.HASHES[i] == row["source"] == s["source"]
              and s["start_frame"] == 0 and s["context_frames"] == [0, n]
              and len(source.audio.decode(source.SONGS[i], 0, None)) == n
              and all(x[k].shape == (n, 2) for k in ("guide", "lead", "song", "band")),
              NAMES[i]+" 原曲或全曲时标不一致")
    _validate(plan["voice_semitones"] == plan["rvc_semitones"] == plan["backing_semitones"] == 7
              and plan["vocal_post_semitones"] == 0 and back["semitones"] == 7
              and back["mode"] == "parts" and not back["fallbacks"] and back["analysis_passes"] == 1,
              NAMES[i]+" 升调或 J 伴奏处理不符")
    return x, row, key


def _verify(folder, arm, row, key, base):
    meta = folder/(arm+".json")
    meta_sha = source.digest(meta)
    info = source.read(meta)
    alias = info.get("identity")
    _validate(alias is None or (alias == "E" and arm not in ("E", "F")), f"{arm} 基准别名无效")
    audio = folder/((alias or arm)+".npy")
    _validate(info["input"] == key and info["frames"] == row["n"] and
              info["seed"] == 2026 and info["device"] in ("cpu", "cuda")
              and all(info["plan"][k] == row["plan"][k] for k in (
                  "rvc_semitones", "voice_semitones", "vocal_post_semitones", "backing_semitones")),
              f"{arm} 来源、种子、音高或帧数不符")
    if base is not None:
        _validate(info["device"] == base["evidence"]["device"], f"{arm} 与基准的推理设备不一致")
    _validate(meta_sha == source.digest(meta) and info["sha256"] == source.digest(audio),
              f"{arm} 文件已变化")
    if alias:
        _validate(info["pcm"] == base["evidence"]["pcm"] and
                  info["sha256"] == base["evidence"]["audio"], f"{arm} 和 E 不相同")
    evidence = dict(input=key, meta=meta_sha, audio=info["sha256"], pcm=info["pcm"],
                    device=info["device"], seed=info["seed"], identity=alias)
    return evidence, audio


def _song(i, previous, required):
    folder = source.BASE/str(i)
    dry = folder/"dry"
    result = dict(title=NAMES[i], arms={}, missing=list(required))
    if not (folder/"source.json").is_file() or not (dry/"E.json").is_file():
        return result
    x, row, key = _inputs(i)
    found = {p.stem for p in dry.glob("*.json") if re.fullmatch(r"[A-Za-z0-9_+-]+", p.stem)}
    result.update(missing=[k for k in required if k not in found], input=key,
                  source=row["source"], samples=row["n"], files=row["files"])
    ref = None
    arms = result["arms"]
    order = [k for k in required if k in found]+sorted(found-set(required))
    for arm in order:
        evidence, path = _verify(dry, arm, row, key, arms.get("E"))
        old = previous.get(arm, {})
        if evidence["identity"] == "E":
            metrics = arms["E"]["metrics"]
            disposition = "identity"
        elif (old.get("evidence") == evidence and "metrics" in old
              and _fingerprint(old["metrics"]) == old.get("checksum")):
            metrics = old["metrics"]
            disposition = "cached"
        else:
            if ref is None:
                # Even the no-dereverb or no-enhance arm uses this common reference.
                ref = score.prepare(x["guide"], x["hz"], steps=7)
            y = np.load(path, mmap_mode="r", allow_pickle=False)
            _validate(y.shape == (row["n"],) and y.dtype == np.float32 and
                      sha256(np.ascontiguousarray(y)).hexdigest() == evidence["pcm"],
                      f"{arm} PCM 或时间轴不符")
            metrics = score.evaluate_prepared(ref, y)
            disposition = "measured"
        _validate(metrics["dry_sha256"] == evidence["pcm"] and
                  metrics["reference"]["rules_sha256"] == RULE_DIGEST, f"{arm} 评分记录不符")
        item = arms[arm] = dict(evidence=evidence, metrics=metrics, checksum=_fingerprint(metrics))
        if arm != "E":
            item["pair"] = score.compare(arms["E"]["metrics"], metrics)
        print(NAMES[i], arm, disposition, round(metrics["score"], 4), flush=True)
    return result


def run(*, recheck=False, complete=False):
    from training.ablate07 import ARMS
    base = source.BASE
    path = base/"配对评分.json"
    _validate((base/"基准.json").is_file(), "还没有冻结基准")
    source.freeze()  # checks the actual E weights, index, source recordings and production code
    engine = _engine()
    old = source.read(path) if not recheck and path.is_file() else {}
    previous = old.get("songs", {}) if old.get("engine") == engine else {}
    required = list(dict.fromkeys(("E", "F", *ARMS)))
    songs = {str(i):_song(i, previous.get(str(i), {}).get("arms", {}), required) for i in (0, 1)}
    missing = [k+" / "+", ".join(v["missing"]) for k, v in songs.items() if v["missing"]]
    if complete and missing:
        raise ValueError("对照尚未齐全 "+" | ".join(missing))
    a, b = (s["arms"] for s in songs.values())
    both = {k:score.aggregate([a[k]["pair"], b[k]["pair"]]) for k in a if k in b and k != "E"}
    report = dict(complete=not missing, engine=engine, baseline=source.digest(base/"基准.json"),
                  songs=songs, overall=both)
    text = markdown(report)
    source.write(path, report)
    tmp = base/"消融与候选验收.tmp"
    tmp.write_text(text, "utf8")
    tmp.replace(base/"消融与候选验收.md")
    return report


def _value(x, signed=False):
    return "—" if x is None else format(x, "+.3f" if signed else ".3f")


def _why(key):
    if key in GATES:
        return GATES[key]
    if key.startswith("segments_"):
        return str(20*int(key.split("_")[1]))+" 秒起音高"
    if key.startswith("registers_"):
        _, i, field = key.split("_")
        return "低中高"[int(i)]+"区"+("能量比" if field == "body" else "音高")
    return key


def _label(key):
    return LABELS.get(key, key)


def markdown(row):
    songs = list(row["songs"].values())
    results = row["overall"]
    lines = ["# 架构 07 · 两首整曲升 7 半音的干声验收", ""]
    if "F" in results:
        f = results["F"]
        result = "通过双曲干声门槛，还需单独验收混音和听感。" if f["passed"] else "未通过双曲干声门槛，保留 E。"
        lines += [f"F {result}同条件下，E 为 {f['baseline']:.3f} 分，"
                  f"F 为 {f['score']:.3f} 分，差值 {f['delta']:+.3f} 分。", ""]
    else:
        lines += ["两首歌的 F 候选尚未齐全，暂不判断是否晋级。", ""]
    if not row["complete"]:
        lines += [f"- {d['title']} 待评分项 {', '.join(d['missing'])}" for d in songs if d["missing"]]+[""]
    lines += ["依据[冻结的评分标准](评分标准.md)。两首歌各占一半，差值为实验条件减 E。"
              "正值表示代理分上升。对照只在同一首歌同一设备内配对。"
              "比较基准固定使用去混响导唱及同一条原调 RMVPE 轨迹。"
              "分数无法证明音色相似度、可懂度或主观喜好。", "",
              "## 逐项对照", "",
              "| 条件 | 浪漫血液得分变化 | 黑色幽默得分变化 | 等权变化 | 双曲干声结果或未达项 |",
              "| --- | ---: | ---: | ---: | --- |"]
    order = list(dict.fromkeys(k for song in songs for k in song["arms"] if k != "E"))
    for key in order:
        cells = []
        for song in songs:
            item = song["arms"].get(key)
            if item is None:
                cells.append("—")
            elif item["evidence"]["identity"]:
                cells.append("未触发")
            elif item["evidence"]["pcm"] == song["arms"]["E"]["evidence"]["pcm"]:
                cells.append("完全相同")
            else:
                cells.append(_value(item["pair"]["delta"], True))
        pair = results.get(key)
        why = "待齐全"
        if pair:
            why = "通过" if pair["passed"] else "、".join(map(_why, pair["reasons"]))
        change = _value(pair["delta"], True) if pair else "—"
        lines.append(f"| {_label(key)} | {cells[0]} | {cells[1]} | {change} | {why} |")
    lines += ["", "“未触发”表示该曲此开关没有改变上游信号，直接复用 E 的校验结果。"
              "“完全相同”表示独立计算后逐样本相同。两种情况均按零分差进入均值。"
              "消融只检验单项开关的净影响。不同开关之间可能相互影响，分差不能相加。", ""]
    for d in songs:
        if not d["arms"]:
            continue
        base = d["arms"]["E"]["metrics"]
        info = base["reference"]
        lines += ["## "+d["title"], "",
                  f"共 {d['samples']:,} 个采样点，时长 {d['samples']/score.SR:.3f} 秒。"
                  f"参考有声 {info['active_frames']:,} 帧，周期性可比 {info['periodic_frames']:,} 帧，"
                  f"固定字头 {base['onsets']['anchors']} 处，其中 {base['onsets']['eligible']} 处可评强度和时序。", "",
                  "| 条件 | 总分 | 命中 % | 漏检帧 | 偏音帧 | 周期误差 | 辅音 dB | 重心 ms | 双向突起 dB | 过强 P90 dB | 乐句 dB | 单曲未达项 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for k, item in d["arms"].items():
            p = item["metrics"]
            m = p["pitch"]
            values = " | ".join(_value(p["errors"][x]) for x in (
                "period_mae", "level_db", "timing_ms", "attack_db", "attack_p90_db", "phrase_db"))
            why = "、".join(map(_why, item["pair"]["reasons"])) if k != "E" else "基准"
            lines.append(f"| {_label(k)} | {p['score']:.3f} | {m['hit_pct']:.3f} | {m['missed']} | "
                         f"{m['off']} | {values} | {why or '无'} |")
        lines.append("")
    lines += ["## 复核", "", "[逐项数据与文件摘要](配对评分.json)包含相对强度偏弱、偏强、漏失、分段和音区指标。"
              "所有数据齐全时可用以下命令跳过旧分数，从原始干声重新计算。"
              "若已精简中间波形，需要恢复原记录对应的浮点干声才能逐项复算。", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -B -m training.score_arms07 --complete --recheck",
              "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true", help="强制 E、F 和全部已定义消融项齐全")
    parser.add_argument("--recheck", action="store_true", help="逐一重新评分，不读取上次分数")
    args = parser.parse_args()
    report = run(complete=args.complete, recheck=args.recheck)
    print("完整", report["complete"], "F", report["overall"].get("F"))
