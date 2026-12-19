"""Freeze only the mixed arm using the original measurements, gates and tie breaks."""
import sys
from pathlib import Path
from assets import digest
from training import eval11 as ev
from training.eval11 import _read, _spec, _file, require, rank, q, EPOCHS, BASE, SEAL, read

def selection(stamp):
    baseline = _read(_spec("E",20),stamp)
    result = dict(stamp=stamp, E=dict(**baseline["model"],summary=baseline["summary"]),
                  reports={"E":digest(_file("E",20))}, candidates={})
    seen = {baseline["model"]["sha256"]}
    for group in ("mixed",):
        candidates = []
        for epoch in EPOCHS:
            spec = _spec(group,epoch)
            require(spec["sha256"] not in seen, "检查点重复")
            seen.add(spec["sha256"])
            row = _read(spec,stamp)
            for a,b in zip(baseline["clips"],row["clips"],strict=True):
                require(all(a[k]==b[k] for k in ("id","source_sha256","sha256","shift")), "留出不配对")
                q.comparable(a,b)
            result["reports"][f"{group}-{epoch}"] = digest(_file(group,epoch))
            candidates.append(dict(**spec,summary=row["summary"],
                                   check=q.hold_check(baseline["summary"],row["summary"])))
        result["candidates"][group] = candidates
        result[group] = rank(candidates)
    result.update(scope="mixed_only",selector_sha256=digest(Path(__file__)))
    return result


def select():
    r=selection(ev.inputs()[1])
    ev.write(SEAL,r,freeze=True)
    c=r["mixed"]
    lines=["# G 版混合组选轮","",
           f'选中第 {c["epoch"]} 轮，{c["steps"]} 步。仅按四段真人留出录音的原调及 +7 结果选轮。'
           "纯真人训练暂停，未参加这次对比。整曲未参与选轮。","",
           "|版本|得分|音高命中率|声身偏差 dB|偏弱 / 偏强 / 丢失|保护门槛|",
           "|---|---:|---:|---:|---:|---|"]
    for row in [r["E"],*r["candidates"]["mixed"]]:
        s=row["summary"]
        o=s["onsets"]
        tag="E 基准" if row["group"]=="E" else f'G 第 {row["epoch"]} 轮'
        state="基准" if row["group"]=="E" else ("通过" if row["check"]["passed"] else "未通过")
        lines.append(f'|{tag}|{s["score"]:.3f}|{100.-s["errors"]["not_hit_pct"]:.2f}%|'
                     f'{s["errors"]["body_mae_db"]:.3f}|{o["weak"]} / {o["strong"]} / {o["lost"]}|{state}|')
    lines+=["","留出共 10.66 秒，来自两份录音。两种调合计 28 个字头事件，两个调共享同一批片段。"
            "原调结果中的音色包络、声身和轻声保持也参与综合评分。详见[冻结规则](评分标准.md)。",""]
    (BASE/"选轮.md").write_text("\n".join(lines),encoding="utf8")
    print("混合组",c["epoch"],c["summary"]["score"],c["check"])


def full():
    from training.report11 import full_report
    saved=read(SEAL)
    require(saved==selection(ev.inputs()[1]),"混合组选轮出现变化")
    return full_report(saved)


if __name__=="__main__":
    {"select":select,"full":full}[sys.argv[1]]()
