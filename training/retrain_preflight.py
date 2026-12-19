"""CPU-only, immutable audit of the 2026-12-18 singing candidates. Run as a module."""
from __future__ import annotations

import json
import hashlib
import os
from contextlib import ExitStack

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")

from assets import ROOT
from training.expand_high import _feature, _inside, _normalized, read
from training.solo_dataset import MATERIALS, OUTPUT, RECORDS, _check_row, _corpus, _sources

HOME = MATERIALS / "持续寻声"
DEST = RECORDS / "重训预审"
BASE = OUTPUT / "特征"
# These bind the executable checker, existing NPZ hashes and manually reviewed cut lists.
PINS = {
    HOME / "复核.py": "7728af565d3c7ffdefbffd333e898e3fdff895668debaca84b063e583e4cf7dc",
    HOME / "旧源新段/试听清单.json": "73060111a5ed59da06cb356be85f112d3d41094aed1edf17fbda5ad61c06172d",
    HOME / "首轮精选/试听清单.json": "49beb914101853c06653e9fbd2848e9ba13df6c54ab5001b951c14a081f0c4be",
    HOME / "第二轮精选/试听清单.json": "7386813649e52431fa0ebf9e02f30d160647dc18f40588e441842e87c5ca923d",
    HOME / "第二轮待核/试听清单.json": "fa219d367c586faba1c0b71387cb5051a94647595e268b129257c8b3219d17ac",
    OUTPUT / "筛查记录.json": "fc65d09e2059fd72c58baefcdd853664f1853d0321a5cd25d4fbb80d39ec52ea",
    BASE / "plan.json": "a2fd267f939a7dc7b58d8e54a1cc1fd22c6e2dad866cf9c48e14c18cb28002e3",
    BASE / "audit.json": "275f785fc9ff71382f6cd4b0315c7d6d91b5bc305c86e6755389d836665e2cb4",
    RECORDS / "纯净微调/逐段复核.json": "1c3f62358b4434941d5801cd254aa9a12be3ea3778280c403a1c60097659b1c5",
    RECORDS / "独唱筛选/特征复核.json": "e372d2904057d55a55b5cb97cd7d4ddce0d29ce77f6fadf1dd17628d7b984d61",
}
FIRST = "优先复听"
ALT = "另录版单测"
CHECK = "复核侧声"
TAIL = "收尾参考"
PREVIOUS = "首批原片"
SECOND = "第二轮精选"
PENDING = "第二轮待核"
OTHER = "第二轮第三方混音与现场"


def pinned_bytes(path):
    data = _inside(ROOT, path.relative_to(ROOT)).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path]:
        raise ValueError("快照输入变化，请另建批次 " + str(path))
    return data


def verifier():
    # Compile exactly the checked bytes, even when a concurrent collector replaces the file.
    path = HOME / "复核.py"
    scope = {"__file__": str(path), "__name__": "_candidate_checker"}
    exec(compile(pinned_bytes(path), str(path), "exec"), scope)
    return scope["once"]


def snapshot():
    items, names = [], set()
    for path in PINS:
        raw = pinned_bytes(path)
        if path.name != "试听清单.json":
            continue
        batch = path.parent.name if path.parent.name in (SECOND, PENDING) else PREVIOUS
        for q in json.loads(raw):
            wav = _inside(MATERIALS, q["file"])
            if wav.parent != path.parent or wav.suffix.lower() != ".wav" or wav.name in names:
                raise ValueError("原片与试听清单不一一对应 " + q["file"])
            names.add(wav.name)
            items.append(dict(q, batch=batch))
    return items


def check_base(sources):
    plan, audit = _corpus(BASE)
    index = read(OUTPUT / "筛查记录.json")["report"]
    hashes = index["feature_sha256"]
    if (plan != read(MATERIALS / "独唱增补.json") or len(hashes) != 153
            or set(hashes) != {p.name for p in (BASE / "train").glob("*.npz")}):
        raise ValueError("独唱增补基线已变化")
    bank, lengths = {}, []
    for src, row in zip(plan, audit, strict=True):
        _check_row(src, row, sources)
        for frag in row["fragments"]:
            path, sha, pcm = _feature(BASE, frag)
            if hashes.get(path.name) != sha or path.name in bank:
                raise ValueError("基线特征重复或校验失败 " + path.name)
            bank[path.name] = pcm
            lengths.append(round(frag["end"] - frag["start"], 2))
    original = read(RECORDS / "纯净微调/逐段复核.json")
    added = read(RECORDS / "独唱筛选/特征复核.json")
    expected = dict(original["feature_sha256"])
    expected.update({"solo_" + f["clip"]: f["sha256"] for f in added})
    if bank.keys() != hashes.keys() or expected != hashes or len(set(hashes.values())) != len(hashes):
        raise ValueError("基线与历史双测记录不匹配")
    old = original["summary"]
    stats = {key: index["merged"]["全部"][key] for key in ("clips", "seconds", "voiced_s")}
    for key in ("c5", "e5"):
        stats[key] = round(old["simultaneous_" + key] + sum(f[key] for f in added), 2)
    stats.update(shortest_s=min(lengths), below_2s=sum(s < 2 for s in lengths))
    return bank, stats


def check_window(q, baseline, prior):
    """Use absolute source time, including offsets of cuts, with half-open intervals."""
    a, b = q["offset_s"], q["source_end_s"]
    seconds = round(b - a, 2)
    if (not 0 <= a < b or not 1.2 <= seconds <= 4.3 or abs(b-a-seconds) > 1e-6
            or q["regions"] != [[0, seconds]]):
        raise ValueError("原片时长或切点无效 " + q["file"])
    overlaps = [round(min(b, y) - max(a, x), 4) for x, y in prior if a < y and b > x]
    if overlaps:
        raise ValueError(f"原音时段重叠 {overlaps} 秒 {q['file']}")
    return dict(seconds=seconds, below_2s=seconds < 2, same_source_base=len(baseline),
                same_source_candidates=len(prior)-len(baseline), overlap_s=0,
                touches=sum(a == y or b == x for x, y in prior))


def group(q, window, metrics):
    if q.get("batch") == PENDING:
        return PENDING
    if q.get("batch") == SECOND:
        if q["bvid"] == "BV1CN4y1u7Ub":
            return FIRST
        if metrics["side_db"] > -13:
            return CHECK
        return OTHER
    if window["below_2s"]:
        return TAIL
    if "第三方" in q.get("origin", ""):
        return ALT
    if metrics["side_db"] > -13:
        return CHECK
    return FIRST


def totals(rows):
    out = dict(clips=len(rows))
    for key in ("seconds", "voiced_s", "c5", "e5", "f5"):
        out[key] = round(sum(row[key] for row in rows), 2)
    for key in ("c5_run", "e5_run", "f5_run"):
        out[key] = max((row[key] for row in rows), default=0)
    return out


def audit():
    items = snapshot()
    verify = verifier()
    sources = _sources()
    sources.page_hashes = {}
    bank, base = check_base(sources)
    baseline = {k: list(v) for k, v in sources.intervals.items()}
    rows = []
    for q in items:
        raw = q["source_sha256"]
        window = check_window(q, baseline.get(raw, []), sources.intervals[raw])
        # Verify source + stem + faded stereo PCM, reject holdouts and hash collisions,
        # remeasure quality and run 8 kHz cross-correlation against all previous clips.
        metrics, norm, match = verify(q, bank, sources)
        if (metrics["seconds"] != window["seconds"] or norm["reject"] or metrics["reject"]
                or any(abs(norm[k] - value) > .005 for k, value in q["normalized_check"].items()
                       if k in ("c5", "e5", "f5", "c5_run", "e5_run", "f5_run"))
                or match["compared"] != len(rows) + base["clips"]):
            raise ValueError("质量或排重记录异常 " + q["file"])
        row = {k: q[k] for k in ("file", "sha256", "title", "bvid", "url", "source_sha256",
                                  "stem_file", "stem_sha256", "offset_s", "source_end_s", "review", "status")}
        row.update(window, batch=q["batch"], group=group(q, window, metrics), voiced_s=metrics["voiced_s"],
                   high_reference=norm["speaker"] < .435,
                   raw_metrics=metrics, normalized=norm, near_copy=match,
                   origin=q.get("origin", "官方翻唱·旧源新段"))
        row.update({k: norm[k] for k in ("c5", "e5", "f5", "c5_run", "e5_run", "f5_run")})
        rows.append(row)
    if snapshot() != items:
        raise ValueError("预审期间输入变化")
    groups = {name: totals([r for r in rows if r["group"] == name])
              for name in (FIRST, ALT, CHECK, TAIL, OTHER, PENDING)}
    batches = {name: totals([r for r in rows if r["batch"] == name])
               for name in (PREVIOUS, SECOND, PENDING)}
    counts = dict(test_titles=sorted(sources.test_titles), test_ids=sorted(sources.test_ids),
                  test_hashes=sorted(sources.test_hashes), overlap_s=sum(r["overlap_s"] for r in rows),
                  same_source_base=sum(bool(r["same_source_base"]) for r in rows),
                  comparisons=sum(r["near_copy"]["compared"] for r in rows),
                  max_peak=max(r["near_copy"]["peak"] for r in rows),
                  short_under_2s=sum(r["below_2s"] for r in rows),
                  duplicate_sha=len(items) + len(read(BASE / "plan.json")) - len(sources.clips),
                  near_duplicates=sum(r["near_copy"]["peak"] >= .95 for r in rows),
                  test_intersection=sum(_normalized(q["title"]) in sources.test_titles
                                        or q["bvid"] in sources.test_ids
                                        or bool({q["sha256"], q["source_sha256"]} & sources.test_hashes)
                                        for q in items),
                  quality_rejected=sum(bool(r["normalized"]["reject"] or r["raw_metrics"]["reject"])
                                       for r in rows))
    return dict(status="独立预审，原片未提取训练特征，未并入主集。待核组只做技术复核，不计入候选。",
                inputs={p.relative_to(ROOT).as_posix(): h for p, h in PINS.items()},
                base=base, candidates=totals([r for r in rows if r["batch"] != PENDING]),
                measured=totals(rows), batches=batches, groups=groups, checks=counts, clips=rows)


def markdown(data):
    total, checks = data["candidates"], data["checks"]
    batches = data["batches"]
    rows = [("原独唱增补", data["base"]), (PREVIOUS, batches[PREVIOUS]), (SECOND, batches[SECOND]),
            ("候选合计", total), ("另列待核，不计入合计", batches[PENDING]),
            ("候选中的优先复听组", data["groups"][FIRST])]
    table = "\n".join(f"| {name} | {v['clips']} | {v['seconds']:.2f} | {v['voiced_s']:.2f} | "
                      f"{v['c5']:.2f} | {v['e5']:.2f} |" for name, v in rows)
    return f"""# 第二轮重训候选预审 · 2026-12-18

建议先复听《正しくなれない》7 段和《swim》3 段，两组均来自官方投稿，侧声和普通声纹均通过筛选。若这 10 段复听通过并完成特征提取，可从 153 段增至 163 段，共 483.73 秒。现有训练集、索引和模型保持原样。候选记录未核实训练及再利用授权。

| 范围 | 段数 | 总秒数 | 有声秒数 | 双测 C5+ 秒 | 双测 E5+ 秒 |
|---|---:|---:|---:|---:|---:|
{table}

各档包含更高音。基线沿用哈希匹配的特征复核结果，候选按训练流程模拟 40 kHz 波形，用 RMVPE 与自相关复测。新增 F5+ 共 {total['f5']:.2f} 秒，E5+ 最长连续 {total['e5_run']:.2f} 秒，只能补充短高音。

## 建议如何使用

1. 先用相同起点和训练参数，对比原 153 段和上述 163 段。保持检索设置一致，在同一批歌上升 5 个半音盲听，关注起音、换声和咬字。
2. 《潜在表明》另录版、第三方混音和现场录音建议分组再试。《僕は…》两段侧声距筛选线仅 0.1 和 0.3 dB。《雑踏、僕らの街》只有 1.67 秒且弱周期比例偏高。首批两条旧源新段保留原建议，详见[首批预审](候选预审.md)。
3. 待核 4 段单独保留。《シャルル》《青春コンプレックス》独唱者未核实，《ホワイトノイズ》原混音双声道相同，侧声不能作为充分证据。《迷星叫》待核长元音缺乏咬字证据。

## 核查范围

按固定的四份清单检查 {data['measured']['clips']} 段独立 WAV，含 4 段待核。逐一核对原音、分轨、分集、切点和波形。{checks['same_source_base']} 段来自已有录音，同源重叠 {checks['overlap_s']} 秒。与原库和本批其他片段共做 {checks['comparisons']} 次波形比较，相关峰最高 {checks['max_peak']:.5f}，近重复阈值 0.95。按曲名、视频编号及音频哈希核对保留曲和对照曲，交集 {checks['test_intersection']} 段。该方法无法排除所有重混和同音叠录。

[逐段清单与原始听评](候选预审-第二轮.json) · [来源说明](../../训练素材/持续寻声/寻声记录.md)
"""


def publish(folder, data):
    files = {"候选预审-第二轮.json": json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
             "候选预审-第二轮.md": markdown(data)}
    folder.mkdir(exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("预审目录重定向")
    with ExitStack() as cleanup:
        for name, content in files.items():
            path = folder / name
            if path.is_symlink():
                raise ValueError("报告路径重定向")
            if path.exists() and path.read_bytes() == content.encode("utf8"):
                continue
            with path.open("xb") as fp:
                cleanup.callback(path.unlink)
                fp.write(content.encode("utf8"))
        cleanup.pop_all()


if __name__ == "__main__":
    result = audit()
    publish(DEST, result)
    print(json.dumps(result["candidates"], ensure_ascii=False))
