"""Rebuild the local provenance index without decoding audio or loading any model."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "训练记录" / "新训163"
FEATURES = TRAIN / "特征"
MEDIA = ROOT / "训练素材"
SEARCH = MEDIA / "持续寻声"
OUTPUT = MEDIA / "发声分类" / "本地清单.json"
HISTORY = OUTPUT.with_name("历史清单.json")
LEGACY = OUTPUT.with_name("旧源清单.json")
EXCLUDED = OUTPUT.with_name("旧源排除.json")
WINDOWS = OUTPUT.with_name("自动窗口盘点.md")
UNREVIEWED = OUTPUT.with_name("窗口清单.json")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"文件摘要与记录不符，{path}")


def _entry(key, group, path, item, start, end, note, sha):
    _check(path, sha)
    return dict(id=key, group=group, path=path.relative_to(ROOT).as_posix(),
                title=item["title"], song_source=item["url"], start=round(start, 2),
                end=round(end, 2), note=note, duplicate_of="", sha256=sha,
                origin=item.get("origin", "旧源新段"), source_sha256=item.get("source_sha256", item["sha256"]),
                input_file=(MEDIA / item["file"]).relative_to(ROOT).as_posix(),
                input_sha256=item["sha256"])


def _training():
    report = _read(TRAIN / "数据核验.json")
    for name in ("plan", "audit"):
        _check(FEATURES / (name+".json"), report[name+"_sha256"])
    plan = _read(FEATURES / "plan.json")
    audit = _read(FEATURES / "audit.json")
    approved = _read(TRAIN.parent / "精训" / "逐段白名单.json")
    clips = {}
    for item, result in zip(plan, audit, strict=True):
        _check(MEDIA / item["file"], item["sha256"])
        if item["sha256"] != result["sha256"] or item["split"] != "train":
            raise ValueError(f"训练来源错位，{item['file']}")
        for fragment in result["fragments"]:
            if "clip" not in fragment:
                continue
            clip = fragment["clip"]
            if clip in clips:
                raise ValueError(f"重复特征名，{clip}")
            clips[clip] = item, fragment
    hashes = report["feature_sha256"]
    if len(clips) != 163 or clips.keys() != hashes.keys() or set(clips) != {
            p.name for p in (FEATURES / "train").glob("*.npz")}:
        raise ValueError("训练文件与核验清单不一致")
    for number, clip in enumerate(sorted(clips), 1):
        item, fragment = clips[clip]
        meta = item.get("metadata") or approved[clip]
        if clip in approved and approved[clip]["sha256"] != hashes[clip]:
            raise ValueError(f"旧听评对应的特征已改变，{clip}")
        note = "。".join([meta["review"], *meta.get("risk", [])])
        offset = item.get("offset_s", 0)
        yield _entry(f"T{number:03}", "train", FEATURES / "train" / clip, item,
                     offset+fragment["start"], offset+fragment["end"], note, hashes[clip])


def _candidates():
    # The first reel ends with two clips stored separately under 旧源新段.
    manifests = ("首轮精选", "旧源新段", "第二轮精选", "第三轮精选", "第二轮待核", "第三轮待核")
    items = {item["file"]: item for name in manifests
             for item in _read(SEARCH / name / "试听清单.json")}
    for prefix, name, count in (("S1", "高松灯歌声试听-20261218", 16),
                                ("S2", "第二轮精选试听", 19), ("S3", "第三轮精选试听", 12),
                                ("Q2", "第二轮待核试听", 4), ("Q3", None, 1)):
        if name:
            timeline = _read(SEARCH / (name+".json"))["timeline"]
        else:
            # The third round has a single pending clip and no combined reel.
            item, = _read(SEARCH / "第三轮待核" / "试听清单.json")
            timeline = [dict(number=1, file=Path(item["file"]).relative_to("持续寻声").as_posix(),
                             sha256=item["sha256"])]
        if len(timeline) != count:
            raise ValueError(f"历史串听段数不符，{prefix}")
        for i, part in enumerate(timeline, 1):
            path = SEARCH / part["file"]
            item = items.pop(path.relative_to(MEDIA).as_posix())
            if part["number"] != i or item["sha256"] != part["sha256"]:
                raise ValueError(f"历史串听顺序或音频摘要变化，{path}")
            group = "selected" if prefix.startswith("S") else "pending"
            yield _entry(f"{prefix}{i:02}", group, path, item, item["offset_s"],
                         item["source_end_s"], item["review"], item["sha256"])
    if items:
        raise ValueError("试听清单中有未编号的片段")


def _duplicates(rows):
    """Compare half-open source intervals. Adjacent phrases may touch."""
    for first, second in combinations(rows, 2):
        if first["source_sha256"] != second["source_sha256"] and not (
                first["song_source"] and first["song_source"] == second["song_source"]):
            continue
        if first["end"] <= second["start"] or second["end"] <= first["start"]:
            continue
        if (first["group"] != "train" or second["group"] == "train" or
                any(first[key] != second[key] for key in ("start", "end", "source_sha256", "input_sha256"))):
            raise ValueError(f"待核对的同源重叠，{first['id']} / {second['id']}")
        second["duplicate_of"] = first["id"]


def build():
    rows = [*_training(), *_candidates()]
    _duplicates(rows)
    return rows


def history(rows):
    """Keep previously excluded real-vocal WAVs isolated, with the screening evidence."""
    trained = {r["input_file"] for r in rows if r["group"] == "train"}
    review = _read(TRAIN.parent / "纯净微调" / "逐段复核.json")["fragments"]
    rejected = {v["source"]: v for v in review.values() if not v["selected"]}
    history_rows = []
    for folder, run in (("高音真人", "高音增补"), ("新声真人", "新声联合")):
        reserves = {v["file"]: v for v in _read(TRAIN.parent / run / "备用.json")}
        for original in _read(MEDIA / folder / "精选.json"):
            name = folder+"/"+original["file"]
            path = MEDIA / name
            if path.relative_to(ROOT).as_posix() in trained:
                continue
            item = dict(original, file=name)
            if name in reserves:
                prior = reserves[name]
                if prior["sha256"] != item["sha256"]:
                    raise ValueError(f"备用记录与原片不符，{name}")
                report, reasons = run+"备用", prior["reason"]
            else:
                prior = rejected[name]
                if prior["original_s"] != [item["offset_s"], item["source_end_s"]]:
                    raise ValueError(f"历史记录切点不符，{name}")
                report, reasons = "纯净微调未入选", prior["reasons"]
            meta = item["metadata"]
            note = "。".join(["隔离待核", report+"，"+"、".join(reasons), meta["review"], *meta["risk"]])
            row = _entry(f"H{len(history_rows)+1:03}", "pending", path, item,
                         item["offset_s"], item["source_end_s"], note, item["sha256"])
            history_rows.append(dict(row, prior_screen=report, prior_reasons=reasons))
    if len(history_rows) != 59:
        raise ValueError("历史候选数量不符")
    _duplicates([*rows, *history_rows])
    return history_rows


def _wave_digest(dest, samples, check):
    """Preserve float samples and do not replace files during a rebuild."""
    from scipy.io import wavfile

    buffer = BytesIO()
    wavfile.write(buffer, 44100, samples)
    if not check and not dest.exists():
        with dest.open("xb") as out:
            out.write(buffer.getbuffer())
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def legacy(rows, check=False):
    """Decode the original vocal stem once per file, then cut at source time."""
    from cover import audio

    plan = _read(TRAIN.parent / "新声联合" / "特征" / "plan.json")
    sources = {p["file"]: p for p in plan}
    review = _read(TRAIN.parent / "纯净微调" / "逐段复核.json")["fragments"]
    clips = sorted((k, v) for k, v in review.items()
                   if not v["selected"] and v["source"].startswith("候选/"))
    if len(clips) != 94:
        raise ValueError("旧源复核清单已变动")
    target = LEGACY.parent / "旧源隔离"
    if not check:
        target.mkdir(parents=True, exist_ok=True)
    saved, excluded = [], []
    current = None
    for i, (clip, v) in enumerate(clips, 1):
        key = f"R{i:03}"
        item = sources[v["source"]]
        src = MEDIA / item["file"]
        if current != src:
            current = src
            wave = None
            try:
                info = _read(src.with_suffix(".json"))
                if (item["origin"] != "真人歌曲分轨" or info["sha256"] != item["sha256"]
                        or info["url"] != item["url"]
                        or not any(tag in info["part"] for tag in ("_vocals", "纯人声"))):
                    raise ValueError("未能核实人声分轨")
                _check(src, item["sha256"])
                wave = audio.decode(src, 0, None)
            except (OSError, ValueError, RuntimeError) as exc:
                unavailable = str(exc)
        start, end = v["original_s"]
        first, last = round(start*audio.SR), round(end*audio.SR)
        if wave is None or not (0 <= first < last <= len(wave)):
            excluded.append(dict(id=key, file=item["file"], title=v["title"], start=start, end=end,
                                 reason=unavailable if wave is None else "超出音轨时长"))
            continue
        if v["original_s"] not in item["regions"] or v["url"] != item["url"]:
            raise ValueError(f"历史切点或分 P 变化，{clip}")
        # No level adjustment, fades, separation or quantization of decoded samples.
        dest = target / (key+".wav")
        sha = _wave_digest(dest, wave[first:last], check)
        note = "隔离待核。纯净微调未入选，"+"、".join(v["reasons"])
        row = _entry(key, "pending", dest, item, start, end, note, sha)
        saved.append(dict(row, prior_clip=clip, prior_screen="纯净微调未入选",
                          prior_reasons=v["reasons"], source_part=info["part"]))
    _duplicates([*rows, *saved])
    return saved, excluded


def _merged(intervals):
    """Union overlapping or adjoining source spans, in centiseconds."""
    groups = []
    for src, start, end in sorted(intervals):
        if groups and groups[-1][0] == src and start <= groups[-1][2]:
            groups[-1][2] = max(groups[-1][2], end)
        else:
            groups.append([src, start, end])
    return groups


def _coverage(intervals):
    groups = _merged(intervals)
    return len(groups), sum(end-start for _, start, end in groups)/100


def _window_data(rows):
    scans = {path: _read(path) for path in sorted((SEARCH / "初筛").glob("*.json"))}
    counts = {label: Counter() for label in ("与精选重叠", "与待核重叠", "均不重叠", "全部")}
    spans, candidates = [], []
    for path, scan in scans.items():
        same = [r for r in rows if r["source_sha256"] == scan["source"] or r["song_source"] == scan["url"]]
        for c in scan["candidates"]:
            matches = {r["id"][0] for r in same if r["start"] < c["end"] and c["start"] < r["end"]}
            if {"S", "Q"} <= matches:
                raise ValueError("存在同时覆盖精选和待核的窗口，需要另列统计")
            if "S" in matches:
                label = "与精选重叠"
            elif "Q" in matches:
                label = "与待核重叠"
            else:
                if matches:
                    raise ValueError("剩余窗口还覆盖其他清单，需要单独核对")
                label = "均不重叠"
                span = (scan["source"], round(c["start"]*100), round(c["end"]*100))
                spans.append(span)
                if not c["reject"]:
                    candidates.append((span, path, scan))
            for row in (counts[label], counts["全部"]):
                row.update(["总数", "有标记" if c["reject"] else "未标记", *set(c["reject"])])
    return scans, counts, spans, candidates


def windows(rows, check=False):
    """Use an existing stem covering each complete union, never splice vocals."""
    import soundfile as sf

    candidates = _window_data(rows)[-1]
    merged = _merged([span for span, _, _ in candidates])
    target = UNREVIEWED.parent / "窗口隔离"
    if not check:
        target.mkdir(parents=True, exist_ok=True)
    labels = {r["source_sha256"]: r["title"] for r in rows if r["id"][0] in "SQ"}
    sources = {scan["source"]: scan["name"] for _, _, scan in candidates}
    result = []
    for source, start, end in sorted(merged, key=lambda v: (sources[v[0]], v[1])):
        key = f"U{len(result)+1:03}"
        group = [(path, scan, a, b) for (src, a, b), path, scan in candidates
                 if src == source and start <= a < b <= end]
        # Prefer the window with more padding on its most exposed side.
        path, scan, _, _ = max(group, key=lambda v: min(start-100*v[1]["start"], 100*v[1]["end"]-end))
        src = SEARCH / "分轨" / (path.stem+".wav")
        _check(src, scan["sha256"])
        info = sf.info(src)
        first, last = start-round(scan["start"]*100), end-round(scan["start"]*100)
        if not (info.samplerate == 44100 and info.channels == 2 and 0 <= first < last <= info.frames/441):
            raise ValueError(f"分轨未完整覆盖原窗口，{src}")
        samples, _ = sf.read(src, start=first*441, stop=last*441, dtype="float32")
        dest = target / (key+".wav")
        sha = _wave_digest(dest, samples, check)
        sep = scan["separation"]
        origin = "既有人声轨" if sep.get("isolated") else "既有分轨 "+(sep.get("model") or sep["recipe"])
        item = dict(file=src.relative_to(MEDIA).as_posix(), title=labels[source], url=scan["url"],
                    origin=origin, sha256=scan["sha256"], source_sha256=source)
        note = "隔离待听。初筛未标拒绝原因，需复听确认独唱者、叠声和分离残留。"
        if "LIVE" in scan["title"]:
            note += "现场版本，留意和声与残响。"
        row = _entry(key, "pending", dest, item, start/100, end/100, note, sha)
        prior = [dict(scan=p.relative_to(ROOT).as_posix(), start=a/100, end=b/100)
                 for p, _, a, b in group]
        result.append(dict(row, prior_windows=prior, origin_start=scan["start"]))
    _duplicates([*rows, *result])
    return result


def window_report(rows):
    scans, counts, spans, candidates = _window_data(rows)
    clean = [span for span, _, _ in candidates]
    active = sum(bool(s["candidates"]) for s in scans.values())
    text = [
        "# 持续寻声自动窗口盘点", "",
        f"[初筛记录](../持续寻声/初筛)共 {len(scans)} 份，{active} 份列出候选，"
        f"{len(scans)-active} 份没有候选。按原音轨 SHA-256 或分 P 链接匹配，以原曲时间为准，"
        "首尾相接不算重叠。对照[本地清单](本地清单.json)中的 47 段精选和 5 段待核，保留历史串听编号。", "",
        "| 范围 | 窗口数 | 有标记 | 未标记 | 多声部风险 | 声纹不足 | 弱周期 |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for label, row in counts.items():
        text.append(f"| {label} | {row['总数']} | {row['有标记']} | {row['未标记']} | "
                    f"{row['多声部风险']} | {row['声纹不足']} | {row['弱周期']} |")
    n, seconds = _coverage(spans)
    m, other = _coverage(clean)
    text += ["", "风险取自原记录的 `reject` 字段，一个窗口可有多个标记。未标记仅表示当时程序未拒绝，"
             "无法确认独唱者、分离纯度或气声质量。", "",
             f"与精选及待核均不重叠的 {len(spans)} 个窗口也未覆盖训练集、历史清单或旧源清单的同源切点。"
             f"同源相同起止合并后剩 {len(set(spans))} 条，再合并交叠与相接时段，共 {n} 个区间、{seconds:.2f} 秒。"
             f"其中未标记的 {len(clean)} 个窗口有 {len(set(clean))} 组不同切点，合并后共 {m} 个区间、{other:.2f} 秒。", "",
             f"[窗口清单](窗口清单.json)单列 {m} 段隔离待听音频，未加入训练。"
             "仅从已有分轨裁切，重复切点优先取两端余量较大的分轨，包含关系保留较长的完整窗口。"
             "不同上传版本可能重复，本表未做波形比对。"]
    return "\n".join(text)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只读核对本地清单")
    parser.add_argument("--legacy", action="store_true", help="同时核对旧源和自动窗口隔离片段")
    args = parser.parse_args()
    rows = build()
    prior = history(rows)
    outputs = [(OUTPUT, rows), (HISTORY, prior)]
    if args.legacy:
        saved, excluded = legacy(rows+prior, args.check)
        selected = windows(rows+prior+saved, args.check)
        outputs.append((UNREVIEWED, selected))
        print(f"自动窗口合并后隔离待听 {len(selected)} 段")
        report = window_report(rows+prior+saved)
        if args.check:
            if WINDOWS.read_text(encoding="utf-8") != report:
                raise ValueError("自动窗口盘点与初筛记录不符")
        else:
            WINDOWS.write_text(report, encoding="utf-8")
        outputs.append((LEGACY, saved))
        if excluded or EXCLUDED.exists():
            outputs.append((EXCLUDED, excluded))
        print(f"旧源隔离 {len(saved)} 段，排除 {len(excluded)} 段")
    for path, items in outputs:
        if path.is_file() and items == _read(path):
            continue
        if args.check:
            raise ValueError(f"清单与原始记录不符，{path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                        encoding="utf-8")
    duplicates = sum(bool(r["duplicate_of"]) for r in rows)
    print(f"{len(rows)} 条记录，{duplicates} 条已入训的精选，去重后 {len(rows)-duplicates} 段")
    print(f"另列历史隔离待核 {len(prior)} 段")


if __name__ == "__main__":
    main()
