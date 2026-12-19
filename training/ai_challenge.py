"""CPU-only audit of archived synthetic clips. Writes one diagnostic JSON, no audio or model."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import correlate, find_peaks, resample_poly


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "训练记录"
OUT = RECORDS / "架构06-咬字与声源/AI候选诊断.json"
TRIAL = RECORDS / "架构05-声源与乐句/八首对照/site/manifest.json"
ARCHIVES = ("净选", "扩充", "新声联合", "精训", "联合", "进阶", "高音增补")
RECEIPT = "84bca25104537826a7326c740d1012eb4a37f9e8ac9c2e40c1759b91d96d5870"
AI_PCM_SET = "e587d46f2999fd3db3dceb3fcabc2e349229add049d735d133b857643951b5ee"
C5 = 440 * 2**(3/12)
AXES = ("onsets_per_s", "c5_voiced_pct", "voiced_range_db", "aperiodic_p90")


def digest(p):
    with p.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text("utf8"))


def title_key(name):
    return "".join(c for c in unicodedata.normalize("NFKC", name).casefold() if c.isalnum())


def inventory():
    """Validate 163 reference features and collapse historical copies by mono PCM."""
    receipt = RECORDS / "新训163/数据核验.json"
    if digest(receipt) != RECEIPT:
        raise ValueError("163 段核验记录已改变")
    frozen = read(receipt)
    groups = {"real": {}, "synthetic": {}}
    manifests = {}
    for name in ("新训163", *ARCHIVES):
        folder = RECORDS / name / "特征"
        real = name == "新训163"
        bank = groups["real" if real else "synthetic"]
        files = {k: folder / (k + ".json") for k in ("plan", "audit")}
        manifests[name] = {k: digest(p) for k, p in files.items()}
        if real and any(v != frozen[k + "_sha256"] for k, v in manifests[name].items()):
            raise ValueError("训练清单已改变")
        for item, audit in zip(read(files["plan"]), read(files["audit"]), strict=True):
            if not real and item["origin"] != "AI翻唱":
                continue
            media = ROOT / "训练素材" / item["file"]
            if ((real and item["origin"] != "真人歌曲分轨") or audit["split"] != "train" or
                    audit["name"] != media.name or item["sha256"] != audit["sha256"] or
                    digest(media) != item["sha256"]):
                raise ValueError(f"来源与片段清单不符 {media}")
            for frag in audit["fragments"]:
                clip = frag["clip"]
                if Path(clip).name != clip:
                    raise ValueError("非法片段名")
                path = folder / "train" / clip
                fingerprint = digest(path)
                if real and frozen["feature_sha256"][clip] != fingerprint:
                    raise ValueError("参考特征变化 " + clip)
                with np.load(path, allow_pickle=False) as z:
                    x, hz = z["audio"], z["f0"]
                a, b = (round(100*(item.get("offset_s", 0) + frag[k])) for k in ("start", "end"))
                if (x.shape != (400*(b-a),) or hz.shape != (b-a,) or x.dtype != np.float32 or
                        hz.dtype != np.float32 or not np.isfinite(x).all() or not np.isfinite(hz).all()
                        or np.max(abs(x)) < 1e-6 or hz.min() < 0 or not hz.any()):
                    raise ValueError("片段网格或数值异常 " + clip)
                pcm = sha256(x.tobytes()).hexdigest()
                evidence = dict(title=item["title"], bvid=item["bvid"], url=item["url"],
                                source_sha256=item.get("source_sha256", item["sha256"]),
                                media_sha256=item["sha256"], start_s=a/100, end_s=b/100,
                                pcm_sha256=pcm, f0_sha256=sha256(hz.tobytes()).hexdigest())
                if pcm in bank:
                    if real or evidence != bank[pcm]["evidence"]:
                        raise ValueError("重复波形对应的时间、来源或音高不一致")
                else:
                    bank[pcm] = dict(evidence=evidence, refs=[], x=x, hz=hz)
                bank[pcm]["refs"].append(dict(npz=path.relative_to(ROOT).as_posix(), sha256=fingerprint))
    reference = sorted(groups["real"].values(), key=lambda r: r["refs"][0]["npz"])
    ai = groups["synthetic"]
    if (len(reference) != 163 or len(ai) != 47 or
            sha256("".join(sorted(ai)).encode()).hexdigest() != AI_PCM_SET):
        raise ValueError("163 段参考集或历史 47 段实存集合变化")
    return reference, [ai[h] for h in sorted(ai)], manifests


def signature(x):
    audio = resample_poly(x, 1, 5)
    return audio / max(np.linalg.norm(audio), 1e-9)


def isolate(reference, synthetic, titles):
    """Exclude title matches, same-source overlaps and shifted waveform copies."""
    held = {title_key(t) for t in titles}
    bank, accepted, rejected = [], [], []
    for prefix, rows in (("T", reference), ("AI", synthetic)):
        for i, row in enumerate(rows, 1):
            key = f"{prefix}{i:03}"
            e = row["evidence"]
            audio = signature(row["x"])
            row["id"] = key
            if prefix == "AI":
                reasons = []
                if title_key(e["title"]) in held:
                    reasons.append("与八首对照同曲")
                best, nearest = 0., None
                for old, samples in bank:
                    other = old["evidence"]
                    same = (e["source_sha256"] == other["source_sha256"] or
                            e["url"] == other["url"] or e["media_sha256"] == other["media_sha256"])
                    if same and max(e["start_s"], other["start_s"]) < min(e["end_s"], other["end_s"]):
                        reasons.append("同源时间重叠 " + old["id"])
                    peak = float(np.max(abs(correlate(audio, samples, method="fft"))))
                    if peak > best:
                        best, nearest = peak, old["id"]
                if best >= .95:
                    reasons.append("波形近重复 " + nearest)
                row["peak_abs_corr"], row["nearest"] = round(best, 6), nearest
                if reasons:
                    rejected.append(dict(id=key, reasons=reasons, evidence=e, refs=row["refs"]))
                    continue
                accepted.append(row)
            bank.append((row, audio))
    return accepted, rejected


def aperiodicity(x, hz, stable):
    """1 minus normalized one-period correlation, with fractional sample lags."""
    ids = np.flatnonzero(stable)
    if len(ids) < 10:
        return None, None
    t = ids[:, None] * 400 + np.arange(-800, 400)
    delay = (40000. / hz[ids, None]).astype(float)
    lag = np.floor(delay).astype(int)
    a = x[t].astype(float)
    b = x[t + lag] + (delay-lag)*(x[t+lag+1] - x[t+lag])
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    rho = np.sum(a*b, axis=1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-10)
    noise = 1 - np.clip(rho, 0, 1)
    return round(float(np.percentile(noise, 90)), 5), int(ids[noise.argmax()])/100


def measures(x, hz):
    """Use each clip's own reference level. Never infer phonemes or singer identity."""
    n = len(hz)
    v = hz > 0
    power = np.mean(x.reshape(n, 400).astype(float)**2, axis=1)
    db = 10*np.log10(uniform_filter1d(power, 3, mode="nearest").clip(1e-10))
    lo, hi = np.percentile(db[v], [10, 90])
    gain = db - np.r_[db[:2], db[:-2]]
    new_pitch = v & ~np.r_[v[0], v[:-1]]
    supported = np.convolve(v.astype(int), np.ones(7), "same") >= 4
    score = np.maximum(6*new_pitch, gain)
    score[~supported | (db < hi-24)] = 0
    peaks = find_peaks(score, height=6., distance=8)[0]
    high = hz >= C5
    spans = np.flatnonzero(np.diff(np.r_[False, high, False])).reshape(-1, 2)
    start, end = max(spans, key=lambda p: p[1]-p[0], default=(0, 0))
    # Require a full ±20 ms neighborhood and reject pitch jumps and quiet gaps.
    stable = ((hz >= 100) & (hz <= 1000) & (db >= hi-24) &
              (maximum_filter1d(hz, 5) <= minimum_filter1d(hz, 5)*2**(70/1200)))
    stable[:2] = stable[-2:] = False
    air, air_time = aperiodicity(x, hz, stable)
    vals = dict(seconds=n/100, voiced_s=int(v.sum())/100, onsets=int(len(peaks)),
                onsets_per_s=round(100*len(peaks)/n, 4), c5_s=int(high.sum())/100,
                c5_voiced_pct=round(100*float(high.sum()/v.sum()), 3),
                longest_c5_s=int(end-start)/100, voiced_range_db=round(float(hi-lo), 3),
                stable_s=int(stable.sum())/100, aperiodic_p90=air)
    spots = dict(onsets_s=(peaks/100).tolist(), high_s=int(start)/100 if end > start else None,
                 weak_s=int(np.where(v, db, np.inf).argmin())/100,
                 strong_s=int(np.where(v, db, -np.inf).argmax())/100, aperiodic_s=air_time)
    return vals, spots


def summarize(rows):
    data = [r["metrics"] for r in rows]
    totals = {k: round(sum(d[k] for d in data), 2) for k in ("seconds", "voiced_s", "c5_s", "stable_s")}
    distributions = {}
    for key in AXES:
        values = [d[key] for d in data if d[key] is not None]
        distributions[key] = dict(n=len(values), **{
            f"p{q}": round(float(np.percentile(values, q)), 5) for q in (10, 50, 90) if values})
    return dict(clips=len(rows), titles=len({r["evidence"]["title"] for r in rows}),
                totals=totals, by_clip=distributions)


def shortlist(rows, key):
    selected, titles = [], set()
    for row in sorted(rows, key=lambda r: -(r["metrics"][key] or 0.)):
        name = title_key(row["evidence"]["title"])
        if name not in titles and (row["metrics"][key] or 0.) > 0:
            selected.append(row["id"])
            titles.add(name)
        if len(selected) == 5:
            break
    return selected


def build():
    reference, synthetic, manifests = inventory()
    titles = [s["title"] for s in read(TRIAL)["songs"]]
    if len(set(map(title_key, titles))) != 8:
        raise ValueError("八首对照清单异常")
    accepted, excluded = isolate(reference, synthetic, titles)
    for row in reference + accepted:
        row["metrics"], row["spots"] = measures(row.pop("x"), row.pop("hz"))
    copies = sum(len(r["refs"]) for r in synthetic)
    return dict(
        purpose="仅供离线诊断和人工复听。未写入训练集、索引、模型或播放器。",
        scope=dict(origin="历史 plan.json 记录为 AI翻唱", reference_receipt=RECEIPT,
                   manifests=manifests, held_out=titles, trial_sha256=digest(TRIAL),
                   archive_references=copies, duplicates=copies-len(synthetic),
                   unique_pcm=len(synthetic), pcm_set_sha256=AI_PCM_SET),
        methods=dict(
            isolation="按 40 kHz 波形 SHA256 合并，排除八首同名歌曲和同一来源时间重叠。与 163 段和此前保留候选逐对比较，8 kHz 整段 L2 归一互相关绝对峰值达到 0.95 即排除。",
            time="evidence 起止按原曲秒，spots 为片内秒。各段等权统计分位数。每项最多列 5 首不同歌曲，每曲取最高值片段。",
            voiced_s="按特征文件内 100 Hz 基频大于零的帧统计，与生成器的有音高掩码一致。有别于旧筛选清单的能量门限和 85–1000 Hz 限制。",
            onsets_per_s="浊音重启或短时能量 20 ms 内上升至少 6 dB，邻近 7 帧有至少 4 帧带音高，距片内带音高响度 P90 不低于 −24 dB。间隔至少 80 ms。不能直接视作字数。",
            c5_voiced_pct="C5 及以上帧占有音高帧的百分比。high_s 定位最长连续高音。",
            voiced_range_db="带音高帧 30 ms 均方能量的 P90 与 P10 分贝差。强弱定位为片内极值。",
            aperiodic_p90="100–1000 Hz 且 50 ms 内音高跨度不超过 70 音分，能量门限同起音。以 30 ms 波形和延迟一个基频周期的归一相关计算 1−相关，取 P90，支持不足 10 帧记空。"),
        uncertainty=[
            "部分历史模型使用过这些合成片段。不能将此诊断视作那些模型的独立泛化测试。",
            "来源标签来自旧记录，不能证明歌手身份、合成模型来源或素材适合训练。重复筛查不能完全覆盖翻调、改速和短局部复用。",
            "非周期性只用于定位疑似气声，伴奏残留、分离伪影、音高跟踪错误和合成毛刺也会升高该值。",
            "两组歌曲、语种、切片策略和分离方式不同。同曲不同片段不独立，分布差异不能证明合成素材能改善咬字或音色。"],
        reference_163=summarize(reference), diagnostic_only=summarize(accepted),
        shortlist={k: shortlist(accepted, k) for k in AXES}, excluded=excluded, candidates=accepted)


if __name__ == "__main__":
    result = build()
    data = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        if read(OUT) != result:
            raise ValueError("已有不同的诊断，拒绝覆盖")
    else:
        with OUT.open("x", encoding="utf8") as handle:
            handle.write(data)
    print(OUT, result["reference_163"], result["diagnostic_only"], flush=True)
