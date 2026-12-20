"""Build a reproducible set of nonoverlapping single-voice clips, in 10 ms units."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy import signal
from scipy.ndimage import uniform_filter1d

from assets import digest
from cover import audio, voice
from training import thermal
from training.gpu_slot import gpu_task


def spans(level, regions):
    """Prefer cuts at pauses. No repeating tail or duplicated overlap."""
    energy = uniform_filter1d(level**2, 11)
    for a, b in regions:
        i, end = round(a*100), min(len(level), round(b*100))
        if i < 0 or end <= i:
            raise ValueError("选段越界或起止顺序错误")
        while end-i > 430:
            lo, hi = i+220, min(end-120, i+386)
            j = lo + int(energy[lo:hi].argmin())
            yield i, j
            i = j
        if end-i >= 120:
            yield i, end


def periodicity(x, pitch):
    """Per-frame normalized autocorrelation at the estimated period."""
    n = len(pitch)
    x = np.pad(x, (320, 640), mode="reflect")
    out = np.zeros(n, "f")
    for i in range(0, n, 1500):
        f = pitch[i:i+1500]
        lag = np.rint(16000/np.maximum(55, f)).astype(int)
        ix = np.arange(i, i+len(f))[:, None]*160+np.arange(400)
        u = x[ix]
        v = x[ix+lag[:, None]]
        out[i:i+len(f)] = (u*v).sum(axis=1)/np.sqrt((u*u).sum(axis=1)*(v*v).sum(axis=1)+1e-12)
    return out


def assess(pitch, level, side, corr, threshold, stereo_limit):
    active = level > threshold
    voiced = active & (pitch >= 85) & (pitch <= 1000)
    freq = pitch[voiced]
    periodic = float(np.median(corr[voiced])) if len(freq) else 0.
    width = 10*np.log10((float((side**2).mean())+1e-10)/(float((level**2).mean())+1e-10))
    # Octave errors may cross the upper limit used for valid singing frames.
    # Keep those frames in the jump test, including the return to normal F0.
    pitched = active & (pitch >= 85)
    extreme = int(np.count_nonzero(pitched & (pitch > 1000)))
    jump = int(np.sum((np.abs(np.diff(np.log2(np.maximum(pitch, 1)))) > .6)
                      & pitched[1:] & pitched[:-1]))
    flags = []
    if voiced.mean() < .44:
        flags.append("有效歌声少")
    if periodic < .67:
        flags.append("周期性弱")
    if width > stereo_limit:
        flags.append("立体声残留较强")
    if jump > 3:
        flags.append("音高跳变")
    if extreme >= 3:
        flags.append("高于 1000 Hz 的异常帧")
    return dict(flags=flags, voiced_s=round(float(voiced.sum()/100), 2),
                above_1000_s=extreme/100,
                g4_s=round(float((freq >= 392).sum()/100), 2),
                c5_s=round(float((freq >= 523.25).sum()/100), 2),
                median_hz=round(float(np.median(freq)), 1) if len(freq) else 0.,
                periodicity=round(periodic, 3), side_db=round(float(width), 1), jumps=jump)


@torch.inference_mode()
def features(hubert, x, start, end, device):
    # Give HuBERT real context on both sides where available, as in cover.voice.
    left, right = max(0, start-50), min(len(x)//160, end+50)
    start_sample = left*160
    chunk = torch.from_numpy(x[start_sample:right*160].copy()).to(device)
    h = hubert(chunk[None]).last_hidden_state[0].repeat_interleave(2, dim=0)
    h = h[start-left:end-left].float().cpu().numpy()
    if len(h) < end-start:
        h = np.pad(h, ((0, end-start-len(h)), (0, 0)), mode="edge")
    return h


def validate_regions(regions):
    prev = 0
    for a, b in regions:
        if not prev <= a < b < float("inf"):
            raise ValueError("同一来源的选段需按时间排序且不能重叠")
        prev = b


@gpu_task
def prepare(plan_path: Path, dest: Path, device: str):
    plan = json.loads(plan_path.read_text("utf8"))
    if not isinstance(plan, list) or not plan:
        raise ValueError("请指定至少一条人声来源")
    sources, checked = [], set()
    for item in plan:
        path = (plan_path.parent / item["file"]).resolve()
        sha = digest(path)
        if sha in checked:
            raise ValueError("发现重复来源，请将选段合在同一条目里")
        checked.add(sha)
        if item.get("sha256", sha) != sha:
            raise ValueError(f"来源校验失败 {path.name}")
        if item.get("split", "train") not in ("train", "holdout"):
            raise ValueError("split 必须是 train 或 holdout")
        validate_regions(item.get("regions", []))
        sources.append((item, path, sha))
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"train").mkdir()
    (dest/"holdout").mkdir()
    (dest/"plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf8")
    hubert = voice.load_hubert(device)
    report = []
    for number, (item, path, sha) in enumerate(sources, 1):
        if str(device).startswith("cuda"):
            thermal.pause_if_hot(block=True)
        print(f"[{number}/{len(sources)}] {path.name}", flush=True)
        stereo = audio.decode(path, 0, None)
        x, pitch, _, _ = voice.analyze(stereo, device, 0)
        voice.clean()
        filt = signal.butter(5, 48, "high", fs=40000, output="sos")
        mono, diff = stereo.mean(axis=1), (stereo[:, 0]-stereo[:, 1])*.5
        y = signal.sosfiltfilt(filt, audio.resample(mono, audio.SR, 40000)).astype("f")
        n = min(len(pitch), len(y)//400)
        level = audio.rms10(mono, audio.SR)[:n]
        side = audio.rms10(diff, audio.SR)[:n]
        corr = periodicity(x, pitch[:n])
        threshold = .068 * np.percentile(level, 97)
        split = item.get("split", "train")
        stats = []
        for i, j in spans(level, item.get("regions", [[0, n/100]])):
            row = assess(pitch[i:j], level[i:j], side[i:j], corr[i:j], threshold,
                         item.get("max_side_db", -10))
            row.update(start=i/100, end=j/100)
            stats.append(row)
            if row["flags"]:
                continue
            name = f"{number:02d}_{i:06d}_{j:06d}.npz"
            row["clip"] = name
            wav = y[i*400:j*400].copy()
            peak = float(np.max(np.abs(wav)))
            wav *= .9*.95/max(peak, 1e-6)+.05
            wav = np.clip(wav, -.99, .99)
            phone = features(hubert, x, i, j, device)
            np.savez(dest/split/name, audio=wav, f0=pitch[i:j].copy(), phone=phone)
        kept = [r for r in stats if not r["flags"]]
        total = dict(name=path.name, sha256=sha, split=split, clips=len(kept), candidates=len(stats),
                     seconds=round(sum(r["end"]-r["start"] for r in kept), 2),
                     **{k: round(sum(r[k] for r in kept), 2) for k in ("voiced_s", "g4_s", "c5_s")})
        print(total, flush=True)
        report.append(dict(total, fragments=stats))
        (dest/"audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    if not any((dest/"train").glob("*.npz")):
        raise RuntimeError("没有可用训练片段，详见 audit.json")
    (dest/"READY").write_text(digest(dest/"audit.json"), "ascii")
    return report
