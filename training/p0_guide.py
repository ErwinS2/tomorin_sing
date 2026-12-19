"""只读回放历史分轨，审查导唱恢复。可加 --whole 检查现有《浪漫血液》共享输入。"""
import argparse
import os

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import soundfile as sf

from assets import ROOT, digest
from cover.guide_integrity import recover
from training import phase4_inputs as src
from training.body_inputs import SR, pcm, read, record
from training.phase4_guide import check


OUTPUT = ROOT / "训练记录" / "P0审查" / "导唱完整性"


def historical(i):
    # Load the *unrepaired* dry stem, including the original song and PCM checks.
    meta, signals = src.load(i)
    lead, dry = signals["lead"], signals["dry"]
    retry = receipt = None
    if i == 6:
        folder = src.folder(i)
        receipt = read(folder / "guide_check.json")
        checked, rate = sf.read(folder / "checked.wav", dtype="float32", always_2d=True)
        if (rate != SR or receipt["channel"] != 0 or receipt["source"] != meta["stems"]
                or pcm(checked) != receipt["guide"] or receipt["choice"] != "single_channel_dereverb"):
            raise ValueError("King 历史重试记录和分轨不一致")

        def retry(x):
            if not np.array_equal(x, np.repeat(lead[:, [receipt["channel"]]], 2, axis=1)):
                raise ValueError("选中的重试声道与历史回放不一致")
            return checked

    out, report = recover(lead, dry, retry=retry)
    expected = receipt["guide"] if receipt else meta["stems"]["dry"]
    if (pcm(out) != expected or pcm(lead) != meta["stems"]["lead"]
            or pcm(dry) != meta["stems"]["dry"] or len(report["retries"]) != int(receipt is not None)):
        raise ValueError(f"{meta['title']} 导唱或重试次数偏离历史基准")
    center = dict(lead=check(lead), raw=check(dry), final=check(out))
    return dict(title=meta["title"], start_s=meta["start"], stems=meta["stems"],
                output_pcm=expected, center_16s=center, full_24s=report)


def archive():
    rows = [historical(i) for i in range(len(src.TITLES))]
    lines = [
        "# 历史八首导唱完整性回放", "",
        "7 首保留原导唱，King 触发 1 次左声道重试。结果与各自基准逐样本一致。"
        "检查前后，原主唱与原导唱的 PCM 指纹均未改变。", "",
        "检测使用含前后各 4 秒余量的 24 秒分轨。下表按照原实验口径统计中间 16 秒，"
        "起点为该 16 秒选段相对原曲的位置。有效周期秒数衡量存在可测音高的时长，不能判断音质优劣。", "",
        "| 曲目 | 起点（秒） | 主唱（秒） | 原导唱（秒） | 输出（秒） | 处理 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        c = row["center_16s"]
        method = "左声道缓存回放" if row["full_24s"]["changed"] else "原样保留"
        lines.append(f"| {row['title']} | {row['start_s']:g} | {c['lead']['voiced_s']:.2f} | "
                     f"{c['raw']['voiced_s']:.2f} | {c['final']['voiced_s']:.2f} | {method} |")
    lines += ["", "## King 的缓存回放", "",
              "以未修复的 dry.wav 触发检查，核对所选声道与 guide_check.json 一致后，"
              "用已核验指纹的 checked.wav 模拟最后一级去混响返回值。"
              "此处验证触发、声道选择、重试验收和输出一致性。没有重新运行分离或变声模型。", "",
              "在项目根目录执行 `python -m training.p0_guide` 即可复核。"
              "追加 `--whole` 可对已有《浪漫血液》共享分轨执行无重试检查。", ""]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    record(OUTPUT / "历史八首.json", rows=rows, retry_source="6/checked.wav",
           code_sha256=digest(ROOT / "cover" / "guide_integrity.py"))
    (OUTPUT / "历史八首.md").write_text("\n".join(lines), encoding="utf8")
    print("历史八首导唱回放通过", OUTPUT)


def whole():
    from training.whole_compare import SHA, SHARED, SOURCE

    manifest = SHARED / "参数.json"
    if not manifest.is_file():
        print("《浪漫血液》共享输入尚未就绪，已跳过整曲检查")
        return
    meta = read(manifest)
    files = {k: SHARED / (k+".npy") for k in ("lead", "guide")}
    stamps = {k: digest(path) for k, path in files.items()}
    if digest(SOURCE) != SHA or any(meta["files"][k] != h for k, h in stamps.items()):
        raise ValueError("《浪漫血液》音源或共享输入校验失败")
    lead, guide = (np.load(p, mmap_mode="r", allow_pickle=False) for p in files.values())
    duration = len(lead)/SR
    if not 272.50 < duration < 272.58:
        raise ValueError("未保留《浪漫血液》完整时间轴")
    out, report = recover(lead, guide)
    same = np.array_equal(out, guide)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    record(OUTPUT / "整曲检查.json", title="浪漫血液", duration_s=duration, sha256=stamps,
           retry_enabled=False, identical=same, report=report,
           code_sha256=digest(ROOT / "cover" / "guide_integrity.py"))
    print("《浪漫血液》无重试模拟", round(duration, 3), "秒，候选区间", len(report["regions"]),
          "逐样本一致", same)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whole", action="store_true")
    args = parser.parse_args()
    archive()
    if args.whole:
        whole()
