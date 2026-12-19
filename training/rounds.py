"""Offline browser jobs for candidate preparation and evaluated RVC training."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from uuid import uuid4

from assets import ROOT, digest, verified
from train import index_features, require_features

FORMATS = set(".wav .flac .mp3 .m4a .aac .ogg .opus .aiff .aif .wma".split())
HOLDOUT_BV = "BV1bgcDzkEke"
HOLDOUT_SHA = "2b311794bbb9cd0928d53468ecf6d46dc7a55cc6ca99becd5076f2d65b7ab462"


def progress(percent, message):
    print(f"[{int(percent)}%] {message}", flush=True)


def _checked(path: Path, directory=False):
    """Only use existing project files, without link or junction indirection."""
    if (not path.is_relative_to(ROOT) or path.resolve() != path
            or not (path.is_dir() if directory else path.is_file())):
        raise ValueError(f"项目内的文件或目录不可用：{path.name}")
    return path


def _record(name):
    # A supplied name is a lookup key only, never an arbitrary path.
    root = _checked(ROOT/"训练记录", True)
    for entry in root.iterdir():
        if entry.name == name:
            return _checked(entry, True)
    raise ValueError("未找到指定的训练记录")


def _json(path, data):
    # The web app can scan a run while the subprocess is still writing it.
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"保留已有文件 {path.name}")
    temp = path.with_suffix(".json.part")
    with temp.open("x", encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    temp.replace(path)


def _new_run(title, **params):
    base = ROOT/"训练记录"
    base.mkdir(exist_ok=True)
    now = datetime.now().astimezone()
    run = _checked(base, True)/f"浏览器-{now:%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    run.mkdir()
    _json(run/"配置.json", dict(title=f"{title} · {now:%m%d-%H%M%S}",
                               created=now.isoformat(timespec="seconds"), **params))
    return run


def _candidates(ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("请选择至少一条不重复的候选音频")
    materials = _checked(ROOT/"训练素材", True)
    pool = _checked(materials/"候选", True)
    files = {hashlib.sha256(str(p.relative_to(ROOT)).encode()).hexdigest()[:24]: p
             for p in pool.iterdir() if p.suffix.lower() in FORMATS and p.is_file()}
    seen = {HOLDOUT_SHA}
    ref = materials/"分离"/"茜-双模型.wav"
    if ref.exists():
        seen.add(digest(_checked(ref)))
    for key in ids:
        if key not in files:
            raise ValueError("候选不存在或已移动，请刷新素材列表")
        path = _checked(files[key])
        sha = digest(path)
        if path.stem == HOLDOUT_BV or sha in seen:
            raise ValueError(f"{path.name} 是验证曲或与其他候选重复")
        seen.add(sha)
        meta = {}
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            meta = json.loads(_checked(sidecar).read_text("utf8"))
            if not isinstance(meta, dict) or meta.get("sha256", sha) != sha:
                raise ValueError(f"候选来源校验失败：{path.name}")
        yield path, dict(title=meta.get("title") or path.stem, source_sha256=sha,
                         source=path.relative_to(materials).as_posix(),
                         **{k: meta[k] for k in ("url", "part", "uploader") if k in meta})


def prepare_candidates(kind, ids, separate, device):
    from cover import audio
    from cover.full_separation import extract
    from training.prepare import prepare

    if kind not in ("真人", "AI"):
        raise ValueError("请选择真人或 AI 来源")
    progress(1, "核对候选音频和来源")
    candidates = list(_candidates(ids))
    run = _new_run(f"{kind}素材 · {len(ids)} 首", mode="prepare", kind=kind, ids=ids,
                   separate=separate, device=device)
    materials = ROOT/"训练素材"
    if separate:
        parent = materials/"分离"
        parent.mkdir(exist_ok=True)
        stems = _checked(parent, True)/run.name
        stems.mkdir()

    plan = []
    for i, (path, item) in enumerate(candidates):
        if separate:
            def update(pct, msg):
                # The existing separation pipeline reports 6% through 51%.
                fraction = min(1, max(0, (pct-6)/45))
                progress(2+64*(i+fraction)/len(ids), f"{i+1}/{len(ids)} {msg}")
            _, _, _, vocal, cache = extract(path, 0, None, True, device, update, dereverb=True)
            if cache["source"] != item["source_sha256"]:
                raise ValueError(f"分离期间候选来源已变更 {path.name}")
            item["separation_cache"] = cache
            path = stems/f"{i+1:03d}.wav"
            audio.save(path, vocal)
            del vocal
            item["separation"] = "full"
        item.update(file=path.relative_to(materials).as_posix(),
                    sha256=digest(path) if separate else item["source_sha256"],
                    origin="真人歌曲分轨" if kind == "真人" else "AI翻唱", split="train")
        plan.append(item)
    plan_path = materials/f"{run.name}.json"
    _json(plan_path, plan)
    start = 67 if separate else 5
    progress(start, "提取基频和内容特征，筛除弱歌声、跳音和立体声残留")
    with redirect_stdout(_ProgressLog(start, 99-start)):
        report = prepare(plan_path, run/"特征", device)
    require_features(run/"特征")
    count = sum(r["clips"] for r in report)
    seconds = sum(r["seconds"] for r in report)
    progress(100, f"新数据集 {run.name} · {count} 段 · {seconds:.1f} 秒")
    return run


class _ProgressLog:
    """Project existing source counts or epoch/clip counts onto a browser job."""

    def __init__(self, start, width, previous=0, epochs=1):
        self.out = sys.stdout
        self.start, self.width = start, width
        self.previous, self.epochs = previous, epochs

    def write(self, text):
        match = re.match(r"第 (\d+)/\d+ 轮 · (\d+)/(\d+) 条", text)
        if match:
            epoch, count, total = map(int, match.groups())
            done = (epoch-1-self.previous + count/total)/self.epochs
        elif match := re.match(r"\[(\d+)/(\d+)\] ", text):
            number, total = map(int, match.groups())
            done = (number-1)/total
        else:
            return self.out.write(text)
        self.out.write(f"[{int(self.start+self.width*done)}%] ")
        return self.out.write(text)

    def flush(self):
        self.out.flush()


def parent_path(train_root, parent):
    if parent == "精训20":
        return train_root/"纯净微调"/"重建20"/"anchor.pt"
    if parent == "纯净优选":
        return train_root/"纯净微调"/"模型"/"best-resume.pt"
    return train_root/parent/"模型"/"resume.pt"


def train_rounds(dataset, parent, epochs, rounds, device, learning_rate=None):
    from cover.voice import clean
    from training.engine import train
    from training.evaluate import evaluate

    if min(epochs, rounds) < 1:
        raise ValueError("每组训练轮数和循环次数必须为正整数")
    progress(1, "核验训练集、初始权重和独立验证曲")
    features = _checked(_record(dataset)/"特征", True)
    for name in ("READY", "audit.json"):
        _checked(features/name)
    for clip in _checked(features/"train", True).glob("*.npz"):
        _checked(clip)
    require_features(features)
    ref = _checked(ROOT/"训练素材"/"分离"/"茜-双模型.wav")
    forbidden = {digest(ref), HOLDOUT_SHA}
    for src in json.loads((features/"audit.json").read_text("utf8")):
        if src["split"] == "train" and src.get("sha256") in forbidden:
            raise ValueError("所选数据集包含验证曲《茜》，请重新筛选")
    checkpoint = g = d = None
    if parent == "预训练":
        g = _checked(verified("pretrained_v2/f0G40k.pth"))
        d = _checked(verified("pretrained_v2/f0D40k.pth"))
    else:
        if parent in ("精训20", "纯净优选"):
            folder = _record("纯净微调")
            checkpoint = _checked(parent_path(folder.parent, parent))
            report, key = (("重建20/锚点.json", "checkpoint") if parent == "精训20"
                           else ("状态.json", "best_checkpoint"))
            if digest(checkpoint) != json.loads(_checked(folder/report).read_text("utf8"))[key]:
                raise ValueError("所选断点与已验证版本不一致")
            if learning_rate is None:
                learning_rate = 2e-5
        else:
            checkpoint = _checked(_record(parent)/"模型"/"resume.pt")
    if learning_rate is not None and not 0 < learning_rate <= .001:
        raise ValueError("学习率不在有效范围内")
    run = _new_run(f"{dataset} · 初始 {parent}", mode="train", dataset=dataset,
                   learning_rate=learning_rate or 1e-4, segment_policy=os.getenv("RVC_SEGMENT_POLICY","uniform"),
                   parent=parent, epochs=epochs, rounds=rounds, device=device,
                   batch=2, index_rate=.52, audit_sha256=digest(features/"audit.json"))
    models = run/"模型"
    progress(3, f"建立检索索引 · {run.name}")
    index_features(features, models)
    index = _checked(models/"voice.index")
    width = 92/rounds
    for i in range(rounds):
        total = (i+1)*epochs
        start = 7+i*width
        progress(start, f"第 {i+1}/{rounds} 组 · 训练至第 {total} 轮")
        with redirect_stdout(_ProgressLog(start, .85*width, i*epochs, epochs)):
            result = train(features, models, g, d, epochs=total, batch_size=2,
                           save_every=epochs, device=device, resume=i > 0,
                           initialize_from=checkpoint if i == 0 else None,
                           **({"learning_rate":learning_rate} if learning_rate is not None else {}))
        # Each step publishes a stable model, even if later evaluation fails.
        snapshot = models/f"voice-{total}.pth"
        temp = snapshot.with_suffix(".pth.part")
        shutil.copyfile(_checked(result), temp)
        temp.replace(snapshot)
        clean()
        progress(start+.85*width, f"第 {total} 轮 · 用《茜》验证高音和音色")
        stats = evaluate(ref, snapshot, index, device, .52)
        stats["epoch"] = total
        _json(run/f"评估-{total}.json", stats)
        clean()
        progress(start+width, f"已保存 {snapshot.name} 和评估记录")
    progress(100, f"训练完成 · {run.name}")
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description="准备浏览器数据集或循环训练并验证")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kind", choices=("真人", "AI"))
    mode.add_argument("--dataset")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--parent")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--segment-policy", choices=("uniform", "high"), default="uniform")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if args.kind:
        if not args.ids or any(x is not None for x in (args.parent, args.epochs, args.rounds)):
            parser.error("准备素材请使用 --kind、--ids 和可选的 --separate")
    elif (args.ids or args.separate or not args.dataset or not args.parent or
          min(args.epochs or 0, args.rounds or 0) < 1):
        parser.error("训练请指定 --dataset、--parent、正整数 --epochs 和 --rounds")
    import torch
    torch.set_num_threads(4)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.kind:
        return prepare_candidates(args.kind, args.ids, args.separate, device)
    old = {k:os.getenv(k) for k in ("RVC_SEGMENT_POLICY", "RVC_THERMAL_GUARD")}
    os.environ.update(RVC_SEGMENT_POLICY=args.segment_policy, RVC_THERMAL_GUARD="1")
    try:
        return train_rounds(args.dataset, args.parent, args.epochs, args.rounds, device, args.learning_rate)
    finally:
        for k,v in old.items():
            if v is None:
                os.environ.pop(k,None)
            else:
                os.environ[k]=v


if __name__ == "__main__":
    main()
