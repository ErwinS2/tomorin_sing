"""Local 40 kHz RVC training, resumption and retrieval-index construction."""
import argparse
from pathlib import Path
import os
import json
import time
import warnings

from assets import ROOT, digest, verified

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/".cache"/"numba"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\.nn\.utils\.weight_norm")


def require_features(folder):
    stamp = folder/"READY"
    if not stamp.exists() or stamp.read_text("ascii") != digest(folder/"audit.json"):
        raise ValueError("特征准备不完整或筛选记录已改变，请重新准备到新目录。")
    reports = json.loads((folder/"audit.json").read_text("utf8"))
    expected = {item["clip"] for source in reports if source["split"] == "train"
                for item in source["fragments"] if "clip" in item}
    if not expected or expected != {p.name for p in (folder/"train").glob("*.npz")}:
        raise ValueError("训练片段和筛选记录不匹配。")


def index_features(folder, output):
    """Flat search avoids approximate neighbours for this small pilot dataset."""
    import numpy as np
    import faiss
    faiss.omp_set_num_threads(4)
    index = faiss.IndexFlatL2(768)
    permitted=None
    if folder.parent.name in ("精训","高音增补","新声联合","纯净微调","独唱增补"):
        plan=json.loads((folder/"plan.json").read_text("utf8"))
        audit=json.loads((folder/"audit.json").read_text("utf8"))
        permitted=set()
        for src,row in zip(plan,audit,strict=True):
            if src.get("sha256")!=row.get("sha256") or src.get("split","train")!=row["split"]:
                raise ValueError("训练来源与片段清单不一致")
            if folder.parent.name in ("纯净微调","独唱增补") and row["split"]=="train" and src.get("origin")!="真人歌曲分轨":
                raise ValueError(f"{folder.parent.name}只接受通过筛选的真人片段")
            if row["split"]=="train" and src.get("origin")=="真人歌曲分轨":
                permitted.update(f["clip"] for f in row["fragments"] if "clip" in f)
    for p in sorted((folder/"train").glob("*.npz")):
        if permitted is not None and p.name not in permitted:
            continue
        with np.load(p, allow_pickle=False) as z:
            # HuBERT was upsampled by repeating two frames. Index the originals.
            phone = np.ascontiguousarray(z["phone"][::2], dtype="float32")
        if not np.isfinite(phone).all() or phone.shape[1:] != (768,):
            raise ValueError(f"无效检索特征 {p}")
        index.add(phone)
    if index.ntotal < 8:
        raise ValueError("训练集长度不足")
    output.mkdir(parents=True, exist_ok=True)
    dest = output/"voice.index"
    tmp = output/"voice.index.part"
    faiss.serialize_index(index).tofile(tmp)
    tmp.replace(dest)
    print("索引向量", index.ntotal, dest, flush=True)


def main():
    import torch
    parser = argparse.ArgumentParser(description="tomorin_sing · 本机歌声模型训练（RVC v2 40 kHz）")
    parser.add_argument("action", choices=("prepare", "fit", "index"))
    parser.add_argument("--plan", type=Path, default=ROOT/"训练素材"/"首轮.json")
    parser.add_argument("--run", type=Path, default=ROOT/"训练记录"/"首轮")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=10, help="累计目标轮数")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, help="新分支的初始学习率，续训自动恢复")
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=0, help="限制本次新增步数")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--initialize-from", type=Path, help="在新目录使用已完成整轮的 resume.pt 初始化新训练集")
    args = parser.parse_args()
    if args.action != "fit" and (args.resume or args.initialize_from):
        parser.error("只有 fit 支持训练断点参数")
    features, model = args.run/"特征", args.run/"模型"
    torch.set_num_threads(4)
    start = time.monotonic()
    if args.action == "prepare":
        from training.prepare import prepare
        prepare(args.plan, features, args.device)
    else:
        require_features(features)
        if args.action == "index":
            index_features(features, model)
        else:
            from training.engine import train
            train(features, model, verified("pretrained_v2/f0G40k.pth"),
                  verified("pretrained_v2/f0D40k.pth"), epochs=args.epochs,
                  batch_size=args.batch, save_every=args.save_every, device=args.device,
                  resume=args.resume, max_steps=args.max_steps, initialize_from=args.initialize_from,
                  learning_rate=args.learning_rate)
            if args.device == "cuda":
                print("峰值显存占用 %.2f GiB" % (torch.cuda.max_memory_allocated()/2**30))
    print("本次用时 %.1f 秒" % (time.monotonic()-start))


if __name__ == "__main__":
    main()
