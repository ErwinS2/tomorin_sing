"""Matched RVC prior ablation. Re-running continues from the last complete epoch."""
from __future__ import annotations

import argparse
import hashlib
import msvcrt
from pathlib import Path
import time
import torch

from assets import ROOT, digest
from cover import conditioner
from cover.voice import load_synth
from training import engine, thermal
from training.arch_anchor import EXPERIMENT, SOURCE, prepare
from training.longrun import atomic
from training.mandarin import yield_to_studio
from training.retrain163 import FEATURES, read

ARMS = dict(zip("ABCD", conditioner.MODES, strict=True))
CODE = ("cover/conditioner.py", "cover/conditions.py", "training/arch_train.py",
        "training/engine.py", "training/window_history.py", "training/spectral.py",
        "training/segments.py", "vendor/rvc/models.py", "cover/voice.py")


@torch.inference_mode()
def check_initialization():
    """Run the archived model on a real clip, including the stochastic decoder."""
    net, _ = load_synth(SOURCE, "cpu")
    data = sorted((FEATURES / "train").glob("*.npz"))
    import random
    _, f0, phone, pitch, lengths, speaker, cond = engine._batch(
        data[:1], "cpu", random.Random(0), conditioned=True)

    def synthesize(**options):
        torch.manual_seed(2026)
        return net.infer(phone, lengths, pitch, f0, speaker, **options)[0]

    ref = synthesize()
    if not torch.isfinite(ref).all() or ref.abs().max().item() < 1e-5:
        raise ValueError("起点无有效波形")
    for mode in conditioner.MODES[1:]:
        conditioner.attach(net, mode)
        if not torch.equal(ref, synthesize(acoustic=cond)):
            raise ValueError("新增分支在初始化时改变合成结果")
        del net.enc_p.acoustic, net.conditioning
    return {"samples": ref.numel(), "identical": True,
            "sha256": hashlib.sha256(ref.numpy().tobytes()).hexdigest()}


def inspect_arm(folder, mode, cfg):
    state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
    weights = torch.load(folder / "voice.pth", map_location="cpu", weights_only=True)
    if (conditioner.mode_from(state) != mode or conditioner.mode_from(weights) != mode
            or (state["epoch"], state["offset"], state["steps"]) != (2, 0, 164)
            or state["parent"]["sha256"] != cfg["anchor"]
            or state["signature"] != cfg["signature"]):
        raise ValueError("权重与实验条件不符")
    keys = {k for k in state["g"] if not k.startswith("enc_q.")}
    if keys != weights["weight"].keys() or any(
            not torch.equal(state["g"][k].half(), v) for k, v in weights["weight"].items()):
        raise ValueError("推理导出不一致")
    branch = {k: float(v.norm()) for k, v in weights["weight"].items()
              if k.startswith("enc_p.acoustic.") and k.endswith(".2.weight")}
    if len(branch) != {"none": 0, "pitch": 1, "energy": 1, "both": 2}[mode] or not all(branch.values()):
        raise ValueError("声学分支没有更新")
    history = state["window_history"]
    draws = hashlib.sha256()
    for key in sorted(history):
        draws.update(key.encode())
        draws.update(history[key].numpy().tobytes())
    return dict(mode=mode, steps=state["steps"], windows=draws.hexdigest(),
                checkpoint=digest(folder / "resume.pt"), weights=digest(folder / "voice.pth"),
                projection_norms=branch)


def train_all(root):
    parent = prepare(root)
    report = read(parent.parent / "核对.json")
    cfg = dict(anchor=report["checkpoint"], signature=report["inputs"]["signature"],
               index=report["inputs"]["index"], arms=ARMS, epochs=2, seed=2026, batch_size=2,
               learning_rate=2e-5, adapter_factor=conditioner.LR_FACTOR,
               spectral_weight=1., policy="coverage", code={p: digest(ROOT/p) for p in CODE})
    file = root / "训练配置.json"
    if file.exists() and cfg != read(file):
        raise ValueError("历史训练配置有变化，请新建实验目录")
    atomic(file, cfg)
    test = check_initialization()
    atomic(root / "零初始化复核.json", test)
    print("原模型与三种新架构初始输出完全一致", test, flush=True)
    outcomes = {}
    for key, mode in ARMS.items():
        folder = root / key
        result = folder / "完成.json"
        if result.exists():
            meta = read(result)
            if meta["result"] != inspect_arm(folder, mode, cfg):
                raise ValueError("已保存版本与记录不一致")
        else:
            yield_to_studio()
            thermal.pause_if_hot(block=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.time()
            resume = (folder / "resume.pt").exists()
            print("训练", key, mode, "接续" if resume else "新建", flush=True)
            engine.train(FEATURES, folder, None, None, epochs=2, batch_size=2, save_every=1,
                         device="cuda", initialize_from=None if resume else parent,
                         resume=resume, learning_rate=2e-5, seed=2026,
                         conditioning=mode, spectral_weight=1.)
            meta = dict(start=start, finish=time.time(), resumed=resume,
                        gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                        result=inspect_arm(folder, mode, cfg))
            atomic(result, meta)
        outcomes[key] = meta
        if outcomes[key]["result"]["windows"] != outcomes["A"]["result"]["windows"]:
            raise ValueError("四组取段位置不一致")
        print("核对通过", key, meta, flush=True)
    atomic(root / "训练完成.json", outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=EXPERIMENT)
    root = parser.parse_args().root
    root.mkdir(exist_ok=True, parents=True)
    with (root / "train.lock").open("a+b") as fh:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        train_all(root)
