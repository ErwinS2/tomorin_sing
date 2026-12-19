"""Three independent lightweight RVC experiments with the same frozen backbone."""
from __future__ import annotations

import argparse
import hashlib
import msvcrt
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from assets import ROOT, digest
from cover import addons, voice
from training import engine, thermal
from training.arch_anchor import EXPERIMENT, SOURCE, verify_inputs
from training.arch_layers import load_layers
from training.longrun import atomic
from training.mandarin import yield_to_studio
from training.retrain163 import FEATURES, INDEX, read
from training.spectral import multiresolution_loss
from training.verify_ballads import require

HOME = ROOT / "训练记录" / "架构02-分层检索与声源"
LABELS = {"A": "原同集微调 20+2", "B": "HuBERT 三层融合", "C": "检索一致性校正", "D": "周期与噪声独立门控"}
INFERENCE = ("cover/addons.py", "cover/layer_mix.py", "cover/source_split.py", "training/arch_addons.py")
TRAIN_CODE = INFERENCE + ("training/arch_layers.py", "training/arch_retrieval.py", "training/engine.py",
                          "training/spectral.py", "vendor/rvc/models.py", "cover/voice.py")
RATES = {"B": .002, "C": .001, "D": .003}
EPOCHS = 2
SEED = 2026


def check_cache(root, files):
    signatures = {}
    for name in ("layers", "retrieval"):
        folder = root / name
        manifest = folder / "manifest.json"
        meta = read(manifest)
        require(meta["summary"]["clips"] == 163 and meta["summary"]["frames"] == 48373
                and meta["files"] == {p.name: digest(folder/p.name) for p in files},
                f"{name} 缓存或清单缺失")
        if name == "layers":
            require(meta["summary"]["from_source"] == 163 and meta["summary"]["last_relative_l2_max"] <= .01,
                    "HuBERT 末层特征偏差超限")
        else:
            require(meta["config"]["exclusion"] == "bvid" and meta["summary"]["same_video"] == 0
                    and meta["config"]["rate"] == .52 and meta["summary"]["neighbors_checked"] == 193712,
                    "检索未按来源隔离")
        signatures[name] = digest(manifest)
    return signatures


def inputs(root, files, device, rng):
    """Use the same outer crop for the two prior branches and the real decoder reference."""
    clips = [engine._read_clip(p) for p in files]
    n = min(engine.MAX_FRAMES, *(len(f0) for _, f0, _ in clips))
    batch = []
    for p, (wave, f0, phone) in zip(files, clips, strict=True):
        i = rng.randrange(len(f0)-n+1)
        cut = slice(i, i+n)
        mid6, mid9 = load_layers(root / "layers" / p.name, len(f0))
        with np.load(root / "retrieval" / p.name, allow_pickle=False) as raw:
            mixed = raw["phone"]
        require(mixed.shape == phone.shape and mixed.dtype == np.float32 and np.isfinite(mixed).all(),
                "检索特征长度或数值异常")
        batch.append((wave[i*400:(i+n)*400], f0[cut], phone[cut], mixed[cut],
                      mid6[cut], mid9[cut], voice.quantize(f0[cut])))
    return [torch.from_numpy(np.stack(values)).to(device) for values in zip(*batch)]


def objectives(net, mods, batch, window, rng):
    wave, f0, phone, mixed, six, nine, pitch = batch
    lengths = torch.full((len(f0),), f0.shape[1], device=f0.device, dtype=torch.long)
    with torch.no_grad():
        g = net.emb_g(torch.zeros_like(lengths)).unsqueeze(-1)
        z, _, logs_q, mask = net.enc_q(engine._spectrum(wave, window), lengths, g=g)
        target = net.flow(z, mask, g=g)
        teacher = net.enc_p(phone, pitch, lengths)
    # Layer mix learns against the original posterior under the normal training input.
    mu, logs, _ = net.enc_p(mods["B"](phone, six, nine), pitch, lengths)
    latent = logs - logs_q - .5 + .5*(target-mu).square()*torch.exp(-2*logs)
    yield "B", (latent*mask).sum()/mask.sum()
    # A second, independent prior pass learns to recover the clean distribution
    # from a same-video-excluded index. It cannot inspect the clean target on inference.
    student = net.enc_p(mods["C"](mixed), pitch, lengths)
    yield "C", addons.consistency_loss(student, teacher)
    size = engine.SEGMENT
    offsets = torch.tensor([rng.randrange(f0.shape[1]-size+1) for _ in f0], device=f0.device)
    crop = engine._gather_segments
    part = crop(z, offsets, size)
    hz = crop(f0[:,None], offsets, size)[:,0]
    ref = crop(wave[:,None], offsets*400, size*400)
    pred = net.dec(part, hz, g=g)
    yield "D", multiresolution_loss(pred, ref)


def _backbone(parent, device):
    state = torch.load(parent, map_location="cpu", weights_only=True, mmap=True)
    ref = torch.load(SOURCE, map_location="cpu", weights_only=True)
    require(all(torch.equal(state["g"][k].half(), w) for k, w in ref["weight"].items()),
            "原有推理权重未对齐")
    net = engine.SynthesizerTrnMs768NSFsid(*engine.CONFIG, is_half=False)
    net.load_state_dict(state["g"], strict=True)
    net.remove_weight_norm()
    net.eval().requires_grad_(False).to(device)
    return net


def train(root, anchor, device="cuda"):
    torch.set_num_threads(3)
    os.environ["RVC_THERMAL_GUARD"] = "1"
    refs = verify_inputs()
    files = sorted((FEATURES / "train").glob("*.npz"))
    parent = anchor / "起点" / "resume.pt"
    proof = read(parent.parent/"核对.json")
    require(proof["inputs"] == refs and proof["checkpoint"] == digest(parent), "主干断点不符")
    cfg = dict(inputs=refs, checkpoint=proof["checkpoint"], seed=SEED, device=device,
               cache=check_cache(root, files), rates=RATES, epochs=EPOCHS, batch=2,
               backbone_frozen=True, code={f: digest(ROOT/f) for f in TRAIN_CODE})
    path = root / "轻量训练配置.json"
    if path.exists():
        require(cfg == read(path), "实验配置变化，请更换目录")
    else:
        atomic(path, cfg)
    if (root / "轻量训练完成.json").exists():
        bundle(root)
        return
    yield_to_studio()
    thermal.pause_if_hot(block=True)
    torch.manual_seed(SEED)
    net = _backbone(parent, device)
    mods = {"B": addons.LayerMix().to(device), "C": addons.RetrievalCorrection().to(device),
            "D": addons.source_gate(net)}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=RATES[k], weight_decay=0., foreach=False)
            for k, m in mods.items()}
    window = torch.hann_window(engine.FFT, device=device)
    progress = root / "轻量断点.pt"
    history = []
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        require(saved["config"] == digest(path), "轻量分支断点与配置不一致")
        for key in mods:
            mods[key].load_state_dict(saved["modules"][key])
            opts[key].load_state_dict(saved["opts"][key])
        history = saved["history"]
        torch.set_rng_state(saved["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
    start = time.monotonic()
    for epoch in range(len(history), EPOCHS):
        order = files.copy()
        random.Random(SEED + epoch).shuffle(order)
        losses = {k: [] for k in mods}
        for step, i in enumerate(range(0, len(order), 2)):
            if step % 15 == 0:
                yield_to_studio()
                if device == "cuda":
                    thermal.pause_if_hot(block=True)
            rng = random.Random(SEED + epoch*82 + step)
            batch = inputs(root, order[i:i+2], device, rng)
            for key, loss in objectives(net, mods, batch, window, rng):
                engine._update(opts[key], mods[key], loss)
                losses[key].append(loss.detach().item())
            if step % 20 == 0:
                print(epoch+1, step+1, {k: round(v[-1],6) for k,v in losses.items()},
                      f"{time.monotonic()-start:.1f}s", flush=True)
        history.append({k: dict(steps=len(v), mean=float(np.mean(v))) for k,v in losses.items()})
        engine._save(progress, dict(config=digest(path), history=history,
                                    modules={k:m.state_dict() for k,m in mods.items()},
                                    opts={k:o.state_dict() for k,o in opts.items()},
                                    rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
    for k, model in mods.items():
        require(all(torch.isfinite(p).all() for p in model.parameters()), "参数非有限值")
        require(any(p.detach().abs().max().item() > 0 for p in model.parameters()), "模块权重未更新")
        if k == "C":
            require(float(model.layers[-1].weight.detach().norm()) > 0, "检索校正未更新")
    export = dict(base=refs["source"], index=refs["index"], config=digest(path),
                  modules={k:{n:t.detach().cpu() for n,t in mod.state_dict().items()} for k,mod in mods.items()})
    engine._save(root / "独立模块.pt", export)
    summary = dict(history=history, weights=digest(root/"独立模块.pt"), config=digest(path),
                   params={k:sum(p.numel() for p in m.parameters()) for k,m in mods.items()})
    atomic(root / "轻量训练完成.json", summary)
    print("三组独立训练完成", summary, flush=True)


def _weights(root):
    src = root / "独立模块.pt"
    info = read(root / "轻量训练完成.json")
    require(info["weights"] == digest(src), "附加权重摘要变化")
    obj = torch.load(src, map_location="cpu", weights_only=True)
    require(obj["base"] == digest(SOURCE) and obj["index"] == digest(INDEX)
            and obj["config"] == info["config"] == digest(root/"轻量训练配置.json")
            and set(obj["modules"]) == {"B","C","D"}, "附加权重与基线不一致")
    return obj


def bundle(root):
    obj = _weights(root)
    paths, ids = {}, {}
    for k, label in LABELS.items():
        paths[k] = SOURCE, INDEX
        sha = obj["base"]
        if k != "A":
            h = hashlib.sha256((sha+k).encode())
            for name,t in sorted(obj["modules"][k].items()):
                h.update(name.encode())
                h.update(t.numpy().tobytes())
            sha = h.hexdigest()
        ids[k] = dict(label=label, model=sha, base=obj["base"], index=obj["index"])
    return paths, ids


def populate(session, root, device="cuda"):
    """Use the same encoder, retrieval table and baseline for all four paths."""
    obj = _weights(root)
    hubert = addons.MultiLayerHubert(voice.load_hubert(device))
    index = voice.Retrieval(INDEX)
    net, sr = voice.load_synth(SOURCE, device)
    split, _ = voice.load_synth(SOURCE, device)
    layers, correction = addons.LayerMix().to(device), addons.RetrievalCorrection().to(device)
    for key, mod in (("B",layers), ("C",correction), ("D",addons.source_gate(split))):
        mod.load_state_dict(obj["modules"][key], strict=True)
        mod.eval()
    base = addons.FeaturePath(index)
    for key, candidate, path in (("A",net,base), ("B",net,addons.FeaturePath(index,layers)),
                                 ("C",net,addons.FeaturePath(index,correction)), ("D",split,base)):
        session.voices[key] = hubert, candidate, sr, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HOME)
    parser.add_argument("--anchor", type=Path, default=EXPERIMENT)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    with (args.root / "train.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        train(args.root, args.anchor, args.device)
