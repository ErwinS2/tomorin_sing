"""CPU-only verification of the independent 20-epoch voice. --interim never writes."""
import argparse
import hashlib
import math
import os

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1")

import torch

from assets import ROOT, digest, verified
from cover import stage06_infer, phrase_plan
from cover.stage06 import FACTORS, VERSION
from cover.articulated import details, frame_phase, Switches
from training.attack_sampler import AttackSampler, summarize
from cover.performance import Controls
from train import require_features
from training import engine, performance_train as pt
from training.longrun import atomic
from training.stage06_train import build, groups as parameter_groups, HOME, MODEL, CODE, SEED, BATCH, LR, EPOCHS
from training.retrain163 import FEATURES, INDEX, read
from training.verify_ballads import require
from training.window_history import WindowHistory


# Pin the run manifest before completion, including the exact context inventory.
CONFIG_SHA = "450bf5e376ad84f85699cafaf91a956788f0b66f9c2867c08510f46bbe1ae368"
HOLDOUT = ROOT / "训练记录" / "进阶" / "特征" / "holdout" / "13_017704_017997.npz"
HOLDOUT_SHA = "5af97e09db68bf9a6c4bb65c5a830de20fa254ce0dfacd2e597d3d29a940f2cc"


def provenance():
    config = HOME / "训练配置.json"
    cfg = read(config)
    require(digest(config) == CONFIG_SHA and cfg["parent"] is None
            and cfg["code"] == {k: digest(ROOT / k) for k in CODE}
            and (cfg["seed"], cfg["epochs"], cfg["batch"], cfg["lr"]) == (SEED, EPOCHS, BATCH, LR)
            and cfg["version"] == pt.VERSION and cfg["segment"] == pt.SEGMENT
            and cfg["factors"] == [*pt.FACTORS, "attack_spectrum", "attack_slope", "excess_burst", *FACTORS]
            and cfg["stage06_version"] == VERSION,
            "独立重训配置或代码与开训记录不一致")
    for key, kind in (("generator", "G"), ("discriminator", "D")):
        require(digest(verified(f"pretrained_v2/f0{kind}40k.pth")) == cfg[key], "官方通用底模变化")
    require_features(FEATURES)
    # Corpus validates every T label, its feature hash, the context origins, and
    # the frozen 163-file signature. No context extraction or cache writes here.
    data = pt.Corpus(cache=False)
    require(len(data.files) == cfg["clips"] == cfg["context"]["clips"] == 163
            and pt.FROZEN == cfg["signature"] and data.label_sha == cfg["labels"]
            and digest(FEATURES / "audit.json") == cfg["audit"]
            and digest(INDEX) == cfg["index"] == read(FEATURES.parent / "训练配置.json")["index"],
            "训练特征、标注或索引变化")
    require(digest(HOLDOUT) == HOLDOUT_SHA and HOLDOUT_SHA not in {r["sha256"] for r in data.rows.values()},
            "留出特征变化或混入训练集")
    lengths = {name: cut.end - cut.start for name, (_, _, cut, _) in data.context.lookup.items()}
    return cfg, lengths


def initial():
    """Reproduce the exact CPU initialization, including the order of RNG draws."""
    torch.random.default_generator.manual_seed(SEED)
    g, d = build("cpu")
    names = {id(p): k for k, p in g.named_parameters()}
    groups = [[names[id(p)] for p in group["params"]] for group in parameter_groups(g, LR)]
    params = {"g": groups, "d": [[k for k, _ in d.named_parameters()]]}
    shapes = {name: {k: v.shape for k, v in model.state_dict().items()}
              for name, model in (("g", g), ("d", d))}
    heads = {k: p.detach().clone() for k, p in g.named_parameters()
             if k.startswith(("phones.", "delivery.", "planner.", "air.", "trunk.enc_p.acoustic.", "trunk.dec.control."))}
    require(heads.keys() == set(groups[1]) and len(heads) > 47, "新网络参数组不完整")
    return params, shapes, heads


def check_steps(state, done, lengths, interim):
    epoch, total = done["epoch"], done["steps"]
    per_epoch = math.ceil(len(lengths) / BATCH)
    records = state["records"]
    require(done["config_sha"] == state["config_sha"] == CONFIG_SHA
            and epoch == state["epoch"] == len(records) and 1 <= epoch <= EPOCHS
            and total == state["steps"] == epoch * per_epoch
            and (interim or (epoch == EPOCHS == 20 and total == 1100)), "断点轮次或步数错误")
    progress = read(HOME / "进度.json")
    require(records == (progress[:epoch] if interim else progress), "断点与进度记录不一致")
    for i, row in enumerate(records, 1):
        stats = row["mean"]
        require(row["epoch"] == i and row["steps"] == i * per_epoch
                and row["coverage"]["draws"] == i * len(lengths)
                and all(math.isfinite(x) for x in stats.values())
                and all(stats[k] > 0 for k in ("loss_g", "loss_d", "attack", "slope", "burst",
                                               "region", "air", "voiced", "effort", "gaps", "formant", "attack_envelope",
                     "prior_fit", "prior_timing", "pitch_confidence", "period_fit", "register_balance")),
                f"第 {i} 轮损失、字头监督或采样次数异常")
    require(state["history"].keys() == lengths.keys(), "断点采样清单不匹配")
    for name, counts in state["history"].items():
        require(counts.shape == (2, lengths[name]) and counts.dtype == torch.int32
                and 0 <= counts.min() and counts.max() <= epoch
                and (counts.sum(1) == pt.SEGMENT * epoch).all(), f"采样覆盖异常 {name}")
    coverage = WindowHistory(pt.SEGMENT, state["history"]).summary()
    require(coverage == records[-1]["coverage"] and (interim or done["coverage"] == coverage),
            "断点采样汇总不匹配")
    return coverage


def check_weights(state, export, init):
    params, shapes, heads = init
    epoch, total = state["epoch"], state["steps"]
    require(export["config"] == pt.CONFIG and export["factors"] == list(FACTORS) and export["stage06_version"] == VERSION
            and export["performance_version"] == pt.VERSION and export["sr"] == "40k"
            and export["epoch"] == epoch and export["steps"] == total, "导出配置或训练进度不一致")
    table = export["weight"]
    require(table.keys() == {k for k in state["g"] if not k.startswith("trunk.enc_q.")},
            "生成器导出参数不完整")
    updates = {}
    for kind in ("g", "d"):
        weights = state[kind]
        require(weights.keys() == shapes[kind].keys(), f"{kind} 参数清单变化")
        opt = state["o" + kind]
        index = 0
        for i, (group, names) in enumerate(zip(opt["param_groups"], params[kind], strict=True)):
            rate = LR * (5 if i else 1) * .999875 ** (epoch - 1)
            require(group["lr"] == rate and group["betas"] == (.8, .99)
                    and group["params"] == list(range(index, index + len(names))), "优化器参数组异常")
            for name in names:
                w = weights[name]
                row = opt["state"][index]
                index += 1
                require(w.shape == shapes[kind][name] and w.dtype == torch.float32
                        and torch.isfinite(w).all() and row["step"].item() == total,
                        f"{kind} 断点参数或步数异常 {name}")
                m, v = row["exp_avg"], row["exp_avg_sq"]
                require(m.shape == v.shape == w.shape and torch.isfinite(m).all()
                        and torch.isfinite(v).all() and v.min() >= 0, f"优化器状态异常 {name}")
                if kind == "g" and name in table:
                    half = table[name]
                    require(half.dtype == torch.float16 and torch.isfinite(half).all()
                            and torch.equal(half, w.half()), f"半精度导出与断点不符 {name}")
                    if name in heads:
                        delta = float((w - heads[name]).norm())
                        require(delta > 0 and v.max() > 0 and not torch.equal(half, heads[name].half()),
                                f"参数未得到有效更新 {name}")
                        updates[name] = delta
        require(index == len(opt["state"]) == len(weights), "优化器缺少参数")
    require(updates.keys() == heads.keys(), "新参数未全部导出")
    return updates


@torch.inference_mode()
def probe(voice):
    wave, hz, phone = engine._read_clip(HOLDOUT)
    acoustic = engine.acoustic_features(wave, engine.SR, hz)
    hz, cues = phrase_plan.plan(hz)
    net, sr = stage06_infer.load_trained(voice, "cpu")
    require(sr == engine.SR == 40000 and not net.training, "采样率或推理模式错误")
    n = len(hz)
    def synth():
        torch.random.default_generator.manual_seed(SEED)
        pitch = torch.from_numpy(hz)[None]
        fine = details(torch.from_numpy(wave)[None], pitch)
        out, path = net.perform(torch.from_numpy(phone)[None], torch.tensor([n]),
                              torch.from_numpy(engine.quantize(hz))[None], torch.from_numpy(hz)[None],
                              torch.tensor([0]), acoustic=torch.from_numpy(acoustic)[None],
                              cues=torch.from_numpy(cues)[None], controls=Controls(),
                              initial=frame_phase(pitch), detail=fine, switch=Switches(), noise_scale=.66666)
        require(out.shape == (1, 1, n * engine.HOP) and torch.isfinite(out).all()
                and out.std() > .001 and all(torch.isfinite(x).all() for x in
                (path.state, path.register, path.gains, path.gain_db, path.confidence)), "解码输出或声源状态异常")
        return out
    y = synth()
    require(torch.equal(y, synth()) and digest(HOLDOUT) == HOLDOUT_SHA, "固定种子推理未能复现")
    return dict(feature=HOLDOUT.name, feature_sha=HOLDOUT_SHA, seed=SEED, sr=sr, samples=y.numel(),
                repeat_exact=True, rms=float(y.square().mean().sqrt()), peak=float(y.abs().max()),
                pcm_sha256=hashlib.sha256(y.numpy().tobytes()).hexdigest())


def run(interim=False):
    torch.set_num_threads(2)
    cfg, lengths = provenance()
    init = initial()
    receipt = HOME / ("最新断点.json" if interim else "训练完成.json")
    receipt_sha, done = digest(receipt), read(receipt)
    voice, ckpt = MODEL / "voice.pth", MODEL / "resume.pt"
    sha, checkpoint = digest(voice), digest(ckpt)
    require(done["weights"] == sha and (interim or
            (done["checkpoint"] == checkpoint and done["index"] == cfg["index"])), "模型或断点摘要不一致")
    # Do not keep a Windows memory mapping open on the live checkpoint during training.
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=not interim)
    export = torch.load(voice, map_location="cpu", weights_only=True)
    coverage = check_steps(state, done, lengths, interim)
    if not interim:
        sampler = AttackSampler(pt.Corpus(cache=False), state["history"])
        events = summarize(sampler, sampler)["events"]
        require(done["events"] == events and all(r["target_met"] == r["total"] for r in events.values())
                and coverage["frames"] == coverage["covered"], "事件或整段覆盖不符")
    updates = check_weights(state, export, init)
    del state, export, init
    result = dict(ok=True, done_sha=receipt_sha, config_sha=CONFIG_SHA, weights=sha, checkpoint=checkpoint,
                  index=cfg["index"], epoch=done["epoch"], steps=done["steps"], signature=cfg["signature"],
                  coverage=coverage, updated_heads=updates, probe=probe(voice))
    require(digest(receipt) == receipt_sha and digest(voice) == sha and digest(ckpt) == checkpoint
            and digest(HOME / "训练配置.json") == CONFIG_SHA, "验收期间文件已变化，请重新检查")
    if not interim:
        atomic(HOME / "权重验收.json", result)
    print("只读预检通过" if interim else "验收通过", result["epoch"], result["steps"],
          len(updates), "组参数已更新", coverage, result["probe"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim", action="store_true", help="只读核对最新断点，不生成验收文件")
    run(parser.parse_args().interim)
