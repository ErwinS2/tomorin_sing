"""Pure real-vocal branch from the archived epoch-20 inference weights."""
from __future__ import annotations

import os
import shutil
import sys
import time
from contextlib import redirect_stdout

from assets import ROOT, digest
from train import require_features, index_features
from training import anchor20, longrun
from training.anchor20 import read
from training.recover20 import HERE, OLD, EXPECTED
from training.validation20 import selection, inspect
from training.thermal import pause_if_hot

DATA, OUT = HERE/"特征", HERE/"模型"
TOTAL, BLOCK, LR = 14, 2, 2e-5
AUDIT = "040c0b1818201758132d9376cc01cbe16b81d2c7cb1fef2716cb8acaede5e370"
PLAN = "01281c27bd29554659395ee7de2abbcdc71fc433687146e038cf1acb23193b0a"


def check_data():
    require_features(DATA)
    if digest(DATA/"audit.json") != AUDIT or digest(DATA/"plan.json") != PLAN:
        raise ValueError("纯净微调清单已变更")
    ref = ROOT/"训练素材"/"分离"/"茜-双模型.wav"
    holdout = digest(ref)
    if holdout != read(OLD/"评估-20.json")["source_sha256"]:
        raise ValueError("验证音频已变更")
    clips = 0
    for row, src in zip(read(DATA/"audit.json"), read(DATA/"plan.json"), strict=True):
        if (src["origin"] != "真人歌曲分轨" or src["sha256"] != row["sha256"]
                or row["sha256"] == holdout or row["split"] != "train"
                or any(s in src["title"] for s in ("安静", "安靜", "茜", "搁浅", "擱淺"))):
            raise ValueError("训练或验证数据划分异常")
        clips += row["clips"]
    if clips != 139:
        raise ValueError("纯净微调片段数不匹配")
    return ref, clips


def retain(path, target, expected):
    if target.exists() and digest(target) == expected:
        return
    if digest(path) != expected:
        raise ValueError("无法定位评估对应的权重或断点")
    tmp = target.with_suffix(target.suffix+".part")
    # Checkpoints are written by atomic replacement. Pin the winning inode.
    tmp.unlink(missing_ok=True)
    try:
        tmp.hardlink_to(path)
    except OSError:
        shutil.copyfile(path, tmp)
    if digest(tmp) != expected:
        raise ValueError("保留权重时校验失败")
    tmp.replace(target)


def run(folder=HERE, total=TOTAL, policy="uniform"):
    import torch
    from training.engine import train, _signature
    from training.evaluate import evaluate
    from cover.voice import clean
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("纯净微调需要 CUDA")
    ref, clips = check_data()
    meta = anchor20.build()
    print("20 轮推理参数校准", meta, flush=True)
    sig = _signature(sorted((DATA/"train").glob("*.npz")))
    if sig != "27be6a91c062f38c0e49d4c70d6bb7a34587f3ea369439e0d9d139fb795f6e33":
        raise ValueError("纯净微调特征内容改变")
    out = folder/"模型"
    out.mkdir(exist_ok=True)
    stamp = dict(audit=AUDIT, plan=PLAN, source=digest(ref), parent=meta["checkpoint"], segment_policy=policy,
                 signature=sig, base=20, base_model=EXPECTED, learning_rate=LR)
    if any(longrun.state.get(k, v) != v for k, v in stamp.items()):
        raise ValueError("历史微调记录或数据变更")
    longrun.publish(**stamp, status="busy", total=total, clips=clips, real=clips, ai=0,
                    started=longrun.state.get("started", time.time()), pid=os.getpid(),
                    message="构建纯净真人检索库")
    idx = out/"voice.index"
    if policy == "high":
        control = read(HERE/"状态.json")
        if control["status"]!="done" or control["parent"]!=meta["checkpoint"]:
            raise ValueError("普通取段分支尚未就绪")
        retain(OUT/"voice.index", idx, control["index_sha"])
        shared = HERE/"评估-0.json"
        retain(shared, folder/"评估-0.json", digest(shared))
    if not idx.is_file():
        index_features(DATA, out)
    index_sha = digest(idx)
    if longrun.state.get("index_sha", index_sha) != index_sha:
        raise ValueError("续训检索库不一致")
    longrun.publish(index_sha=index_sha)
    reports = []
    cp = out/"resume.pt"
    for epoch in range(0, total+1, BLOCK):
        pause_if_hot()
        report = folder/f"评估-{epoch}.json"
        if not report.exists():
            if epoch:
                if epoch > BLOCK and not cp.exists():
                    raise ValueError("缺少纯净微调训练断点")
                longrun.publish(message=f"以联合精训 20 轮为起点，微调至第 {epoch} 轮")
                torch.cuda.reset_peak_memory_stats()
                with redirect_stdout(longrun.Progress(sys.stdout)):
                    model = train(DATA, out, None, None, epochs=epoch, batch_size=2, save_every=1,
                                  device="cuda", resume=cp.exists(), learning_rate=LR,
                                  initialize_from=None if cp.exists() else anchor20.PARENT)
                peak = round(torch.cuda.max_memory_allocated()/1024**2)
                clean()
                # Re-read the checkpoint to reject a stale epoch on interrupted reruns.
                saved = torch.load(cp, map_location="cpu", weights_only=True)
                if (saved["epoch"], saved["offset"], saved["signature"], saved["base_lr"],
                        saved["parent"]["sha256"]) != (epoch, 0, sig, LR, meta["checkpoint"]):
                    raise ValueError("微调断点与评估轮次不匹配")
                if saved.get("segment_policy","uniform")!=policy:
                    raise ValueError("实际使用的取段策略不符")
                del saved
            else:
                model = OLD/"模型"/"best.pth"
                peak = 0
            longrun.publish(message=f"用《茜》验证 20+{epoch} 轮与新索引")
            r = evaluate(ref, model, idx, "cuda", .52)
            clean()
            longrun.publish(message=f"20+{epoch} 轮 · 固定片段验证《安静》《搁浅》升 5 和升 12 半音")
            r["development"] = inspect(model, idx)
            r.update(epoch=epoch, base_epoch=20, dataset_sha256=AUDIT, peak_train_mib=peak, segment_policy=policy,
                     checkpoint=digest(cp) if epoch else meta["checkpoint"])
            longrun.atomic(report, r)
        r = read(report)
        if (r["epoch"], r["dataset_sha256"], r["source_sha256"], r["index_sha256"]) != (
                epoch, AUDIT, stamp["source"], index_sha):
            raise ValueError("历史评估不匹配")
        print("验证", epoch, r["high_notes"], r["all_notes"], selection(r), flush=True)
        if epoch == 0:
            if r["model_sha256"] != EXPECTED:
                raise ValueError("零步对照权重不匹配")
            original = r
            continue
        if [v["sha256"] for v in r["development"]] != [v["sha256"] for v in original["development"]]:
            raise ValueError("固定验证导唱发生变化")
        reports.append(r)
        winner = max(reports, key=selection)
        if epoch < longrun.state.get("completed", 0):
            continue
        retain(out/"voice.pth", out/"best.pth", winner["model_sha256"])
        retain(cp, out/"best-resume.pt", winner["checkpoint"])
        longrun.publish(best=winner["epoch"], best_sha=winner["model_sha256"],
                        best_checkpoint=winner["checkpoint"], best_high=winner["high_notes"]["within_50_cents_pct"],
                        completed=epoch, epoch=epoch, pct=100*epoch/total)
    longrun.publish(status="done", message=f"微调 {total} 轮完成，盲听候选为 20+{longrun.state['best']} 轮")


def main():
    import msvcrt
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focus", action="store_true", help="同起点、同数据、优先取持续高音的独立分支")
    focus = parser.parse_args().focus
    folder, total, policy = (HERE/"高音取段", 6, "high") if focus else (HERE, TOTAL, "uniform")
    folder.mkdir(exist_ok=True)
    os.environ["RVC_SEGMENT_POLICY"]=policy
    with (HERE/"training.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        longrun.STATE = folder/"状态.json"
        longrun.TOTAL = total
        longrun.state = longrun.status()
        try:
            run(folder, total, policy)
        except BaseException as e:
            longrun.publish(status="error", message=str(e)[:350])
            raise


if __name__ == "__main__":
    main()
