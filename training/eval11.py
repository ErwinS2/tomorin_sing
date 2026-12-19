"""CPU-only paired checkpoint validation for G. Run from workspace via python -m training.eval11.

verify                    full dataset audit and E preflight
hold mixed 10 [path]      one checkpoint; replace mixed with real for the control
pending                   score all available checkpoints, one at a time
select                    seal selection after ten valid reports
full                      paired evaluation of the two complete songs, no selection
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")

import numpy as np
import soundfile as sf
import torch

from assets import ROOT, digest, local_voice, verified
from cover import stage06_infer as E, voice, voiced_motion
from cover.voice_body import lift_voice
from training import data11 as dataset, hold07, quality11 as q, sources11 as src
from training.p0_holdout import encode, occupied, read, relative, require

BASE = src.BASE
OUT = BASE/"留出评分"
RULES = BASE/"评分标准.md"
RULES_HASH = "30812edd7cc75b7a5e4559ff891af1cf94cf2e4008cc59ade25cb1962a6fd462"
DATA = dataset.PLAN.parents[1]
SEAL = BASE/"选轮.json"
EPOCHS = (10,15,20,25,30)
ARMS = ("real", "mixed")
SEED = 2026


def _hash(row):
    return sha256(encode(row)).hexdigest()


def write(path, row, *, freeze=False):
    if freeze and path.is_file():
        require(read(path) == row, "封存结果已改变 "+relative(path))
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(encode(row))
    tmp.replace(path)


def inputs(audit=False):
    torch.set_num_threads(2)
    preset = src.freeze()["voice"]
    require(digest(RULES) == RULES_HASH and preset["epoch"] == 20, "评分规则或基准变动")
    meta = DATA/"特征/核验.json"
    require(digest(meta) == "e6339356b1acabba3eb8883a8425388618903ed6dd8114f115cdc63936c6d4eb",
            "数据集 10 核验摘要变动")
    record = read(meta)
    for key, path in (("selection_sha256",DATA/"入选.json"), ("plan_sha256",dataset.PLAN),
                      ("index_sha256",dataset.INDEX)):
        require(digest(path) == record[key], f"训练数据指纹变动 {key}")
    require(all(record[k] == v for k,v in dataset.EXPECTED.items()), "数据集版本或索引错误")
    refs = hold07.references()
    if audit:
        rows, songs = dataset.review()  # verifies waveforms, features, labels and every indexed vector
    else:
        rows = read(dataset.PLAN)
        songs = dataset.check_holdout(rows)
    require(not occupied(refs) & occupied(songs) and
            not occupied(read(DATA/"入选.json")) & occupied(refs+songs), "留出或目标曲污染")
    require([r["sha256"] for r in songs] == list(src.HASHES) and
            all(digest(ROOT/r["path"]) == r["sha256"] for r in refs), "留出或整曲指纹错误")
    files = ["training/"+s+".py" for s in
             ("eval11","quality11","hold07","scores07","p0_metrics","register10","p0_holdout")]
    files.append("cover/voiced_motion.py")
    env = dict(torch=str(torch.__version__), numpy=np.__version__, threads=2)
    stamp = dict(settings=dict(device="cpu",rate=.52,seed=SEED,lift=True,shifts=[0,7]),
                 rules=RULES_HASH, files={s:digest(ROOT/s) for s in files},
                 data={k:record[k] for k in dataset.EXPECTED}, audit=digest(meta),
                 baseline=digest(BASE/"基准.json"), references=_hash(refs), versions=env)
    return refs, stamp


def checkpoint(group, epoch):
    require(group in ARMS and epoch in EPOCHS, "仅接受配对组的预定轮次")
    return BASE/group/"模型"/f"voice-{epoch}.pth"


def _receipt(group, epoch, weights):
    home = BASE/group
    config = home/"训练配置.json"
    proof = home/f"候选{epoch}.json"
    cfg, note = read(config), read(proof)
    is_real = group == "real"
    config_hash = digest(config)
    require(note["epoch"] == epoch and note["steps"] == epoch*85 and
            note["weights"] == weights and note["config_sha"] == config_hash, "候选收据不匹配")
    require(cfg["group"] == group and cfg["real_only"] == is_real and cfg["parent"] is None
            and cfg["clips"] == (174 if is_real else 253) and cfg["data10"] == dataset.EXPECTED
            and cfg["index"] == dataset.EXPECTED["index_sha256"] and cfg["audit"] == digest(dataset.MANIFEST)
            and cfg["exports"] == list(EPOCHS) and cfg["epochs"] == 30 and cfg["seed"] == SEED
            and cfg["draws"] == 255 and cfg["batch"] == 3, "训练起点、数据或步数不符合约定")
    for key, model in (("generator","f0G40k.pth"), ("discriminator","f0D40k.pth")):
        require(cfg[key] == digest(verified("pretrained_v2/"+model)), "通用底模指纹异常 "+key)
    progress = read(home/"进度.json")[:epoch]
    require(len(progress) == epoch and all(x["epoch"] == j and x["steps"] == j*85 and
            x["coverage"]["draws"] == j*255 for j,x in enumerate(progress,1)), "训练进度不连续")
    return dict(receipt_sha256=digest(proof),config_sha256=config_hash,progress_sha256=_hash(progress))


def _spec(group, epoch, path=None):
    if group == "E":
        model, index = local_voice("stage06")
        preset = read(BASE/"基准.json")["voice"]
        return dict(group=group,epoch=20,steps=preset["steps"],path=relative(model),
                    sha256=preset["weights"],index=relative(index),index_sha256=preset["index"])
    target = checkpoint(group, epoch)
    require(path is None or Path(path).resolve() == target.resolve(), "检查点路径与组别、轮次不一致")
    weights = digest(target)
    code = ("training/train11.py", "cover/stage11.py", "cover/infer11.py")
    return dict(group=group, epoch=epoch, steps=85*epoch, path=relative(target), sha256=weights,
                index=relative(dataset.INDEX), index_sha256=dataset.EXPECTED["index_sha256"],
                code={p:digest(ROOT/p) for p in code}, **_receipt(group,epoch,weights))


def _model(spec):
    if spec["group"] == "E":
        return E.bundle(*local_voice("stage06"),"cpu"), E.synthesize
    from training import train11
    model = ROOT/spec["path"]
    state = torch.load(model,map_location="cpu",weights_only=True)
    require(all(state[k] == spec[k] for k in ("epoch","steps","group")), "权重元数据不符")
    del state
    return train11.bundle(model,"cpu"), train11.synthesize


def _analyze(refs):
    from vendor.rvc.rmvpe import RMVPE
    rmvpe = RMVPE(str(verified("rmvpe.pt")),False,device="cpu")
    clips = []
    for row in refs:
        guide, sr = sf.read(ROOT/row["path"],dtype="float32",always_2d=True)
        require(sr == 44100 and guide.shape == (round(sr*row["duration"]),2), "留出音轨变动")
        x,hz,cuts,plan = voice.analyze(guide,"cpu",0,pitch_model=rmvpe)
        require(plan["rvc_semitones"] == plan["vocal_post_semitones"] == 0, "原调未固定")
        panels = {step:q.prepare(guide,hz,step) for step in (0,7)}
        clips.append((row, guide, x, hz, cuts, plan, panels))
    return clips


@torch.inference_mode()
def _run(refs, spec):
    torch.manual_seed(SEED)
    clips = _analyze(refs)
    loaded, synthesize = _model(spec)
    rows = []
    require(loaded[2] == 40000 and loaded[3] is not None and not loaded[1].training,
            "要求 40 kHz 推理模型与真人检索库")
    for row, guide, x, hz, cuts, plan, panels in clips:
        for step, panel in panels.items():
            target = dict(plan,rvc_semitones=step,voice_semitones=step,backing_semitones=step,
                          vocal_post_semitones=0,retrieval_mode="base",phrasing=False,
                          synthesis_seed=SEED,noise_scale=.66666)
            if spec["group"] == "E":
                voiced_motion.configure(loaded,target,"legacy")
            raw = synthesize(x,hz,cuts,target,"cpu",.52,guide,lambda *_:None,loaded=loaded)
            require(target["index_rate"] == .52 and raw.shape == (len(guide),), "检索或时间轴不匹配")
            dry = lift_voice(raw,hz,enabled=True)
            result = q.evaluate(panel,dry)
            rows.append(dict(id=row["id"],title=row["title"],source_sha256=row["source_sha256"],
                             sha256=row["sha256"],shift=step,**result))
        print(spec["group"], spec["epoch"], row["id"], "0/+7",flush=True)
    require(digest(ROOT/spec["path"]) == spec["sha256"], "评估期间检查点变动")
    return rows


def _file(group, epoch):
    return OUT/("E.json" if group=="E" else f"{group}-{epoch}.json")


def _read(spec, stamp):
    row = read(_file(spec["group"],spec["epoch"]))
    check = row.pop("integrity")
    require(_hash(row) == check and row["stamp"] == stamp and row["model"] == spec and
            row["summary"] == q.summary(row["clips"]), "留出评分缓存无效，需按原条件重跑")
    return row


def hold(group, epoch, path=None, *, prepared=None, force=False):
    refs, stamp = inputs() if prepared is None else prepared
    spec = _spec(group,epoch,path)
    out = _file(group,epoch)
    if out.is_file() and not force:
        return _read(spec,stamp)
    if group != "E":
        _read(_spec("E",20),stamp)
    clips = _run(refs,spec)
    row = dict(stamp=stamp,model=spec,clips=clips,summary=q.summary(clips))
    write(out,dict(**row,integrity=_hash(row)),freeze=SEAL.exists())
    print(group, epoch, f'{row["summary"]["score"]:.4f}', row["summary"]["onsets"],flush=True)
    return row


def verify(force=False):
    prepared = inputs(audit=True)
    print("数据集 10 核验通过", prepared[1]["data"], flush=True)
    return hold("E",20,prepared=prepared,force=force)


def rank(rows):
    """Eligible epochs first, then fewer failed gates, higher score, earlier epoch."""
    require(len(rows)==len(EPOCHS) and {x["epoch"] for x in rows}==set(EPOCHS), "检查点不完整")
    return min(rows,key=lambda r:(len(r["check"]["reasons"]),-r["summary"]["score"],r["epoch"]))


def selection(stamp):
    baseline = _read(_spec("E",20),stamp)
    result = dict(stamp=stamp, E=dict(**baseline["model"],summary=baseline["summary"]),
                  reports={"E":digest(_file("E",20))}, candidates={})
    seen = {baseline["model"]["sha256"]}
    for group in ARMS:
        candidates = []
        for epoch in EPOCHS:
            spec = _spec(group,epoch)
            require(spec["sha256"] not in seen, "检查点重复")
            seen.add(spec["sha256"])
            row = _read(spec,stamp)
            for a,b in zip(baseline["clips"],row["clips"],strict=True):
                require(all(a[k]==b[k] for k in ("id","source_sha256","sha256","shift")), "留出不配对")
                q.comparable(a,b)
            result["reports"][f"{group}-{epoch}"] = digest(_file(group,epoch))
            candidates.append(dict(**spec,summary=row["summary"],
                                   check=q.hold_check(baseline["summary"],row["summary"])))
        result["candidates"][group] = candidates
        result[group] = rank(candidates)
    result["same_step"] = []
    for a,b in zip(result["candidates"]["real"],result["candidates"]["mixed"],strict=True):
        require(a["steps"]==b["steps"] and a["code"]==b["code"], "两组训练步数或代码不一致")
        x,y = a["summary"],b["summary"]
        result["same_step"].append(dict(epoch=a["epoch"],steps=a["steps"],delta=y["score"]-x["score"],
              points=q.legacy._diff(x["points"],y["points"]),errors=q.legacy._diff(x["errors"],y["errors"]),
              onsets=q.legacy._diff(x["onsets"],y["onsets"])))
    return result


def select():
    row = selection(inputs()[1])
    write(SEAL,row,freeze=True)
    from training.report11 import selection_text
    (BASE/"选轮.md").write_text(selection_text(row),encoding="utf-8")
    for group in ARMS:
        print(group,row[group]["epoch"],row[group]["summary"]["score"],row[group]["check"])
    return row


def full():
    from training.report11 import full_report
    saved = read(SEAL)
    require(saved == selection(inputs()[1]), "权重、留出、选轮报告或代码已改变")
    return full_report(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode",required=True)
    for name in ("verify","hold","pending"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--force",action="store_true")
        if name == "hold":
            cmd.add_argument("group",choices=ARMS)
            cmd.add_argument("epoch",type=int,choices=EPOCHS)
            cmd.add_argument("path",type=Path,nargs="?")
    for name in ("select","full"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.force)
    elif args.mode == "hold":
        hold(args.group,args.epoch,args.path,force=args.force)
    elif args.mode == "pending":
        prepared = inputs()
        for epoch in EPOCHS:
            for group in ARMS:
                if (BASE/group/f"候选{epoch}.json").is_file():
                    hold(group,epoch,prepared=prepared,force=args.force)
    elif args.mode == "select":
        select()
    elif args.mode == "full":
        full()


if __name__ == "__main__":
    main()
