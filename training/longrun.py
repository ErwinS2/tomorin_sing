"""Resumable 60-epoch experiment with a single, verified browser model."""
from __future__ import annotations

import json
from pathlib import Path
import os
import re
import shutil
import time
import sys
import traceback

from assets import ROOT, digest, verified

HOME = ROOT/"训练记录"/"精训"
DATA = HOME/"特征"
OUT = HOME/"模型"
STATE = HOME/"状态.json"
BEST = OUT/"best.pth"
TOTAL = 60
BLOCK = 10


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), "utf8")
    for n in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if n == 5:
                raise
            time.sleep(.15)


def status():
    try:
        return json.loads(STATE.read_text("utf8"))
    except (ValueError, OSError):
        return {}


def publish(**changes):
    global state
    state.update(changes, updated=time.time())
    atomic(STATE, state)


class Progress:
    """Mirror to the log and update status at training batch boundaries."""
    def __init__(self, out):
        self.out = out

    def write(self, line):
        m = re.search(r"第 (\d+)/\d+ 轮 · (\d+)/(\d+) 条", line)
        if m:
            ep, seen, size = map(int, m.groups())
            frac = (ep-1 + seen/size)/TOTAL
            publish(epoch=ep, seen=seen, clips=size, pct=round(100*frac,2), message=line.strip())
        return self.out.write(line)

    def flush(self):
        self.out.flush()


def score(report):
    # Missing pitches count as failed frames. Tie-break with fewer gaps.
    h = report["high_notes"]
    return (h["within_50_cents_pct"], report["all_notes"]["within_50_cents_pct"],
            -h["longest_undetected_ms"], -report["envelope"]["high_notes"]["mean_db"])


def run():
    from contextlib import redirect_stdout
    import torch
    import faiss
    import numpy as np
    from train import require_features
    from training.engine import train
    from training.evaluate import evaluate
    from cover.voice import clean
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/".cache"/"numba"))
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    require_features(DATA)
    audit_sha=digest(DATA/"audit.json")
    plan_sha=digest(DATA/"plan.json")
    if state.get("audit",audit_sha)!=audit_sha or state.get("plan",plan_sha)!=plan_sha:
        raise RuntimeError("续训数据已变更")
    audit=json.loads((DATA/"audit.json").read_text("utf8"))
    plan=json.loads((DATA/"plan.json").read_text("utf8"))
    real,ai=[],[]
    for row,src in zip(audit,plan,strict=True):
        if row["split"]!="train":continue
        if src.get("sha256",row["sha256"])!=row["sha256"] or src.get("split","train")!=row["split"]:
            raise ValueError("训练来源标签不匹配")
        name=src.get("title",row["name"])+" "+row["name"]
        if any(title in name for title in ("茜","搁浅","擱淺","安静","安靜")):
            raise ValueError("保留曲目不能参与训练 "+name)
        origin=src["origin"]
        clips=[x["clip"] for x in row["fragments"] if x.get("clip")]
        if "AI" in origin.upper():ai.extend(clips)
        elif "真人" in origin:real.extend(clips)
        else:raise ValueError(origin)
    if not (real and ai):raise ValueError("需要同时包含净选真人和 AI 片段")
    print("真人片段",len(real),"AI 片段",len(ai),"仅真人参与检索",flush=True)
    publish(audit=audit_sha,plan=plan_sha,real=len(real),ai=len(ai),clips=len(real)+len(ai),
            started=state.get("started",time.time()),total=TOTAL,status="busy",
            message="构建纯真人检索索引",pid=os.getpid())
    OUT.mkdir(exist_ok=True)
    index=OUT/"voice.index"
    if not index.exists():
        faiss.omp_set_num_threads(4)
        idx=faiss.IndexFlatL2(768)
        for name in sorted(real):
            with np.load(DATA/"train"/name,allow_pickle=False) as item:
                x=np.ascontiguousarray(item["phone"][::2],dtype="f")
            if x.shape[1]!=768 or not np.isfinite(x).all():raise ValueError(name)
            idx.add(x)
        if idx.ntotal<8:raise ValueError("真人索引过小")
        tmp=index.with_suffix(".index.part")
        faiss.serialize_index(idx).tofile(tmp)
        tmp.replace(index)
        print("真人索引",idx.ntotal,flush=True)
        del idx
    ref=ROOT/"训练素材"/"分离"/"茜-双模型.wav"
    ref_sha,index_sha=digest(ref),digest(index)
    reports=[]
    gap=False
    for epoch in range(BLOCK,TOTAL+1,BLOCK):
        record=HOME/f"评估-{epoch}.json"
        if not record.exists():
            gap=True
            continue
        data=json.loads(record.read_text("utf8"))
        if gap or (data["epoch"],data["dataset_sha256"],data["source_sha256"],data["index_sha256"]) != (
                epoch,audit_sha,ref_sha,index_sha):
            raise ValueError("历史评估文件或验证数据不匹配")
        reports.append(data)

    def select_best():
        winner=max(reports,key=score)
        if not BEST.exists() or digest(BEST)!=winner["model_sha256"]:
            candidate=OUT/"voice.pth"
            if not candidate.is_file() or digest(candidate)!=winner["model_sha256"]:
                raise ValueError("最优权重与记录不符")
            temp=BEST.with_suffix(".pth.part")
            shutil.copyfile(candidate,temp)
            if digest(temp)!=winner["model_sha256"]:raise ValueError("模型校验失败")
            temp.replace(BEST)
        epoch=reports[-1]["epoch"]
        print("验证",epoch,reports[-1]["high_notes"],"保留",winner["epoch"],flush=True)
        publish(best=winner["epoch"],best_sha=winner["model_sha256"],epoch=epoch,
            best_high=winner['high_notes']['within_50_cents_pct'],completed=epoch,pct=round(100*epoch/TOTAL,2))

    if state.get("completed",0) > (reports[-1]["epoch"] if reports else 0):
        raise ValueError("历史评估记录不完整")
    if reports:
        select_best()
        if not (OUT/"resume.pt").exists() and reports[-1]["epoch"]<TOTAL:
            raise ValueError("缺少续训断点")
    for epoch in range(BLOCK,TOTAL+1,BLOCK):
        record=HOME/f"评估-{epoch}.json"
        if record.exists():
            continue
        else:
            publish(message=f"训练至第 {epoch} 轮")
            with redirect_stdout(Progress(sys.stdout)):
                candidate=train(DATA,OUT,verified("pretrained_v2/f0G40k.pth"),
                    verified("pretrained_v2/f0D40k.pth"),epochs=epoch,batch_size=2,
                    save_every=5,device="cuda",resume=(OUT/"resume.pt").exists())
            clean()
            publish(message=f"第 {epoch} 轮 · 正在验证《茜》")
            report=evaluate(ref,candidate,index,"cuda",.52)
            report["epoch"]=epoch
            report["dataset_sha256"]=audit_sha
            clean()
            atomic(record,report)
        reports.append(report)
        select_best()
    publish(status="done",message=f"已完成 {TOTAL} 轮，保留第 {state['best']} 轮")
    print(state["message"],flush=True)


if __name__=="__main__":
    import msvcrt
    if not (DATA/"READY").is_file():
        raise SystemExit("净选特征未就绪")
    with (HOME/"training.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        state=status()
        try:
            run()
        except BaseException as e:
            publish(status="error",message=str(e)[:350])
            traceback.print_exc()
            sys.exit(1)
