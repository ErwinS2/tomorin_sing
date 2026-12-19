"""Train a high-register branch from the intact epoch 60 checkpoint."""
from __future__ import annotations

import os
import json
import time
import shutil
import sys
from contextlib import redirect_stdout
from train import ROOT, require_features, index_features
from assets import digest
from training import longrun

HOME=ROOT/"训练记录"/"高音增补"
PARENT=ROOT/"训练记录"/"精训"/"模型"/"resume.pt"
PARENT_SHA="5ee14ffd81ada382664dc5fe6bf5880d56090d844f3d1010e00df1f569e68142"
DATA=HOME/"特征"
OUT=HOME/"模型"
TOTAL=12
BLOCK=4

def read(file):
    return json.loads(file.read_text("utf8"))


def main():
    import msvcrt
    import torch
    from training.engine import train
    from training.evaluate import evaluate
    from cover.voice import clean
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError("需要 CUDA")
    require_features(DATA)
    ref=ROOT/"训练素材"/"分离"/"茜-双模型.wav"
    digest_ref=digest(ref)
    if digest(PARENT)!=PARENT_SHA:raise ValueError("精训断点不匹配")
    audit=read(DATA/"audit.json")
    plan=read(DATA/"plan.json")
    for row,src in zip(audit,plan,strict=True):
        if row["sha256"]!=src["sha256"] or row["sha256"]==digest_ref or any(
            s in src.get("title","") for s in ("安静","安靜","茜","搁浅","擱淺")):
            raise ValueError("训练来源或划分有误")
    with (HOME/"training.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        longrun.STATE=HOME/"状态.json"
        longrun.TOTAL=TOTAL
        longrun.state=longrun.status()
        s=longrun.state
        stamp=dict(audit=digest(DATA/"audit.json"),plan=digest(DATA/"plan.json"),source=digest_ref,parent=PARENT_SHA)
        if any(s.get(k,v)!=v for k,v in stamp.items()):raise ValueError("续训数据或来源已变更")
        ai=sum(a["clips"] for a,p in zip(audit,plan) if "AI" in p["origin"])
        clips=sum(a["clips"] for a in audit)
        assert (clips,ai)==(212,9)
        longrun.publish(**stamp,real=clips-ai,ai=ai,clips=clips,status="busy",total=TOTAL,
                        base=60,started=s.get("started",time.time()),pid=os.getpid(),message="核对高音增补检索库")
        try:
            OUT.mkdir(exist_ok=True)
            idx=OUT/"voice.index"
            if not idx.exists():index_features(DATA,OUT)
            idx_hash=digest(idx)
            reports=[]
            best=OUT/"best.pth"
            for epoch in range(BLOCK,TOTAL+1,BLOCK):
                record=HOME/f"评估-{epoch}.json"
                if not record.exists():
                    resume=(OUT/"resume.pt").exists()
                    if not resume and epoch>BLOCK:raise ValueError("缺少续训断点")
                    longrun.publish(message=f"从第 60 轮继续，增补至第 {epoch} 轮")
                    with redirect_stdout(longrun.Progress(sys.stdout)):
                        model=train(DATA,OUT,None,None,epochs=epoch,batch_size=2,
                                    save_every=2,device="cuda",resume=resume,
                                    initialize_from=None if resume else PARENT)
                    clean()
                    longrun.publish(message=f"增补 {epoch} 轮 · 验证《茜》")
                    r=evaluate(ref,model,idx,"cuda",.52)
                    clean()
                    r.update(epoch=epoch,base_epoch=60,dataset_sha256=stamp["audit"])
                    longrun.atomic(record,r)
                r=read(record)
                if (r["epoch"],r["source_sha256"],r["dataset_sha256"],r["index_sha256"])!=(
                        epoch,stamp["source"],stamp["audit"],idx_hash):raise ValueError("评估数据不一致")
                reports.append(r)
                winner=max(reports,key=longrun.score)
                if not best.exists() or digest(best)!=winner["model_sha256"]:
                    current=OUT/"voice.pth"
                    if digest(current)!=winner["model_sha256"]:raise ValueError("候选权重不匹配")
                    tmp=OUT/"best.pth.part"
                    shutil.copyfile(current,tmp)
                    if digest(tmp)!=winner["model_sha256"]:raise ValueError("复制失败")
                    tmp.replace(best)
                longrun.publish(best=winner["epoch"],best_sha=winner["model_sha256"],
                    best_high=winner["high_notes"]["within_50_cents_pct"],epoch=epoch,
                    completed=epoch,pct=round(epoch*100/TOTAL,2))
                print(epoch,r["high_notes"],"保留",winner["epoch"],flush=True)
            longrun.publish(status="done",message=f"增补 {TOTAL} 轮已完成")
        except BaseException as error:
            longrun.publish(status="error",message=str(error)[:300])
            raise


if __name__=="__main__":
    main()
