"""Resolve the shared singing model and the recorded retrieval index."""
import json
from pathlib import Path
from assets import ROOT, digest


def resolve(root=ROOT):
    base=Path(root)/"训练记录"/"架构11"
    seal=base/"选轮.json"
    if not seal.is_file():
        raise ValueError("缺少歌声模型选轮记录，请先安装配套权重。")
    selected=json.loads(seal.read_text("utf-8"))["mixed"]
    epoch=selected["epoch"]
    if selected["group"]!="mixed" or epoch not in (10,15,20,25,30) or selected["steps"]!=epoch*85:
        raise ValueError("歌声模型选轮不符合训练计划")
    model=base/"mixed"/"模型"/f"voice-{epoch}.pth"
    index=base.parent/"数据集10"/"voice.index"
    receipt=base/"mixed"/f"候选{epoch}.json"
    note=json.loads(receipt.read_text("utf-8"))
    if (digest(receipt)!=selected["receipt_sha256"] or note["steps"]!=selected["steps"]
        or note["epoch"]!=epoch or note["weights"]!=selected["sha256"]
        or digest(model)!=selected["sha256"] or digest(index)!=selected["index_sha256"]):
        raise ValueError("歌声模型权重、训练记录或真人索引与选轮不一致")
    for name in ("training/train11.py","cover/stage11.py","cover/infer11.py"):
        if digest(Path(root)/name)!=selected["code"][name]:
            raise ValueError("歌声模型推理代码已变化 "+name)
    spec=dict(experiment=11,epoch=epoch,steps=selected["steps"],conditioning="pitch",
              weights=selected["sha256"],index=selected["index_sha256"],selection=digest(seal),
              hold_passed=selected["check"]["passed"])
    return model,index,spec
