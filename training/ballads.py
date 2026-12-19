"""Blind, paired 2x2 evaluation on the new slow-song set. Never pick a checkpoint here."""
import msvcrt
import time
import torch

from assets import ROOT, digest, local_voice
from training.choose_mandarin import read, windows
from training.longrun import atomic
from training.mandarin import Session
from training.recover20 import EXPECTED

GROUP = "慢情歌对照"
MUSIC = ROOT/"输入"/GROUP
WORK = ROOT/"训练记录"/GROUP
STATE = WORK/"进度.json"
OUT = ROOT/"输出"/GROUP


def bundle():
    old, original = local_voice("selected")
    new, clean = local_voice("pure20")
    status = read(new.parent.parent/"状态.json")
    epoch = status["best"]
    if status["status"] != "done" or digest(old) != EXPECTED or status["base_model"] != EXPECTED:
        raise ValueError("模型还未就绪或基准变更")
    for m, i, e in [(old, original, 20), (new, clean, epoch)]:
        info = read(m.parent.parent/f"评估-{e}.json")
        if (info["model_sha256"], info["index_sha256"]) != (digest(m), digest(i)):
            raise ValueError("模型或索引未通过校验")
    paths = dict(selected=(old,original), control=(old,clean), tuned=(new,original), pure20=(new,clean))
    identity = {k: dict(label=("联合 20" if m==old else f"微调 20+{epoch}")
                         + (" · 原索引" if i==original else " · 净索引"),
                        model=digest(m), index=digest(i)) for k,(m,i) in paths.items()}
    return paths, identity


def main():
    WORK.mkdir(exist_ok=True)
    with (WORK/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        torch.set_num_threads(4)
        rows = read(MUSIC/"曲目.json")
        previous = read(MUSIC.parent/"华语对照"/"曲目.json")
        if len(rows)!=20 or any(len({s[k] for s in rows}) != 20 or
                {s[k] for s in rows} & {s[k] for s in previous} for k in ("title", "sha256")):
            raise ValueError("对照曲目数量不足或有重复")
        path = WORK/"选段.json"
        picks = read(path) if path.is_file() else {}
        for row in rows:
            if row["sha256"] not in picks:
                picks[row["sha256"]] = windows(row,MUSIC)
                atomic(path,picks)
        session = Session(bundle=bundle(), music=MUSIC, out=OUT, state=STATE)
        results = []
        for i, item in enumerate(rows, 1):
            results.append(session.render(item,picks[item["sha256"]],i))
            atomic(WORK/"实测.json", results)
        atomic(STATE, dict(index=len(rows),status="done",message="慢情歌四路对照完成",updated=time.time()))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("任务中断，保留已完成分轨和对照",str(e),flush=True)
        raise
