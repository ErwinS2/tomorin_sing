"""Additional G regression pair. Use the original engine without editing the frozen score or mix code."""
import argparse
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1")

from assets import digest
from training import extra11 as tracks, eval11, mixed11, mix11, report11, publish11
from training.sources07 import read,write,BASE as PREVIOUS
from training.p0_holdout import require

BASE=tracks.BASE


@contextmanager
def regression_paths():
    """Route only this CLI invocation's folder, input loader and titles. Metrics are unchanged."""
    with ExitStack() as stack:
        for module in (mix11,report11,publish11):
            stack.enter_context(patch.object(module,"src",tracks))
        for module in (report11,publish11):
            stack.enter_context(patch.object(module,"BASE",BASE))
        stack.enter_context(patch.object(publish11,"AUDITION",BASE/"试听"))
        yield


def baseline(i):
    """Preserve the actual historical mix samples and certify them against current E/J/K."""
    folder,x,voice,proof=mix11._checked_input(i,"E")
    old=PREVIOUS/str(i)/"mix"
    row=read(old/"E.json")
    require(all(row[k]==proof[k] for k in ("voice","band","source","plugins"))
            and row["sha256"]==digest(old/"E.npy"),"历史 E 混音或处理链与当前整曲不符")
    require(row["test"]["frames"]==len(voice) and row["test"]["passed"],"E 技术验收未通过")
    mix11._chain(row["metrics"]["production"],None)
    tracks.copy_verified(old/"E.npy",folder/"E.npy")
    row.update(proof,arm="E",origin=digest(old/"E.json"),rendered_by="training.final07",reused=True)
    write(folder/"E.json",row)
    mix11._verify(folder,["E"],proof,len(voice))
    print(tracks.NAMES[i],"E dry + J + K",row["sha256"][:16],flush=True)


def describe(report):
    # The frozen two-song template includes fixed column labels and old-gate names.
    text=report11.full_text(report)
    text=text.replace("搁浅",tracks.NAMES[0]).replace("普通朋友",tracks.NAMES[1])
    text=text.replace("# G 版干声整曲验收",
        "# G 版回归曲干声验收\n\n复用架构 07 的两首整曲、导唱、时间轴及 E 基准。"
        "这些歌曾参与推理保护与双级压缩试验，仅供回归检查，不计入原有两曲验收。")
    text=text.replace("详见[预先冻结的标准](评分标准.md)","详见[原两曲的预设标准](../评分标准.md)")
    text=text.replace("尚需独立验证混音与主观听感。","混音检查另列，听感需通过盲听判断。")
    text=text.replace("选轮对照](选轮.md)","选轮对照](../选轮.md)")
    (BASE/"整曲评分.md").write_text(text,encoding="utf8")
    for i in (0,1):
        path=BASE/str(i)/"mix/双级压缩.md"
        if path.exists():
            body=path.read_text(encoding="utf8").replace("](../../双级压缩/历史试验.md)","](../../../双级压缩/历史试验.md)")
            path.write_text(body,encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["baseline","score","mix","publish","verify"])
    p.add_argument("i",nargs="?",type=int,choices=(0,1))
    args=p.parse_args()
    tracks.freeze()
    selected=read(BASE/"选轮.json")
    require(selected==mixed11.selection(eval11.inputs()[1]),"G 的冻结选轮不一致")
    with regression_paths():
        if args.task=="baseline":
            for i in (0,1):
                baseline(i)
        elif args.task=="score":
            describe(report11.full_report(selected))
        elif args.task=="mix":
            require(args.i in (0,1),"需要歌曲序号")
            out=mix11.mix(args.i,"G")
            print("双压",out["G2"]["compression"]["passed"],flush=True)
        else:
            data=publish11.publish() if args.task=="publish" else publish11.verify()
            if args.task=="publish": describe(read(BASE/"整曲评分.json"))
            print("技术验收通过",len(data),"组",sum(len(x["versions"]) for x in data.values()),"文件")
            print("综合门槛",data["0/dry"]["status"]["accepted"])


if __name__=="__main__": main()
