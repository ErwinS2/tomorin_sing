"""One extra, explicitly separate experiment after the factorial test."""
from pathlib import Path
import argparse
import numpy as np
from cover import guard11_edge as edge
from training.guard11 import source, BASE, read, write, require, digest, save, TITLES
from training.guard11_metrics import analyze


def render(i):
    folder = BASE/str(i)
    _,x,row = source(i)
    record = read(folder/"对齐.json")
    parent = "G"
    if (folder/"T.json").exists() and read(folder/"T.json")["parent"]=="PN":
        previous = read(folder/"复核.json")
        write(folder/"双项叠加局部降噪试验.json",dict(info=read(folder/"T.json"),stats=previous["stats"]))
    path = folder/(parent+".npy")
    require(record["files"][parent]==digest(path) and record["shift"]==7,"输入已改变")
    dry = np.load(path,allow_pickle=False)
    y,stats = edge.reduce(dry,x.get("ref",x["guide"]),x["hz"],7)
    require(y.shape==dry.shape==(row["n"],) and y.dtype==dry.dtype==np.float32,"时间轴不匹配")
    print(TITLES[i],"T", stats,flush=True)
    save(folder,"T",y,dict(parent=parent,input=digest(path),stats=stats,
                           algorithm=digest(Path(edge.__file__)),shift=7))
    analyze(i,extra=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",type=int,nargs="+",choices=range(4))
    for i in p.parse_args().ids:
        render(i)
