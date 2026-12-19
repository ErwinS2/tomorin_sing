"""Reproduce the single-stage K master on each E435 stem and verify both prior arms."""
import sys
from pathlib import Path
import numpy as np
from training import mix11, transient11
from training.tri12 import TITLES, ARMS, path, check, read_dry, inputs, read, write, digest


def verify(i,r,identity,arm,plugins):
    f=path(i,"mix",arm)
    m=read(f.with_suffix(".json"))
    d=read(path(i,"dry",arm).with_suffix(".json"))
    check(m["source"]==identity["input"] and m["plugins"]==plugins
          and m["voice"]==d["sha256"] and m["band"]==r["files"]["band"]
          and m["test"]["passed"] and m["test"]["frames"]==r["n"] and m["test"]["dbtp"]<=-1.1
          and m["test"]["rebuild_error"]<=5e-7 and m["sha256"]==digest(f), "K mix mismatch: "+arm)
    mix11._chain(m["metrics"]["production"],None)


def render(i):
    x,r,_,identity=inputs(i)
    y,voice=read_dry(i,r,identity)
    plugins={k:digest(v) for k,v in transient11.PLUGINS.items()}
    for a in ARMS[:2]:
        verify(i,r,identity,a,plugins)
    out=path(i,"mix","E435")
    if not out.with_suffix(".json").exists():
        print(TITLES[i],"K start",flush=True)
        out.parent.mkdir(exist_ok=True)
        for z in x.values():
            z.setflags(write=False)
        master,_,info=mix11._print_mix(x,y,None)
        temp=out.with_suffix(".part.npy")
        np.save(temp,master,allow_pickle=False)
        temp.replace(out)
        write(out.with_suffix(".json"),dict(**info,source=identity["input"],plugins=plugins,
              band=r["files"]["band"],voice=voice["sha256"],sha256=digest(out),
              arm="E435",script=digest(Path(__file__))))
    verify(i,r,identity,"E435",plugins)
    print(TITLES[i],"K OK",read(out.with_suffix(".json"))["test"],flush=True)


if __name__=="__main__":
    for index in sys.argv[1:]:
        render(int(index))
