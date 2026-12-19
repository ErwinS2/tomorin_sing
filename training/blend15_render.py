"""Paired W/X conversion at +7. Keep all modules except the power allocator identical."""
import sys,os
from pathlib import Path
from unittest.mock import patch
import torch
import numpy as np
from cover import blend15 as mix,air14_dual as dual,stage11,infer11
from training import air14_render as prev,guard11,thermal,selected11,train11,blend15_train
from training.blend15_base import BASE,W,SEAL,freeze,digest,read,write,require


@torch.inference_mode()
def render(key,model,air,mixer):
    out=BASE/key
    out.mkdir(parents=True,exist_ok=True)
    old=read(W/key/"整曲.json")
    _,x,row,identity,iterator,title=prev.data(key)
    require(identity==old["identity"] and old["shift"]==7,"W 输入变化")
    torch.backends.cudnn.allow_tf32=identity["device"]=="cuda"
    torch.backends.cuda.matmul.allow_tf32=False
    guide=x.get("ref",x["guide"])
    refined,_=infer11.refine_pitch(x["x"],x["hz"])
    field=dual.Air(air,guide,refined,"cuda")
    cond=mix.Guide(guide,refined,air,"cuda")
    buffers=guard11.Parallel(model,row["cuts"])
    buffers.buffers={k:np.zeros(row["cuts"][-1]*400,dtype="f") for k in ("W","X")}
    moves=[]
    for j,a,b,d in iterator:
        # Scoped capture only in this offline process. The archived W code
        # and its paired numerical control run unmodified, including tanh.
        original,tail=dual.fuse,stage11.silk_ab.soften_gaps
        add={}
        def capture(raw,hz,params,white):
            w=original(raw,hz,params,white)
            new,amount=mix.rebalance(w,hz,cond.span(a,hz.size(1)),mixer)
            offset=150+min(a,4)
            moves.append(amount[0,:,offset:offset+b-a].cpu().numpy())
            add["raw"]=new
            return w
        def finish(y,hz,gate):
            if "raw" in add:
                add["X"]=tail(stage11.ps.antialias_tanh(add.pop("raw")),hz,gate)
            return tail(y,hz,gate)
        with patch.object(dual,"fuse",capture),patch.object(stage11.silk_ab,"soften_gaps",finish):
            w=dual.decode_pair(model,d,field,a)["W"]
        buffers.push("W",w)
        buffers.push("X",add["X"])
        buffers.i+=1
        if j%6==0:
            print(title,j,len(row["cuts"])-1,flush=True)
            thermal.pause_if_hot(block=True)
    change=np.concatenate(moves,1)
    require(change.shape==(3,len(refined)) and np.isfinite(change).all(),"融合控制不完整")
    np.save(out/"变化.npy",change)
    rec=dict(identity=identity,shift=7,frames=old["frames"],title=title,seconds=old["seconds"],
             seal=digest(SEAL),engine=digest(Path(mix.__file__)),render=digest(Path(__file__)),
             weights=digest(blend15_train.PATH),versions={},control=digest(out/"变化.npy"))
    for k in ("W","X"):
        y,stats=guard11.finish(buffers.buffers.pop(k),guide,refined,x["hz"])
        require(len(y)==old["frames"] and np.isfinite(y).all(),"音频异常")
        orig=W/key/"W.npy"
        if k=="W":
            oldwave=np.load(orig,mmap_mode="r")
            mx=float(np.max(np.abs(y-oldwave)))
            rec["max_error"]=mx
            require(mx<.0001 and digest(orig)==old["versions"]["W"],"未能复现 W")
            rec["versions"][k]=digest(orig)
        else:
            guard11.save(out,k,y,dict(arm=k,identity=identity,weights=rec["weights"],stats=stats))
            rec["versions"][k]=digest(out/"X.npy")
    print(key,"W null",rec["max_error"],"control",np.percentile(abs(change),95,axis=1),flush=True)
    write(out/"整曲.json",rec)


def paths(key):
    rec=read(BASE/key/"整曲.json")
    _,inputs,_,identity,_,_=prev.data(key)
    files={"W":W/key/"W.npy","X":BASE/key/"X.npy"}
    require(rec["identity"]==identity and rec["engine"]==digest(Path(mix.__file__)) and
          rec["weights"]==digest(blend15_train.PATH) and rec["seal"]==digest(SEAL) and
          rec["render"]==digest(Path(__file__)) and all(digest(v)==rec["versions"][k] for k,v in files.items()),
          "W/X 比对记录已过期")
    return rec,files,inputs


if __name__=="__main__":
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(3)
    freeze()
    model=train11.bundle(selected11.resolve()[0],"cuda")[1]
    air=prev.load("cuda")
    mixer=blend15_train.load("cuda")
    for key in sys.argv[1:]:render(key,model,air,mixer)
