"""Paired inference with frozen content, phase, latent sample, excitation and controls."""
from pathlib import Path
import os
import sys
from unittest.mock import patch
import numpy as np
import torch
from assets import digest
from cover import voc13,stage11 as g,infer11
from training import guard11,thermal,train11
from training.voc13_cache import (BASE,CACHE,inputs,chunks,read,write,Controls,Switches,require,TITLES)


def replay(net,d,logits):
    with patch.object(net,"vocoder",lambda *args:logits),patch.object(g,"excitation",lambda *args:d["osc"]):
        return net.decode_detail(d["z"],d["hz"],d["phone"],d["lengths"],d["speaker"],d["acoustic"],
                      d["cues"],Controls(),d["detail"],d["initial"],Switches())[0]


def logits_for(i,j,d,dec,rerun):
    args=dec,d["z"],d["film"],d["speaker"],d["osc"],Switches()
    folder=CACHE/str(i)
    path=folder/f"pair-{j}.pt"
    if rerun:
        proof=read(path.with_suffix(".json"))
        require(proof["sha256"]==digest(path) and proof["input"]==digest(folder/f"{j}.pt"),"声码器缓存不匹配")
        return torch.load(path,map_location="cuda",weights_only=True)
    raw=g.Voice11.vocoder(*args)
    balanced=voc13.forward(*args,variant="U")
    torch.save((raw.cpu(),balanced.cpu()),path)
    write(path.with_suffix(".json"),dict(input=digest(folder/f"{j}.pt"),sha256=digest(path)))
    return raw,balanced


@torch.inference_mode()
def render(i,net,rerun=False):
    _,src,x,row,identity=inputs(i)
    # Match the archive's arithmetic. CUDA TF32 is unsuitable for validating a CPU stem.
    torch.backends.cudnn.allow_tf32=identity["device"]=="cuda"
    torch.backends.cuda.matmul.allow_tf32=False
    require(read(BASE/str(i)/"逐层.json")["identity"]==identity,"消融输入不匹配")
    folder=BASE/str(i)
    keys=("V",) if rerun else ("G","U","V")
    buffers=guard11.Parallel(net,row["cuts"])
    buffers.buffers={k:np.zeros(row["cuts"][-1]*400,dtype="f") for k in keys}
    for j,a,b,d in chunks(i,identity,"cuda"):
        raw,balanced=logits_for(i,j,d,net.trunk.dec.base,rerun)
        protected=voc13.protected(raw,balanced,d["detail"])
        for k,tensor in zip(keys,(protected,) if rerun else (raw,balanced,protected)):
            wave=replay(net,d,tensor)
            buffers.push(k,wave)
        buffers.i+=1
        if j%4==0:
            print(TITLES[i],j,len(row["cuts"])-1,flush=True)
            thermal.pause_if_hot(block=True)
    refined,_=infer11.refine_pitch(x["x"],x["hz"])
    guide=x.get("ref",x["guide"])
    proof=dict(identity=identity,engine=digest(Path(voc13.__file__)),render=digest(Path(__file__)),
               cudnn_tf32=torch.backends.cudnn.allow_tf32,
               title=TITLES[i],seconds=row["n"]/44100,frames=row["n"],shift=7,versions={})
    if rerun:
        prev=read(folder/"整曲.json")
        require(prev["identity"]==identity and prev["relative_db"]<-65,"原对照与缓存不匹配")
        for k in ("G","U"):
            require(digest(folder/(k+".npy"))==prev["versions"][k],"原声码器输出发生变化")
            proof["versions"][k]=prev["versions"][k]
        proof.update(max_error=prev["max_error"],relative_db=prev["relative_db"],exact=prev["exact"],
                     previous_engine=prev["engine"])
    archived=np.load(src/"dry/G.npy",mmap_mode="r")
    for k in keys:
        y,stats=guard11.finish(buffers.buffers.pop(k),guide,refined,x["hz"])
        require(np.isfinite(y).all() and y.shape==archived.shape and y.dtype==np.float32,"干声格式异常")
        if k=="G":
            null=20*np.log10(np.linalg.norm(y-archived)/np.linalg.norm(archived)+1.e-15)
            maximum=float(np.max(abs(y-archived)))
            proof.update(max_error=maximum,relative_db=float(null),exact=maximum==0.)
            print(TITLES[i],"重放与归档残差 dB",null,maximum,flush=True)
            require(null<-65 and maximum<.002,"同权重重放相差过大，需切回原设备")
        guard11.save(folder,k,y,dict(arm=k,stats=stats,identity=identity,engine=proof["engine"]))
        proof["versions"][k]=digest(folder/(k+".npy"))
    write(folder/"整曲.json",proof)
    print(TITLES[i],"完成",flush=True)


if __name__=="__main__":
    from training import selected11
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(4)
    net=train11.bundle(selected11.resolve()[0],"cuda")[1]
    for a in sys.argv[1:]:
        if a.isdecimal():render(int(a),net,"--replay" in sys.argv)
