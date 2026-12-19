"""Produce the W/G pair from frozen decoder inputs, including raw a cappella controls."""
import sys,os
from pathlib import Path
import torch
import numpy as np
from assets import digest
from cover import air14_dual as dual,infer11
from training import guard11,thermal,selected11,train11,voc13_cache as cache
from training.air14_train import BASE,load,read,write
from training.guard11 import require


def data(key):
    if key.startswith("raw"):
        from training import air14_raw
        i=int(key[3:])
        x,row=air14_raw.load(i)
        ident=row["identity"]
        return None,x,row,ident,air14_raw.chunks(i,ident,"cuda"),row["title"]
    i=int(key)
    _,src,x,row,ident=cache.inputs(i)
    return src,x,row,ident,cache.chunks(i,ident,"cuda"),guard11.TITLES[i]


@torch.inference_mode()
def render(key,model,decoder):
    folder=BASE/key
    folder.mkdir(parents=True,exist_ok=True)
    src,x,row,identity,iterator,title=data(key)
    torch.backends.cudnn.allow_tf32=identity.get("device")=="cuda"
    torch.backends.cuda.matmul.allow_tf32=False
    guide=x.get("ref",x["guide"])
    hz,_=infer11.refine_pitch(x["x"],x["hz"])
    field=dual.Air(decoder,guide,hz,"cuda")
    print(title,"air",field.stats,flush=True)
    buffers=guard11.Parallel(model,row["cuts"])
    buffers.buffers={k:np.zeros(row["cuts"][-1]*400,dtype="f") for k in ("G","W")}
    for j,a,b,d in iterator:
        pair=dual.decode_pair(model,d,field,a)
        for k,wave in pair.items():buffers.push(k,wave)
        buffers.i+=1
        if j%5==0:
            thermal.pause_if_hot(block=True)
            print(key,j,len(row["cuts"])-1,flush=True)
    require(buffers.i==len(row["cuts"])-1,"分段数错误")
    proof=dict(identity=identity,shift=7,stats=field.stats,title=title,frames=row["n"],
               seconds=row["n"]/44100,versions={},code=digest(Path(dual.__file__)),
               decoder=digest(BASE/"air.pt"),render=digest(Path(__file__)))
    for k in ("G","W"):
        y,stats=guard11.finish(buffers.buffers.pop(k),guide,hz,x["hz"])
        require(len(y)==len(guide) and np.isfinite(y).all() and y.dtype==np.float32,"内容错误")
        if k=="G" and src:
            old=np.load(src/"dry/G.npy",mmap_mode="r")
            ratio=float(20*np.log10(np.linalg.norm(y-old)/np.linalg.norm(old)+1.e-15))
            err=float(abs(y-old).max())
            print("G replay",ratio,err,flush=True)
            require(ratio<-65. and err<.002,"与原 G 相差过大")
            proof.update(relative_db=ratio,max_error=err)
            proof["versions"][k]=digest(src/"dry/G.npy")
        else:
            guard11.save(folder,k,y,dict(arm=k,stats=stats,identity=identity,decoder=proof["decoder"],
                                         code=proof["code"]))
            proof["versions"][k]=digest(folder/(k+".npy"))
    write(folder/"整曲.json",proof)
    print(key,"ok",flush=True)


def paths(key):
    root=BASE/key
    proof=read(root/"整曲.json")
    src,x,_,identity,_,_=data(key)
    files={k:(src/"dry/G.npy" if k=="G" and src else root/(k+".npy")) for k in ("G","W")}
    require(proof["identity"]==identity and proof["code"]==digest(Path(dual.__file__))
            and proof["decoder"]==digest(BASE/"air.pt") and proof["render"]==digest(Path(__file__))
            and all(digest(f)==proof["versions"][k] for k,f in files.items()),"版本核验失败")
    return proof,files,x


if __name__=="__main__":
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(4)
    model=train11.bundle(selected11.resolve()[0],"cuda")[1]
    decoder=load("cuda")
    for key in sys.argv[1:]:render(key,model,decoder)
