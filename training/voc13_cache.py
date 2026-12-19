"""Collect the exact pre-vocoder inputs using each archived G song's original device."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
import torch
from assets import ROOT,digest
from training.guard11 import source,require,read,write,stamp,TITLES
from training import train11,selected11,thermal
from cover.articulated import Switches
from cover.performance import Controls

BASE=ROOT/"训练记录"/"架构13"
CACHE=ROOT/".cache"/"voc13"


def inputs(i):
    model,index,spec=selected11.resolve()
    src,x,row=source(i)
    guide=x.get("ref",x["guide"])
    frozen=read(src/"dry/G.json")
    identity=dict(input=digest(src/"source.json"),guide=stamp(guide),pitch=stamp(x["hz"]),
                  seed=2026,model_sha256=spec["weights"],index_sha256=spec["index"],
                  epoch=spec["epoch"],steps=spec["steps"],selection=spec["selection"])
    require(all(frozen[k]==v for k,v in identity.items()) and index==train11.data11.INDEX
            and digest(src/"dry/G.npy")==frozen["sha256"] and not frozen["disabled"]
            and frozen["plan"]["index_rate"]==.52 and row["plan"]["voice_semitones"]==7
            and row["plan"]["rvc_semitones"]==7 and row["plan"]["vocal_post_semitones"]==0,
            "与原 G 不一致")
    identity.update(device=frozen["device"],baseline=frozen["sha256"],cache_code=digest(Path(__file__)))
    return model,src,x,row,identity


class Captured(Exception):
    pass


@torch.inference_mode()
def collect(i):
    model,src,x,row,identity=inputs(i)
    device=identity["device"]
    dst=CACHE/str(i)
    dst.mkdir(exist_ok=True,parents=True)
    receipt=dst/"cache.json"
    if receipt.exists():
        require(read(receipt)["identity"]==identity,"来源变更")
        return
    torch.manual_seed(2026)
    loaded=train11.bundle(model,device)
    net=loaded[1]
    files={}
    state={}
    original=net.decode_detail
    def collect_vocoder(dec,z,film,speaker,osc,switch):
        state.update(osc=osc,film=film)
        raise Captured()
    def intercept(*args):
        z,hz,phone,lengths,speaker,acoustic,cues,controls,detail,initial,switch=args
        require(controls==Controls() and switch==Switches(),"非标准 G 参数")
        state.update(z=z,hz=hz,phone=phone,lengths=lengths,speaker=speaker,acoustic=acoustic,
                     cues=cues,detail=detail,initial=initial)
        try:
            original(*args)
            raise RuntimeError("未截获声码器")
        except Captured:
            path=dst/f"{len(files)}.pt"
            torch.save({k:v.cpu().contiguous().clone() for k,v in state.items()},path)
            files[path.name]=digest(path)
            state.clear()
        return z.new_zeros(1,1,hz.size(1)*400),None,None,None
    def progress(j,n):
        if device=="cuda":
            thermal.pause_if_hot(block=True)
        if j%5==0 or j==n:print(i,j,n,flush=True)
        if j==n:raise Captured()
    with patch.object(net,"vocoder",collect_vocoder),patch.object(net,"decode_detail",intercept):
        try:
            train11.synthesize(x["x"],x["hz"],row["cuts"],dict(row["plan"],synthesis_seed=2026),
                        device,.52,x.get("ref",x["guide"]),progress,loaded=loaded)
        except Captured:
            pass
    require(len(files)==len(row["cuts"])-1,"分块不全")
    write(receipt,dict(identity=identity,cuts=row["cuts"],files=files))
    print(TITLES[i],"缓存完成",device,flush=True)


def chunks(i,identity,device):
    folder=CACHE/str(i)
    entry=read(folder/"cache.json")
    require(entry["identity"]==identity,"缓存不匹配")
    cuts=entry["cuts"]
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        path=folder/f"{j}.pt"
        require(digest(path)==entry["files"][path.name],"分块已变化")
        yield j,a,b,torch.load(path,map_location=device,weights_only=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    for i in map(int,sys.argv[1:]):collect(i)
