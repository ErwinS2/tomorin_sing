"""Fixed-window decoder interventions. All variants see the same captured input."""
from pathlib import Path
import sys
import numpy as np
import torch
from assets import digest
from cover import voc13
from cover.articulated import Switches
from training import voc13_cache as cache,guard11,train11,thermal
from training.voc13_cache import BASE,read,write,require,TITLES

ARMS=["G"]+[f"{k}{j}" for k in "DA" for j in range(1,5)]


def points(i):
    ev=read(guard11.BASE/str(i)/"复核.json")["events"]
    rows=[e for e in ev if "flag" in e["G"]]
    return np.array([e["G"]["peak_frame"] for e in rows]),np.array([e["G"]["flag"] for e in rows])


def fft(pieces):
    return np.fft.rfft(pieces*np.hanning(pieces.shape[-1]))[:,:641]/pieces.shape[-1]


def from_wave(y,frames):
    x=y[frames[:,None]*441+np.arange(-882,882)]
    return fft(x if x.ndim==2 else x.mean(2))


def stats(z,mask):
    z=z[mask]
    n=len(z)
    bins=np.arange(z.shape[1])
    high=(bins>=160)&(bins<560)
    phase=z/np.maximum(np.abs(z),1.e-12)
    coherence=(np.abs(phase.sum(0))**2-n)/(n*(n-1))
    def ppc(select):
        return float(coherence[high&select].mean())
    energy=abs(z)**2
    def db(m):
        return 10*np.log10(energy[:,m].sum(1)+1.e-15)
    full=db((bins>=7)&(bins<560))
    return dict(count=n,grid=ppc((bins%4==0)&(bins%40!=0)),offset=ppc(bins%4==2),
                khz=ppc(bins%40==0),hf=float(np.mean(db(high)-full)),level=float(np.mean(full)))


def segment(data,at):
    # Center 40 ms of a 320 ms window, with 140 ms of history on each side.
    def take(x,scale):
        ix=at[:,None]*scale+torch.arange(-16*scale,16*scale,device=x.device)
        return x[0].T[ix].transpose(1,2).contiguous()
    return (take(data["z"],1),take(data["film"],1),data["speaker"].expand(len(at),-1,-1),
            take(data["osc"],400),Switches())


@torch.inference_mode()
def run(i,net,arms=ARMS):
    model,src,x,row,identity=cache.inputs(i)
    frames,hot=points(i)
    out=BASE/str(i)
    out.mkdir(parents=True,exist_ok=True)
    dec=net.trunk.dec.base
    picked={k:[] for k in arms}
    checked=False
    for j,a,b,data in cache.chunks(i,identity,"cuda"):
        coords=frames[(a<=frames)&(frames<b)]-max(0,a-4)+150
        for start in range(0,len(coords),12):
            at=torch.as_tensor(coords[start:start+12],device="cuda")
            args=segment(data,at)
            for k in arms:
                y=voc13.forward(dec,*args,variant=k)
                if k=="G" and not checked:
                    require(torch.equal(net.vocoder(dec,*args),y),"声码器没有复现")
                    checked=True
                picked[k].append(y[:,0,5600:7200].cpu().numpy())
        if j%4==0:
            thermal.pause_if_hot(block=True)
            print(i,j,flush=True)
    variants={k:fft(np.concatenate(v)) for k,v in picked.items()}
    require(all(len(z)==len(frames) for z in variants.values()),"位置遗漏")
    meta=dict(title=TITLES[i],identity=identity,frames=frames.tolist(),hot=hot.tolist(),
              code=digest(Path(voc13.__file__)),arms={})
    for k,z in variants.items():
        m=meta["arms"][k]=dict(all=stats(z,np.ones_like(hot)),flagged=stats(z,hot),other=stats(z,~hot))
        print(TITLES[i],k,*[round(v,5) for v in m["all"].values()],flush=True)
    write(out/"逐层.json",meta)
    np.savez(cache.CACHE/str(i)/"spectra.npz",**variants)


def pool():
    f=np.concatenate([points(i)[1] for i in range(4)])
    rows=[read(BASE/str(i)/"逐层.json") for i in range(4)]
    data={}
    for k in ARMS:
        v=np.concatenate([np.load(cache.CACHE/str(i)/"spectra.npz")[k] for i in range(4)])
        data[k]=dict(all=stats(v,np.ones_like(f)),flagged=stats(v,f),other=stats(v,~f))
    write(BASE/"四级诊断.json",data)
    for k,m in data.items():
        print(k,*[round(v,5) for v in m["all"].values()],"hot",round(m["flagged"]["grid"],5))


if __name__=="__main__":
    torch.set_num_threads(4)
    if sys.argv[1]=="pool":
        pool()
    else:
        net=train11.bundle(cache.selected11.resolve()[0],"cuda")[1]
        for song in sys.argv[1:]:
            run(int(song),net)
