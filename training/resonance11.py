"""Frozen E spectral targets. The student never loads a generator, optimizer or FAISS state from E."""
import numpy as np
import torch
from assets import ROOT, local_voice, digest
from cover import stage06_infer, voice
from cover.articulated import Switches, details
from cover.conditions import acoustic_features
from cover.performance import Controls, pool
from cover.phase_source import frame_phase
from training import engine
from training.sources11 import BASE, read, write, freeze

BANK = BASE/"教师共鸣"
FEATURES = ROOT/"训练记录"/"数据集10"/"特征"/"train"
EDGES = (90, 320, 570, 900, 1370, 2050, 3100, 4700, 6800)


def timbre(magnitudes, hz):
    p = magnitudes.float().square()
    bins = [round(hz*engine.FFT/40000) for hz in EDGES]
    q = torch.stack([p[:,a:b].sum(1) for a,b in zip(bins,bins[1:])],1)
    q = pool(q, 7)
    # Fundamental relative to partials 2–4 and 5–8. Interpolate between frequency bins.
    at = hz[:,None,:] * torch.arange(1,9,device=hz.device)[None,:,None] * (engine.FFT/engine.SR)
    i = at.long().clamp(0,p.size(1)-2)
    partials = pool(torch.lerp(p.gather(1,i),p.gather(1,i+1),(at-i).clamp(0.,1.)),7)
    h1 = partials[:,:1]
    rest = torch.cat([partials[:,1:4].sum(1,keepdim=True),partials[:,4:].sum(1,keepdim=True)],1)
    balance = ((h1+1.e-5).log() - (rest+1.e-5).log()).clamp(-5,5)
    bands = ((q+1e-6).log() - (q.sum(1,keepdim=True)+1e-6).log()).clamp(-10,0)
    return torch.cat([bands, balance],1)


@torch.inference_mode()
def build():
    torch.set_num_threads(4)
    freeze()
    BANK.mkdir(parents=True,exist_ok=True)
    path = local_voice("stage06")[0]
    net, _ = stage06_infer.load_trained(path, "cpu")
    proof = dict(teacher=digest(path), code=digest(__file__), retrieval=0, bands=list(EDGES))
    window = torch.hann_window(engine.FFT)
    files = sorted(FEATURES.glob("T*.npz"))
    if len(files)!=174: raise ValueError("真人数量")
    tracks = {}
    for j, f in enumerate(files):
        out = BANK/(f.stem+".npy")
        record = out.with_suffix(".json")
        meta = dict(**proof, seed=5071+j, input=digest(f))
        if record.exists():
            if read(record) != dict(**meta,sha256=digest(out)): raise ValueError(record)
        else:
            with np.load(f,allow_pickle=False) as clip:
                w, hz, x, cues = (clip[k] for k in ("audio","f0","phone","cues"))
            t = torch.from_numpy
            h = t(hz)[None]
            torch.manual_seed(meta["seed"])
            result,_ = net.perform(t(x)[None],torch.tensor([len(hz)]),t(voice.quantize(hz))[None],h,
                torch.zeros(1,dtype=torch.long),acoustic=t(acoustic_features(w,40000,hz))[None],
                cues=t(cues)[None],controls=Controls(),noise_scale=.66666,
                detail=details(t(w)[None],h),initial=frame_phase(h),switch=Switches())
            target = timbre(engine._spectrum(result[:,0],window),h)[0].numpy()
            if not np.isfinite(target).all() or target.shape!=(len(EDGES)+1,len(hz)): raise ValueError(f)
            np.save(out,target,allow_pickle=False)
            write(record, dict(**meta, sha256=digest(out)))
        tracks[f.name]=read(record)
        if j%10==0: print("E",j+1,len(files),f.stem,flush=True)
    write(BANK/"教师.json",tracks)
    print("冻结 E 频谱完成",len(tracks),flush=True)


class Targets:
    def __init__(self):
        records = read(BANK/"教师.json")
        self.bank = {}
        teacher = digest(local_voice("stage06")[0])
        code = digest(__file__)
        if len(records)!=174: raise ValueError("教师清单不完整")
        for f in sorted(FEATURES.glob("T*.npz")):
            path = BANK/(f.stem+".npy")
            r = records[f.name]
            if (r["teacher"]!=teacher or r["code"]!=code or r["input"]!=digest(f)
                    or digest(path)!=r["sha256"]): raise ValueError(f)
            self.bank[f.name] = torch.from_numpy(np.load(path,allow_pickle=False))

    def batch(self, paths, b):
        targets = torch.zeros(len(paths),len(EDGES)+1,b.hz.size(1))
        use = torch.zeros(len(paths),1,1)
        for i,f in enumerate(paths):
            if f.name in self.bank:
                v = self.bank[f.name]
                targets[i,:,:v.size(1)] = v
                use[i]=1
        return targets.to(b.hz), use.to(b.hz)


if __name__=="__main__": build()
