"""Secondary diagnostic. Measure coherence on stationary grid lines between events."""
import numpy as np
from pathlib import Path
from training.air14_score import BASE,read,write
from training import air14_metrics as m
from training.voc13_probe import from_wave,stats

def audit():
    pooled=[]
    for i in range(4):
        folder=BASE/str(i)
        before=BASE.parent/"架构11"/("加测" if i>1 else "")/str(i%2)
        r=read(folder/"气流.json")
        fs=[e for e in r["events"]]
        # One predetermined time per event. Compare electrical regularity on 4–14 kHz bins.
        frames=np.asarray([round(e["time_s"]*100) for e in fs])
        def fetch(path):return from_wave(np.load(path,mmap_mode="r"),frames)
        pooled.append(dict(G=fetch(before/"dry/G.npy"),W=fetch(folder/"W.npy"),
                           guide=fetch((before if i<2 else BASE.parent/"架构07"/str(i%2))/"guide.npy"),events=fs))
    allrows=sum([r["events"] for r in pooled],[])
    result={}
    for kind in ("all",*m.KINDS):
        mask=np.asarray([kind=="all" or e["kind"]==kind for e in allrows])
        rec=result[kind]={}
        for k in ("G","W","guide"):
            z=np.concatenate([r[k] for r in pooled])
            p=rec[k]=stats(z,mask)
            print(kind,k,p["count"],*[round(p[key],5) for key in ("grid","khz","offset","hf")])
        events=[e for e,v in zip(allrows,mask) if v]
        for k in ("peak_repeat","peak_line_db","peak_edge_rise_db","air_delta_db"):
            d=[e["arms"]["W"][k]-e["arms"]["G"][k] for e in events if e["arms"]["G"][k] is not None]
            if d:rec[k]=dict(lower=sum(a<0 for a in d),n=len(d),median=float(np.median(d)))
    raw={}
    for i,region in [(0,(46,138)),(1,(459,487))]:
        folder=BASE/("raw"+str(i))
        orig=BASE.parents[1]/".cache/air14/raw"/str(i)
        h=np.load(orig/"hz.npy")
        xs=dict(guide=np.load(orig/"guide.npy").mean(1),G=np.load(folder/"G.npy"),W=np.load(folder/"W.npy"))
        vals=raw[str(i)]={}
        for k,y in xs.items():
            f=m._features(y,h*(1 if k=="guide" else 2**(7/12)))
            vals[k]={j:float(np.median(t[slice(*region)])) for j,t in f.items()}
        print(i,"raw",[[k,round(t["line"],2),round(t["repeat"],3)] for k,t in vals.items()])
    cross=[]
    def unit(rec,k):
        keep=np.array([event["kind"]=="inhale" for event in rec["events"]])
        z=rec[k][keep,160:560:4]
        return z/np.maximum(abs(z),1.e-12)
    for i,rec in enumerate(pooled):
        phase=np.concatenate([unit(group,"G") for j,group in enumerate(pooled) if i!=j]).mean(0)
        ref=phase.conj()/np.maximum(abs(phase),1.e-12)
        rows={k:(unit(rec,k)*ref).real.mean(1) for k in ("G","W","guide")}
        cross.append(dict(song=i,count=len(rows["G"]),lower=int((rows["G"]>rows["W"]).sum()),
                       means={k:float(v.mean()) for k,v in rows.items()}))
    write(BASE/"相位复核.json",dict(full=result,raw=raw,leave_one_song_out=cross))
if __name__=="__main__":audit()
