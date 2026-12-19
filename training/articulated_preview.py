"""Matched frozen check: D+attack vs. analytical priors in arch 06. Same old compressor."""
import argparse
from dataclasses import asdict
import numpy as np
import soundfile as sf
from assets import ROOT,digest
from cover.articulated_infer import upgrade,Binding,Switches
from training import onset_ablation as ab,phase4_render as prev
from training.phase4_metrics import outlines,attack_windows,measures,spikes


def compare(loaded,voice,base,cache,switch,seed):
    guide,x,hz,cuts,plan=base
    wrapper=Binding(voice,guide,hz,cuts,5,"cuda",switch)
    stages,info=ab.run_one(loaded,base,cache,"D",seed,wrapper)
    if wrapper.calls!=len(cuts)-1:raise ValueError("发音分块不完整")
    return stages["final"],info


def check():
    loaded,base,_,_,archive,sig=ab.init()
    voice=upgrade(loaded[1],"cuda")
    ref=ab.measure(base[0])
    controls={"off":Switches(False,False,False,False,False),
              "details":Switches(True,False,False,False,False),
              "cv":Switches(False,True,False,False,False),
              "phase":Switches(False,False,True,False,False),
              "aa":Switches(False,False,False,False,True),
              "next":Switches()}
    cache={}
    report=dict(model=archive["settings"]["trained"],retrained=False,
                code={p:digest(ROOT/p) for p in ("cover/articulated.py","cover/phase_source.py",
                     "cover/articulated_infer.py","training/articulated_preview.py")},
                guide=ref,runs=[])
    for seed in ab.SEEDS:
        for key,switch in controls.items():
            if seed!=2026 and key!="next":continue
            ab.thermal.pause_if_hot(block=True)
            y,info=compare(loaded,voice,base,cache,switch,seed)
            if key=="off":report["disabled_error"]=ab.verify(y,"D",archive)
            score=ab.measure(y)
            if key=="next" and seed==2026:
                sf.write(ab.OUT/"next.wav",y[ab.CORE],ab.SR,subtype="FLOAT")
            report["runs"].append(dict(seed=seed,arm=key,switch=asdict(switch),score=score,events=info["count"]))
            print(seed,key,np.round([a["bands"][0]-b["bands"][0] for a,b in zip(score,ref)],2),flush=True)
            ab.record(ab.OUT/"架构预览.json",**report)


def crosscheck():
    loaded,_,_,_,_,_=ab.init()
    voice=upgrade(loaded[1],"cuda")
    session=prev.mandarin.Session(bundle=({},{}))
    rows=[]
    for i in (0,1,2,4,5,6,7):
        ab.thermal.pause_if_hot(block=True)
        meta,signals=ab.load(i)
        guide=signals["dry"]
        x,hz,cuts,plan=session.analyze(guide,5)
        reference=prev.enhance(guide.copy(),hz,report={})
        if not np.array_equal(reference,guide):x,hz,cuts,plan=session.analyze(reference,5)
        arch=ab.read(prev.BASE/"work"/str(i)/"metrics.json")
        assert arch["stems"]==meta["stems"] and arch["cuts"]==list(cuts)
        y,_=compare(loaded,voice,(reference,x,hz,cuts,plan),{},Switches(),2026)
        target=guide[ab.CORE].mean(1)
        windows=attack_windows(arch["plans"]["D"]["articulation"]["points"])
        profile=outlines(target)
        peak=spikes(target)
        anchor=[float(peak[s].max()) for s in windows]
        baseline=prev.SITE/"audio"/str(i)/"D_dry.wav"
        assert digest(baseline)==arch["checks"]["files"]["D_dry"]["sha256"]
        old=sf.read(baseline,dtype="float32")[0][:,0]
        trial=y[ab.CORE].copy()
        fade=np.sin(np.linspace(0,np.pi/2,round(.075*ab.SR)))**2
        trial[:len(fade)]*=fade
        trial[-len(fade):]*=fade[::-1]
        row=dict(song=i,title=meta["title"],D=measures(old,windows,anchor,profile),
                 next=measures(trial,windows,anchor,profile))
        rows.append(row)
        print(i,meta["title"],len(windows),flush=True)
    ab.record(ab.OUT/"其他七首复核.json",rows=rows,code=digest(ROOT/"cover/articulated.py"),
              model=arch["settings"]["trained"],seed=2026)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--other",action="store_true")
    if parser.parse_args().other:crosscheck()
    else:check()
