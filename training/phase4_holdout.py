"""Small held-out diagnostic with the same HuBERT, F0, sample gain and seed per arm."""
import numpy as np
import torch
from assets import digest
from cover import silk,silk_ab,performance_infer,phrase_plan
from cover.performance import Performance,Controls
from training import engine
from training.attack_loss import articulation
from training.phase4_audit import HOLDOUT,HOLDOUT_SHA
from training.phase4_render import BASE,check_models,record


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    model,_,_,trained,config=check_models()
    if digest(HOLDOUT)!=HOLDOUT_SHA:
        raise ValueError("留出特征发生变化")
    wave,hz,phone=engine._read_clip(HOLDOUT)
    acoustic=engine.acoustic_features(wave,engine.SR,hz)
    _,cues=phrase_plan.plan(hz,vibrato=0.)
    g,_=silk.load_synth(model,"cpu","joint")
    legacy=silk_ab.Variant(g,"gaps")
    preview=Performance(g).eval()
    fresh,_=performance_infer.load_trained(trained,"cpu")
    args=(torch.from_numpy(phone)[None],torch.tensor([len(hz)]),
          torch.from_numpy(engine.quantize(hz))[None],torch.from_numpy(hz)[None],torch.tensor([0]))
    target=torch.from_numpy(wave)[None,None]
    rows=[]
    for seed in (2026,2027,2028):
        for key,net in zip("ABC",(legacy,preview,fresh),strict=True):
            kwargs={"acoustic":torch.from_numpy(acoustic)[None]}
            if key!="A":
                kwargs.update(cues=torch.from_numpy(cues)[None],controls=Controls(vibrato=0.))
            torch.random.default_generator.manual_seed(seed)
            y=net.infer(*args,**kwargs)[0]
            if y.shape!=target.shape or not torch.isfinite(y).all() or y.std()<.001:
                raise ValueError("独立回唱异常")
            y=y*(target.square().mean()/y.square().mean()).sqrt()
            loss=articulation(y,target,args[3])
            rows.append(dict(key=key,seed=seed,**dict(zip(("attack","slope","burst","mask"),
                                                        map(float,loss),strict=True))))
    means={k:{col:float(np.mean([r[col] for r in rows if r["key"]==k])) for col in
              ("attack","slope","burst","mask")} for k in "ABC"}
    print(means,flush=True)
    record(BASE/"留出片段诊断.json",rows=rows,means=means,feature=HOLDOUT.name,
           sha=HOLDOUT_SHA,model=config["trained"],baseline=config["reference"],
           notes="同一段 2.93 秒录音、三个种子，无检索、变调、额外颤音或后期混音。按目标全段 RMS 对齐。用于检查新损失的行为，不能外推歌词准确率。")


if __name__=="__main__":
    run()
