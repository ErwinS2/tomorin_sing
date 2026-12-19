"""Offline, no-index stress probe on isolated historical AI features. Never exports audio."""
import os
import numpy as np
import torch
from assets import ROOT,digest
from cover import performance_infer,phrase_plan
from cover.performance import Controls
from cover.articulated import details,frame_phase,Switches
from cover import stage06_infer
from assets import local_voice,stage06_preset
from training import thermal,engine,phase4_render
from training.attack_loss import articulation
from training.onset_ablation import HOME,read,record


@torch.inference_mode()
def run():
    os.environ["RVC_THERMAL_GUARD"]="1"
    torch.set_num_threads(2)
    source=HOME/"AI候选诊断.json"
    data=read(source)
    _,_,_,weights,settings=phase4_render.check_models()
    net=performance_infer.load_trained(weights,"cuda")[0]
    stage=stage06_preset()
    new=stage06_infer.load_trained(local_voice("stage06")[0],"cuda")[0]
    archive=read(HOME/"AI压力复核.json")
    if archive["inputs"]!=digest(source) or settings["trained"]!=archive["model"]:
        raise ValueError("AI 测试资料或 D 基准发生变化")
    rows=[]
    blocked={phase4_render.inputs.src.source(i)[0]["title"] for i in range(8)}
    seen=set()
    for row in data["candidates"]:
        meta=row["evidence"]
        if meta["title"] in blocked or meta["pcm_sha256"] in seen:
            raise ValueError("重合或重复片段")
        seen.add(meta["pcm_sha256"])
        path=ROOT/row["refs"][0]["npz"]
        if ROOT not in path.resolve().parents or digest(path)!=row["refs"][0]["sha256"]:
            raise ValueError("特征签名不匹配")
        wave,hz,phone=engine._read_clip(path)
        def tensor(x):
            return torch.as_tensor(x,device="cuda")[None]
        acc=engine.acoustic_features(wave,40000,hz)
        f0=tensor(hz)
        ref=tensor(wave)[:,None]
        args=(tensor(phone),tensor(len(hz)),tensor(engine.quantize(hz)),f0,tensor(0))
        kwargs=dict(acoustic=tensor(acc),cues=tensor(phrase_plan.plan(hz,vibrato=0.)[1]),
                    controls=Controls(vibrato=0.),noise_scale=.66666)
        out=dict(id=row["id"],title=meta["title"],high_frames=int((hz>=523.25).sum()))
        for arm in ("base","E"):
            torch.manual_seed(2026)
            if arm=="base":
                y=net.infer(*args,**kwargs)[0]
            else:
                y=new.perform(*args,**kwargs,initial=frame_phase(f0),detail=details(ref,f0),switch=Switches())[0]
            if y.shape!=ref.shape or not torch.isfinite(y).all() or y.std()<1.e-5:
                raise RuntimeError("异常输出 "+row["id"])
            y=y*(ref.square().mean()/y.square().mean()).sqrt()
            score=articulation(y,ref,f0)
            out[arm]=dict(zip(("attack","slope","burst","coverage"),map(float,score),strict=True))
        rows.append(out)
        if len(rows)%5==0:
            thermal.pause_if_hot(block=True)
            print(len(rows),flush=True)
    if len(rows)!=45:
        raise ValueError("AI 诊断片段数量不符")
    max_diff=0.
    for a,b in zip(rows,archive["rows"],strict=True):
        if a["id"]!=b["id"] or a["title"]!=b["title"]:
            raise ValueError("AI 诊断片段顺序变化")
        max_diff=max(max_diff,*(abs(val-b["base"][k]) for k,val in a["base"].items()))
    if max_diff>1.e-4:
        raise ValueError("历史基准偏差超限")
    def stats(rs):
        return {k:dict(base=float(np.mean([r["base"][k] for r in rs])),
                       E=float(np.mean([r["E"][k] for r in rs])),
                       lower=sum(r["E"][k]<r["base"][k] for r in rs))
                for k in ("attack","slope","burst")}
    high=[r for r in rows if r["high_frames"]>=30]
    summary=dict(all=stats(rows),high=stats(high) if high else {},high_clips=len(high))
    record(HOME/"独立重训"/"AI压力复核.json",inputs=digest(source),model=stage["weights"],
           previous=settings["trained"],replay_max_diff=max_diff,summary=summary,rows=rows,
           inference_only=True,index=False,seed=2026,
           note="固定原音高和内容特征，关闭额外颤音、检索与后处理。相对 AI 输入的偏差只反映控制稳定性，不能作为真人音质或歌词正确率。")
    print(summary)


if __name__=="__main__":
    run()
