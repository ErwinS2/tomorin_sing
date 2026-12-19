"""Check provenance, trained heads, strict export and deterministic decoder modes."""
import argparse
import random
import torch

from assets import ROOT, digest, verified, local_voice, harmonic_preset
from cover import harmonic, silk
from training import engine
from training.silk_train import HOME,MODEL,CODE,FEATURES,INDEX,EPOCHS,BATCH,SEED
from training.longrun import atomic
from training.retrain163 import read
from training.verify_ballads import require


@torch.inference_mode()
def probe(path,files):
    harmonic_preset()
    ref = local_voice("harmonic")[0]
    _,f0,x,pitch,lengths,speaker,cond = engine._batch(files[:2],"cpu",random.Random(SEED),conditioned=True)
    def synth(net,mode):
        torch.manual_seed(SEED)
        net.dec.mode = mode
        y = net.infer(x,lengths,pitch,f0,speaker,acoustic=cond)[0]
        require(y.shape==(2,1,f0.shape[1]*400) and torch.isfinite(y).all() and y.std()>.001,
                "解码输出异常")
        return y
    old,sr = harmonic.load_synth(ref,"cpu")
    original = synth(old,"natural")
    del old
    net,sr2 = silk.load_synth(ref,"cpu","natural")
    require(not hasattr(net.dec.control,"rich"),"基准中仍有旧分支")
    a,b,c = [synth(net,m) for m in ("natural","clean","smooth")]
    require(torch.equal(a,original) and torch.equal(a,synth(net,"natural")), "自然档与原件不一致")
    del net
    net,sr3 = silk.load_synth(path,"cpu","joint")
    d = synth(net,"joint")
    require(sr==sr2==sr3==40000 and torch.equal(d,synth(net,"joint")), "D 无法复现")
    diff = {k:float((a-y).square().mean().sqrt()) for k,y in zip("BCD",(b,c,d))}
    require(all(v>1e-7 for v in diff.values()) and not torch.equal(b,c),"独立档位未生效")
    return dict(samples=a.numel(),change_rms=diff,natural_exact=True,repeat_exact=True)



def run(interim=False):
    torch.set_num_threads(3)
    cfg = read(HOME/"训练配置.json")
    receipt = HOME/("最新断点.json" if interim else "训练完成.json")
    done = read(receipt)
    require(done["config_sha"]==digest(HOME/"训练配置.json") and cfg["parent"] is None
            and cfg["code"]=={k:digest(ROOT/k) for k in CODE}
            and cfg["batch"]==BATCH and cfg["seed"]==SEED and cfg["epochs"]==EPOCHS,
            "起点、训练实现或设置变化")
    for k,v in (("generator","G"),("discriminator","D")):
        require(digest(verified(f"pretrained_v2/f0{v}40k.pth"))==cfg[k],"通用权重变化")
    files = sorted((FEATURES/"train").glob("*.npz"))
    require(len(files)==cfg["clips"]==163 and engine._signature(files)==cfg["signature"]
            and digest(FEATURES/"audit.json")==cfg["audit"] and digest(INDEX)==cfg["index"],
            "数据或索引变化")
    voice = MODEL/"voice.pth"
    ckpt = MODEL/"resume.pt"
    sha = digest(voice)
    require(sha==done["weights"] and (interim or (done["epoch"]==20 and done["steps"]==1100
            and digest(ckpt)==done["checkpoint"] and done["index"]==cfg["index"])),
            "权重版本不符")
    state = torch.load(ckpt,map_location="cpu",mmap=True,weights_only=True)
    export = torch.load(voice,map_location="cpu",weights_only=True)
    require(state["config_sha"]==done["config_sha"] and state["epoch"]==export["epoch"]==done["epoch"]
            and state["steps"]==export["steps"]==done["steps"]==done["epoch"]*55
            and len(state["records"])==done["epoch"] and len(state["history"])==163,
            "断点与导出不一致")
    for name in ("og","od"):
        steps={int(v["step"]) for v in state[name]["state"].values()}
        require(steps=={done["steps"]},f"{name} 优化器步数异常")
    table = export["weight"]
    require(export["silk_version"]==cfg["version"]==silk.VERSION
            and export["factors"]==cfg["factors"]==list(silk.FACTORS)
            and not any(".rich." in k for k in table), "D 分支与配置不一致")
    require({k for k in state["g"] if not k.startswith("enc_q.")}==table.keys()
            and all(torch.isfinite(v).all() and torch.equal(v,state["g"][k].half()) for k,v in table.items()),
            "导出缺少参数、精度或数值异常")
    norms = {k:float(table[k].float().norm()) for k in
             ("enc_p.acoustic.pitch.2.weight","dec.control.film.weight","dec.control.source.weight",
              "dec.control.natural.weight","dec.control.dynamics.weight","dec.control.periodicity.weight",
              "dec.control.phrase.2.weight")}
    require(all(v>0 for v in norms.values()),"零初始化层没有更新")
    del export,table,state
    result = dict(weights=sha,epoch=done["epoch"],ok=True,done_sha=digest(receipt),
                  updated_heads=norms,probe=probe(voice,files))
    require(sha==digest(voice),"验收期间发生权重变更")
    if not interim:
        atomic(HOME/"权重验收.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interim",action="store_true",help="检查阶段断点，不发布到工作室")
    run(parser.parse_args().interim)
