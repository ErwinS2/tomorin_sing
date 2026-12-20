"""Strictly load a promoted full-range adapter without requiring its training folders."""
import json
from assets import digest

def bundle(root,spec,checksum=True):
    folder=root/"训练记录/全音域21/发布"
    file=folder/"音域.pt"
    manifest=folder/"启用.json"
    if not manifest.is_file() or not file.is_file():
        raise ValueError("全音域增强版未通过验收或尚未安装")
    sha=digest if checksum is True else checksum
    try:
        m=json.loads(manifest.read_text("utf8"))
        if (m["schema"]!=1 or m["accepted"] is not True or m["high"]!=spec["weights"]
            or any(m[k]!=spec[k] for k in ("air","mixer","index"))
            or m["step"] not in (120,300,600,900,1200) or (checksum is not False and
            (sha(file)!=m["adapter"] or any(sha(root/"cover"/k)!=m["runtime"][k]
             for k in ("range21.py","range21_bank.py","range21_runtime.py","range21_dual.py","range21_detail.py","range21_stable.py"))))):
            raise ValueError("全音域生成器、分支或气声来源不符")
    except (KeyError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("全音域模型记录无效") from exc
    return dict(spec,experiment=21,voice="stage21",adapter=m["adapter"],adapter_step=m["step"],
                adapter_config=m["config"])
def load_expert(file,spec,device):
    import torch
    from cover import range21,range21_dual,range21_detail,range21_stable
    if digest(file)!=spec["adapter"]:raise ValueError("全音域模型已改变")
    data=torch.load(file,weights_only=True,map_location="cpu")
    if (data["version"]!=range21.VERSION or data["step"]!=spec["adapter_step"] or
        data["config"]!=spec["adapter_config"]):
        raise ValueError("全音域分支不匹配")
    with torch.random.fork_rng(devices=[]):
        types={"dual":range21_dual.Paired,"articulate":range21_detail.Articulate,"stable":range21_stable.Stable}
        if data["kind"] not in types:raise ValueError("未经核验的音域架构")
        expert=types[data["kind"]](range21.Experts(),range21.Experts())
    expert.load_state_dict(data["weight"],strict=True)
    if not all(torch.isfinite(w).all() for w in expert.parameters()):
        raise ValueError("音域专家参数无效")
    return expert.eval().requires_grad_(False).to(device)

def attach(net,root,spec,device):
    from cover import range21_bank
    file=root/"训练记录/全音域21/发布/音域.pt"
    return range21_bank.attach(net,load_expert(file,spec,device))

