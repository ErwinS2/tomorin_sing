"""CPU-only safety checks for the independent training and inference paths."""
import json
import pytest
import torch

import assets
from sing import args_for
from training.harmonic_train import objectives
from cover.harmonic import stable


@pytest.mark.parametrize("voiced",[True,False])
def test_partial_level_and_style_losses(voiced):
    hz = torch.full((2,32),400. if voiced else 0.)
    shape = (2,9,32)
    level = torch.full((2,1,32),.3,requires_grad=True)
    rich = torch.zeros(shape,requires_grad=True)
    aux = (level,torch.zeros(shape),torch.zeros(shape),rich,hz,stable(hz))
    real = torch.ones(2,1,12800)*.09
    spec = torch.ones(2,1025,32)
    pred = spec.clone()
    pred[:,39:44] = 4
    pred.requires_grad_()
    losses = objectives(aux,pred,spec,real)
    assert all(torch.isfinite(x) for x in losses)
    sum(losses).backward()
    assert level.grad.norm()>0
    if voiced:
        assert rich.grad[:,1,15].max()<0 and rich.grad[:,8,15].min()>0
        assert pred.grad.norm()>0
    else:
        assert rich.grad.norm()==0 and pred.grad.norm()==0


def test_cli_separates_style_controls(tmp_path):
    f = tmp_path/"song.wav"
    f.touch()
    base = [str(f),"--voice","harmonic"]
    assert args_for(base).fullness=="natural"
    for mode in ("natural","clean","smooth"):
        assert args_for(base+["--fullness",mode]).index_rate==.52
    assert args_for([str(f),"--voice","silk"]).index_rate==.52
    for cmd in (base+["--index-rate",".55"],base+["--fullness","both"],
                [str(f),"--fullness","rich"],[str(f),"--voice","selected","--fullness","natural"]):
        with pytest.raises(SystemExit):
            args_for(cmd)


@pytest.mark.parametrize("joint", [False, True])
def test_only_publish_audited_full_run(tmp_path,monkeypatch,joint):
    from cover.silk import FACTORS
    preset = assets.silk_preset if joint else assets.harmonic_preset
    monkeypatch.setattr(assets,"ROOT",tmp_path)
    folder = tmp_path/"训练记录"/(assets.ARCH_FOUR if joint else assets.ARCH_THREE)
    model = folder/"模型"/"voice.pth"
    index = tmp_path/"训练记录/新训163/模型/voice.index"
    code = tmp_path/"cover/harmonic.py"
    extra = tmp_path/"cover/silk.py"
    files = (model,index,code,extra) if joint else (model,index,code)
    for p in files:
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(p.name.encode())
    def save(name,obj):
        p=folder/name
        p.write_text(json.dumps(obj),"utf8")
        return assets.digest(p)
    config = dict(parent=None,version=1,clips=163,epochs=20,batch=3,
                  generator=assets.TRAIN["pretrained_v2/f0G40k.pth"][1],
                  discriminator=assets.TRAIN["pretrained_v2/f0D40k.pth"][1],
                  index=assets.digest(index),code={"cover/harmonic.py":assets.digest(code)})
    if joint:
        config.update(factors=list(FACTORS))
        config["code"]["cover/silk.py"] = assets.digest(extra)
    cfg = save("训练配置.json",config)
    done = dict(epoch=20,steps=1100,coverage=dict(draws=3260),config_sha=cfg,
                weights=assets.digest(model),index=assets.digest(index))
    key = save("训练完成.json",done)
    with pytest.raises(ValueError):
        preset()
    save("权重验收.json",dict(weights=assets.digest(model),done_sha=key,ok=True))
    assert preset()["epoch"]==20
    for p in files:
        data=p.read_bytes()
        p.write_bytes(b"invalid")
        with pytest.raises(ValueError):
            preset()
        p.write_bytes(data)
    invalid = [dict(parent="other"),dict(generator="other"),dict(discriminator="other")]
    if joint:
        invalid.append(dict(factors=list(FACTORS[:-1])))
    for changes in invalid:
        cfg = save("训练配置.json",{**config,**changes})
        key = save("训练完成.json",dict(done,config_sha=cfg))
        save("权重验收.json",dict(weights=assets.digest(model),done_sha=key,ok=True))
        with pytest.raises(ValueError):
            preset()
