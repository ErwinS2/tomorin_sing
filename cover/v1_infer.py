"""tomorin_sing. Resolve the full-range, regular and legacy breath modes."""
import json
from unittest.mock import patch

from assets import ROOT, digest

AIRFLOW = "stage14"
ADAPTIVE = "stage15"
HIGH = "stage20"
RANGE = "stage21"
MIXED = (HIGH, ADAPTIVE, RANGE)
VOICES = (*MIXED, AIRFLOW)
BUNDLE = (
    "训练记录/数据集10/voice.index",
    "训练记录/架构11/选轮.json",
    "训练记录/架构11/mixed/候选15.json",
    "训练记录/架构11/mixed/模型/voice-15.pth",
    "训练记录/架构14/训练.json",
    "训练记录/架构14/air.pt",
    "训练记录/架构15/W基准.json",
    "训练记录/架构15/学习.json",
    "训练记录/架构15/mixer.pt",
)

def _high(checksum):
    """Pin the approved listening candidate, never the most recent training file."""
    root = ROOT / "训练记录/高音20"
    weights = root / "模型/voice-15.pth"
    selection = root / "评测/选轮.json"
    receipt = root / "候选15.json"
    config = root / "训练配置.json"
    if not all(p.is_file() for p in (weights, selection, receipt, config, ROOT/"cover/high20.py",
                                      ROOT/"training/higheval20.py")):
        raise ValueError("缺少高音生成器的配套文件，请运行 python voicepack.py --download")
    _, index, base = resolve(ADAPTIVE, checksum=checksum)
    if checksum is False:
        return weights, index, dict(experiment=20, voice=HIGH)
    sha = digest if checksum is True else checksum
    try:
        selected = json.loads(selection.read_text("utf8"))
        meta = json.loads(receipt.read_text("utf8"))
        cfg = json.loads(config.read_text("utf8"))
        # Match both the singer and the unchanged adaptive air path used in the A/B test.
        if (selected["epoch"] != 15 or selected["ranking"][0]["epoch"] != 15
                or sha(selection) != "f6496d6c3f5c34681d09bcc687dc7292c00f72aacb694ff8da0e9b40c56ab063"
                or sha(receipt) != "edc7031463d1926ece6156bd16e4d39a43c12548dd05f97222bae6e585d2d1ca"
                or meta["epoch"] != 15 or meta["steps"] != 1890 or meta["config_sha"] != sha(config)
                or meta["index"] != base["index"] or meta["weights"] != sha(weights)
                or any(sha(ROOT/path) != expected for path,expected in cfg["hashes"].items()
                       if path.startswith("cover/"))):
            raise ValueError("高音特化版的选轮、权重、索引或声源校验失败")
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("高音特化版的配置或选轮记录损坏") from exc
    return weights, index, dict(experiment=20, voice=HIGH, epoch=meta["epoch"], steps=meta["steps"],
            conditioning="pitch", weights=meta["weights"], index=meta["index"], selection=sha(selection),
            air=base["air"], air_epoch=base["air_epoch"], mixer=base["mixer"], mixer_epoch=base["mixer_epoch"])


def resolve(voice, checksum=True):
    """A cheap availability probe is optional. Always recheck before synthesis."""
    if voice == RANGE:
        from cover import range21_runtime
        path=ROOT/"训练记录/全音域21/发布/启用.json"
        if not path.is_file():
            raise ValueError("尚未安装全音域增强版，请运行 python voicepack.py --download")
        weights,index,spec=resolve(HIGH,checksum=checksum or True)
        return weights,index,range21_runtime.bundle(ROOT,spec,checksum)
    if voice == HIGH:
        return _high(checksum)
    if voice not in (AIRFLOW, ADAPTIVE):
        raise ValueError("不支持的 v1 音色")
    files = [ROOT / p for p in BUNDLE[:6 if voice == AIRFLOW else 9]]
    for item in files:
        if not item.is_file():
            raise ValueError(f"缺少 {item.relative_to(ROOT)}。请运行 python voicepack.py --download，详见 README.md。")
    index, selection, receipt, model, meta, air = files[:6]
    if checksum is False:
        return model, index, dict(experiment=15 if voice == ADAPTIVE else 14)
    sha = digest if checksum is True else checksum
    def read(path):
        return json.loads(path.read_text("utf-8"))
    try:
        g = read(selection)["mixed"]
        record = read(receipt)
        w = read(meta)
        spec = w["base"]
        if not (g["epoch"] == 15 and g["group"] == "mixed" and g["steps"] == 1275
                and g["receipt_sha256"] == sha(receipt) and record["steps"] == 1275
                and spec["weights"] == g["sha256"] == record["weights"] == sha(model)
                and spec["index"] == g["index_sha256"] == sha(index)
                and spec["selection"] == sha(selection)
                and w["model"] == sha(ROOT / "cover/air14.py") and w["sha256"] == sha(air)
                and all(g["code"][p] == sha(ROOT / p) for p in (
                    "cover/stage11.py", "cover/infer11.py", "training/train11.py"))):
            raise ValueError("基础气声、歌声生成器或检索索引校验不通过")
        stage = dict(spec, experiment=14, voice=voice, air=w["sha256"], air_epoch=w["selected"])
        if voice == ADAPTIVE:
            seal, data, weights = files[6:]
            mix = read(data)
            frozen = read(seal)
            if not (mix["sha256"] == sha(weights) and mix["base"] == sha(seal)
                    and frozen["base"] == spec and mix["code"] == sha(ROOT / "cover/blend15.py")
                    and frozen["files"]["cover/air14_dual.py"] == sha(ROOT / "cover/air14_dual.py")
                    and frozen["files"][BUNDLE[5]] == w["sha256"]):
                raise ValueError("自适应气声融合器或基础气声校验不通过")
            stage.update(experiment=15, mixer=mix["sha256"], mixer_epoch=mix["selected"])
        return model, index, stage
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("音色记录损坏，请恢复同一版的 v1 音色包。") from exc


def synthesize(voice, x, pitch, cuts, plan, device, rate, guide, progress):
    import numpy as np
    import torch
    from cover import air14_dual as dual, blend15, infer11
    from training import air14_train, blend15_train, selected11, train11

    weights, index, spec = resolve(voice)
    if (rate != .52 or plan.get("phrasing") or index != train11.data11.INDEX
            or selected11.resolve()[2] != air14_train.read(air14_train.BASE / "训练.json")["base"]):
        raise ValueError("v1 音色需要配套底模、52% 真人检索和内置乐句")
    plan.update(synthesis_seed=2026, architecture=spec)
    with torch.inference_mode():
        refined, _ = infer11.refine_pitch(x, pitch)
        decoder = air14_train.load(device)
        air = dual.Air(decoder, guide, refined, device)
        if voice in MIXED:
            source = blend15.Guide(guide, refined, decoder, device)
            mixer = blend15_train.load(device)
        torch.manual_seed(2026)
        if voice in (HIGH,RANGE):
            from cover.voice import load_hubert, Retrieval
            from training import higheval20
            loaded = (load_hubert(device), higheval20.load(spec["epoch"], device), 40000, Retrieval(index))
            if voice == RANGE:
                from cover import range21_runtime
                range21_runtime.attach(loaded[1],ROOT,spec,device)
        else:
            loaded = train11.bundle(weights, device)
        model = loaded[1]
        original, tract = model.decode_detail, model.phones.forward
        chunk = 0

        def decode(z, hz, phone, lengths, speaker, acoustic, cues, controls, detail, initial, switch):
            nonlocal chunk
            if chunk >= len(cuts) - 1:
                raise ValueError("额外的 v1 发声分块")
            n, start = hz.shape[-1], cuts[chunk]
            target = hz * (torch.arange(n, device=hz.device)[None] < lengths[:, None])
            used = False

            def apply_voice(*args):
                nonlocal used
                if used:
                    raise ValueError("气流分支被重复调用")
                raw, curves = tract(*args)
                y = dual.fuse(raw, target, *air.span(max(0, start-4), n))
                if voice in MIXED:
                    y, _ = blend15.rebalance(y, target, source.span(start, n), mixer)
                used = True
                return y, curves

            # The worker owns this model. No module-global hooks survive a call.
            with patch.object(model.phones, "forward", apply_voice):
                result = original(z, hz, phone, lengths, speaker, acoustic, cues,
                                  controls, detail, initial, switch)
            if not used:
                raise ValueError("v1 气流解码没有执行")
            chunk += 1
            return result

        with patch.object(model, "decode_detail", decode):
            y = train11.synthesize(x, pitch, cuts, plan, device, rate, guide, progress, loaded=loaded)
        if chunk != len(cuts)-1 or y.shape != (len(guide),) or not np.isfinite(y).all():
            raise ValueError("v1 音轨异常")
        return y
