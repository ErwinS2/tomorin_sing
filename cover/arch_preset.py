"""Load one frozen-backbone add-on for normal cover generation."""
import torch

from assets import digest
from cover import addons, voice


def load_variant(model, index, path, arm, device, rate):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["base"] != digest(model) or state["index"] != digest(index):
        raise ValueError("轻量模块与所选模型或索引不匹配")
    if arm not in ("B", "C", "D") or (arm != "D" and rate != .52):
        raise ValueError("请检查实验版本与检索率")
    hubert, net, sr, search = voice.load_voice(model, index, device, rate)
    if arm == "D":
        module = addons.source_gate(net)
    else:
        module = (addons.LayerMix() if arm == "B" else addons.RetrievalCorrection()).to(device)
        hubert = addons.MultiLayerHubert(hubert)
        search = addons.FeaturePath(search, module)
    module.load_state_dict(state["modules"][arm], strict=True)
    module.eval()
    return hubert, net, sr, search
