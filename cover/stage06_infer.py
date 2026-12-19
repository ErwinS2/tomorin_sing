"""Inference for the audited E generator. Coherent F0, detail and phase across cuts."""
import numpy as np
import torch
from cover import conditioner, silk, voice, phase4, performance as perf
from cover.articulated_infer import Binding
from cover.stage06 import StageVoice, FACTORS, VERSION


def load_trained(path, device):
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    row = torch.load(path, map_location="cpu", weights_only=True)
    cfg = row.get("config", [])
    if (row.get("stage06_version") != VERSION or row.get("factors") != list(FACTORS)
            or row.get("performance_version") != perf.VERSION or row.get("version") != "v2"
            or row.get("f0") != 1 or row.get("sr") != "40k" or conditioner.mode_from(row) != "pitch"
            or len(cfg) != 18 or cfg[-1] != 40000 or cfg[1] != perf.SEGMENT):
        raise ValueError("需要独立训练的 E 版咬字与共鸣模型")
    trunk = SynthesizerTrnMs768NSFsid(*cfg, is_half=False)
    conditioner.attach(trunk, "pitch")
    silk.attach(trunk)
    del trunk.enc_q
    net = StageVoice(trunk)
    net.load_state_dict(row["weight"], strict=True)
    trunk.remove_weight_norm()
    return net.eval().requires_grad_(False).to(device), 40000


def bundle(path, index, device, *, shared=None):
    net, sr = load_trained(path, device)
    if shared is not None:
        hubert, _, _, retrieval = shared
    else:
        hubert, retrieval = voice.load_hubert(device), voice.Retrieval(index)
    return hubert, net, sr, retrieval


def _agreement(samples, hz):
    """Fractional-lag normalized autocorrelation on the unshifted guide."""
    period = 16000./hz
    t = np.arange(samples.size)
    k = int(np.ceil(period))
    x = samples[k:].astype(np.float64)
    y = np.interp(t[k:]-period, t, samples)
    x -= x.mean()
    y -= y.mean()
    return float(x @ y / np.sqrt((x @ x)*(y @ y)+1.e-16))


def refine_pitch(x, pitch):
    """Repair only isolated 10–20 ms jumps with stronger guide period evidence.

    A voiced transition, a consistent slide or unsupported interpolation stays intact.
    This never fills unvoiced gaps. Use the entire guide before splitting the song.
    """
    hz = np.asarray(pitch)
    if (hz.ndim != 1 or not len(hz) or x.shape != (len(hz)*160,) or not np.isfinite(x).all()
            or not np.isfinite(hz).all() or hz.min() < 0):
        raise ValueError("音高和导唱时标或数值异常")
    y = hz.astype(np.float32, copy=True)
    cents = np.log2(np.maximum(hz, 1.))*1200.
    jumps = np.flatnonzero((np.abs(np.diff(cents)) > 180) & (hz[:-1] > 0) & (hz[1:] > 0))+1
    changes = []
    for a,b in zip(jumps[:-1], jumps[1:]):
        if b-a > 2 or a < 2 or b+2 > len(hz) or hz[a-2:b+2].min() < 80:
            continue
        if changes and changes[-1]["end"] >= a:
            continue
        if (abs(cents[b]-cents[a-1]) > 90 or abs(cents[a-1]-cents[a-2]) > 85
                or abs(cents[b+1]-cents[b]) > 85):
            continue
        proposal = np.linspace(cents[a-1], cents[b], b-a+2)[1:-1]
        target = 2**(proposal.mean()/1200)
        excerpt = x[a*160-80:b*160+80]
        old = _agreement(excerpt, float(np.median(hz[a:b])))
        new = _agreement(excerpt, target)
        if new > .73 and new-old > .23:
            y[a:b] = 2**(proposal/1200)
            changes.append(dict(start=int(a),end=int(b),agreement_before=old,agreement_after=new))
    return y, changes


@torch.inference_mode()
def synthesize(x, pitch, cuts, plan, device, rate, guide, progress, *, loaded, feature_cache=None):
    if plan.get("phrasing", False):
        raise ValueError("E 版已有乐句控制，不能同时套用旧乐句修饰")
    if not isinstance(loaded[1], StageVoice) or loaded[2] != 40000 or rate != .52:
        raise ValueError("E 版需要 40 kHz 专用生成器与 52% 检索")
    hz, changes = refine_pitch(x, pitch)
    plan["f0_repair"] = changes
    bound = Binding(loaded[1], guide, hz, cuts, plan["rvc_semitones"], device)
    models = (loaded[0], bound, *loaded[2:])
    y = phase4.synthesize(x, hz, cuts, plan, device, rate, guide, progress, loaded=models,
                          protect=True, feature_cache=feature_cache)
    if bound.calls != len(cuts)-1:
        raise ValueError("E 版全曲发音时标不完整")
    return y
