"""RVC v2 inference. All frame indices here use the 10 ms F0 grid."""
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from scipy.ndimage import uniform_filter1d

from assets import verified
from .audio import SR, fit, resample, rms10
from .pitch import backing_key, register


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pitch_plan(f0, levels, requested):
    # Discard quiet bleed when deciding the register, never quantize sung notes.
    mask = (f0 > 54) & (f0 < 1050) & (levels > .045 * np.percentile(levels, 97))
    if mask.sum() < 20:
        raise ValueError("可识别的有音高人声不足 0.2 秒，请换一段有主唱的音频。")
    hz = np.percentile(f0[mask], [10, 50, 90])
    automatic = register(hz)
    if requested in ("octave", "octave9", "post12"):
        step = 12
    elif requested == "auto":
        step = automatic
    else:
        step = int(requested)
    key = backing_key(step)
    # Very high notes can become unvoiced if the entire octave is imposed on the
    # generator. Keep the split fixed across phrases to avoid changes of timbre.
    post = {"octave9": 3, "post12": 12}.get(requested, 0)
    upper = float(np.percentile(f0[mask], 99)) * 2**(step/12)
    if requested == "octave" and upper > 700:
        post = min(12, int(np.ceil(12*np.log2(upper / 620))))
    return {"input_hz_p10_median_p90": hz.round(2).tolist(), "voiced_seconds": round(int(mask.sum())/100, 2),
            "output_hz_p10_median_p90_estimate": (hz*2**(step/12)).round(2).tolist(),
            "automatic_voice_semitones": automatic,
            "rvc_semitones": step-post, "vocal_post_semitones": post,
            "voice_semitones": step, "backing_semitones": key}


def boundaries(x, f0=None):
    # Position transitions at low-energy moments. Even frames preserve HuBERT alignment.
    power = uniform_filter1d(rms10(x, 16000)**2, 12)
    if f0 is not None:
        voiced = uniform_filter1d((f0 > 0).astype("f"), 12)
        power += (voiced > .01) * power.max()
    cuts = [0]
    while len(power) - cuts[-1] > 2200:
        start = cuts[-1] + 1350
        section = power[start:start+600:2]
        cuts.append(start + int(np.argmin(section))*2)
    return cuts + [len(power)]


@torch.inference_mode()
def analyze(stereo, device, requested, *, pitch_model=None):
    from vendor.rvc.rmvpe import RMVPE
    x = resample(stereo.mean(axis=1), SR, 16000)
    x = signal.sosfiltfilt(signal.butter(5, 48, "high", fs=16000, output="sos"), x).astype("f")
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        raise ValueError("分离的人声接近静音。")
    x *= .88 / peak
    x = fit(x, (len(x)+319)//320*320)
    model = pitch_model if pitch_model is not None else RMVPE(str(verified("rmvpe.pt")), False, device=device)
    pitch = np.zeros(len(x)//160, dtype=np.float32)
    cuts = boundaries(x)
    padded = np.pad(x, 16000, mode="reflect")
    for a, b in zip(cuts, cuts[1:]):
        r = model.infer_from_audio(padded[a*160:(b+200)*160], thred=.03)
        pitch[a:b] = r[100:100+b-a]
    plan = pitch_plan(pitch, rms10(x, 16000), requested)
    return x, pitch, boundaries(x, pitch), plan


def quantize(f0):
    mel = 1127 * np.log1p(f0 / 700)
    lo, hi = 1127 * np.log1p(np.array([50, 1100]) / 700)
    return np.clip(np.rint(1 + (mel-lo)*254/(hi-lo)), 1, 255).astype("int64")


def load_synth(path, device):
    from .conditioner import attach, mode_from
    from vendor.rvc.models import SynthesizerTrnMs768NSFsid
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("version") != "v2" or int(ckpt.get("f0", 0)) != 1:
        raise ValueError("需要带 F0 的 RVC v2 推理权重。")
    config = list(ckpt["config"])
    weights = {k: v for k, v in ckpt["weight"].items() if not k.startswith("enc_q.")}
    config[-3] = weights["emb_g.weight"].shape[0]
    sr = int(config[-1])
    if sr not in (32000, 40000, 48000) or np.prod(config[12]) * 100 != sr:
        raise ValueError("模型采样率与生成器上采样倍率不匹配。")
    net = SynthesizerTrnMs768NSFsid(*config, is_half=False)
    attach(net, mode_from(ckpt))
    del net.enc_q
    net.load_state_dict(weights, strict=True)
    net.remove_weight_norm()
    return net.eval().to(device), sr


class Retrieval:
    def __init__(self, path):
        import faiss
        faiss.omp_set_num_threads(4)
        self.idx = faiss.deserialize_index(np.fromfile(path, dtype="uint8"))
        if self.idx.d != 768 or self.idx.ntotal < 8:
            raise ValueError("索引与 RVC v2 不兼容。")
        if hasattr(self.idx, "nprobe"):
            self.idx.nprobe = min(8, self.idx.nlist)
        self.vectors = self.idx.reconstruct_n(0, self.idx.ntotal)

    def blend(self, features, f0, rate):
        query = np.ascontiguousarray(features[0].cpu().numpy(), dtype="f")
        dist, ids = self.idx.search(query, 8)
        w = np.where(ids >= 0, 1 / np.maximum(dist, 1e-5)**2, 0)
        w /= w.sum(axis=1, keepdims=True).clip(min=1e-20)
        matched = np.einsum("nk,nkd->nd", w, self.vectors[ids])
        # Back off retrieval around fricatives, breaths and unvoiced frames.
        strength = np.where(f0[::2][:len(w)] > 0, rate, rate*.28).astype("f")
        strength *= (ids[:, 0] >= 0)
        query = query + (matched-query)*strength[:, None]
        return torch.from_numpy(query).unsqueeze(0).to(features.device)


def load_hubert(device):
    from transformers import HubertConfig, HubertModel
    cfg = HubertConfig.from_json_file(str(verified("hubert_base/config.json")))
    hubert = HubertModel(cfg)
    state = torch.load(verified("hubert_base/pytorch_model.bin"), map_location="cpu", weights_only=True)
    hubert.load_state_dict({k:v for k,v in state.items() if not k.startswith("final_proj.")}, strict=True)
    del state
    return hubert.eval().to(device)


def load_voice(model, index, device, rate, hubert=None, *, retrieval_mode="base"):
    if hubert is None:
        hubert = load_hubert(device)
    net, sr = load_synth(model or verified("tomori/tomori.pth"), device)
    if not model and not index and rate:
        index = verified("tomori/tomori.index")
    if retrieval_mode != "base" and rate:
        from .retrieval import experiment
        retrieval = experiment(index, retrieval_mode)
    else:
        retrieval = Retrieval(Path(index)) if rate and index else None
    return hubert, net, sr, retrieval


@torch.inference_mode()
def convert(x, pitch, cuts, plan, device, rate, count, progress, model=None, index=None, *,
            loaded=None, feature_cache=None):
    # Only the optional new inference path changes pitch, retrieval deltas or
    # the latent sampling scale. Older presets retain their original RNG path.
    scale = float(plan.get("noise_scale", .66666))
    if not 0 <= scale <= 1:
        raise ValueError("生成采样强度应在 0 到 1 之间")
    phrasing = plan.get("phrasing", False)
    if phrasing:
        from .phrasing import refine, protect
        pitch, changes = refine(x, pitch)
        plan["phrase_stats"] = dict(**changes,protected_frames=0)
    hubert, net, sr, retrieval = loaded or load_voice(
        model, index, device, rate, retrieval_mode=plan.get("retrieval_mode", "base"))
    plan["rvc_sample_rate"] = sr
    plan["index_rate"] = rate if retrieval else 0
    pad, fade = 150, 4
    protection = None
    if phrasing and retrieval and rate:
        gain = protect(x, pitch)
        plan["phrase_stats"]["protected_frames"] = int(np.count_nonzero(gain < .99999))
        protection = np.pad(gain, pad, mode="reflect")
    padded = np.pad(x, pad*160, mode="reflect")
    f0 = np.pad(pitch * 2**(plan["rvc_semitones"]/12), pad, mode="reflect")
    acoustic = None
    if getattr(net, "conditioning", "none") != "none":
        from .conditions import acoustic_features
        conditions = acoustic_features(x, 16000, f0[pad:-pad])
        acoustic = np.pad(conditions, ((pad, pad), (0, 0)), mode="reflect")
        plan["conditioning"] = net.conditioning
    spk = torch.tensor([0], device=device)
    hop = sr//100
    output = np.zeros(len(pitch)*hop, dtype="f")
    # Optional scratch space for a single listening excerpt. Never reuse another
    # guide, shift, segment, encoder, retrieval index or blend strength.
    if feature_cache is not None:
        signature = (hubert, str(device), hashlib.sha256(padded.tobytes()).digest(),
                     hashlib.sha256(f0.tobytes()).digest())
        if feature_cache.get("guide") != signature:
            feature_cache.clear()
            feature_cache["guide"] = signature
    torch.manual_seed(plan.get("synthesis_seed",2026))
    for i, (start, end) in enumerate(zip(cuts, cuts[1:])):
        a, b = max(0, start-fade), min(len(pitch), end+fade)
        span = (a, b)
        feats = feature_cache.get(span) if feature_cache is not None else None
        if feats is None:
            audio = torch.from_numpy(padded[a*160:(b+2*pad)*160]).unsqueeze(0).to(device)
            feats = hubert(audio).last_hidden_state
            if feature_cache is not None:
                feature_cache[span] = feats
        n = feats.shape[1]*2
        hz = f0[a:a+n]
        if retrieval:
            source = feats
            key = (span, retrieval, rate)
            if feature_cache is not None and key in feature_cache:
                feats = feature_cache[key]
            else:
                feats = retrieval.blend(feats, hz, rate)
                if feature_cache is not None:
                    feature_cache[key] = feats
            if protection is not None:
                # The original feature and its unmodified match stay in the
                # shared cache. HuBERT uses one frame per two F0 frames.
                amount = protection[a:a+n].reshape(-1,2).mean(1)
                keep = torch.from_numpy(1.0-amount).to(device)[None,:,None]
                feats = feats + (source-feats)*keep
        feats = feats.repeat_interleave(2, dim=1)
        coarse = torch.from_numpy(quantize(hz)).unsqueeze(0).to(device)
        continuous = torch.from_numpy(hz).unsqueeze(0).to(device)
        extra = {} if scale == .66666 else {"noise_scale":scale}
        if acoustic is not None:
            extra["acoustic"] = torch.from_numpy(acoustic[a:a+n]).unsqueeze(0).to(device)
        y = net.infer(feats, torch.tensor([n], device=device), coarse, continuous, spk, **extra)[0]
        piece = y[0, 0, pad*hop:(pad+b-a)*hop].cpu().numpy()
        if len(piece) != (b-a)*hop or not np.isfinite(piece).all():
            raise ValueError("变声输出的长度或数值异常。")
        if i:
            width = 2*fade*hop
            ramp = np.sin(np.linspace(0, np.pi/2, width))**2
            output[a*hop:a*hop+width] *= 1-ramp
            piece[:width] *= ramp
        output[a*hop:b*hop] += piece
        progress(i+1, len(cuts)-1)
    return fit(resample(output, sr, SR), count)
