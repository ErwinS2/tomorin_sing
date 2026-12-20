"""Time-aligned backing transposition. Only change the pitched residual."""

import numpy as np

from assets import ROOT, digest
from cover import audio
from training.gpu_slot import gpu_task

SR = audio.SR
DRUM_WEIGHTS = ROOT/"models"/"backing"/"hdemucs_high_trained.pt"
SHA = "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"
URL = "https://download.pytorch.org/torchaudio/models/hdemucs_high_trained.pt"


def drum_model(device):
    import torch
    from torchaudio.models import hdemucs_high
    if not DRUM_WEIGHTS.is_file():
        raise FileNotFoundError("未安装 HDemucs 鼓轨权重")
    if digest(DRUM_WEIGHTS) != SHA:
        raise ValueError("鼓轨模型文件未通过校验")
    net = hdemucs_high(sources=["drums", "bass", "other", "vocals"])
    net.load_state_dict(torch.load(DRUM_WEIGHTS, map_location="cpu", weights_only=True), strict=True)
    return net.eval().requires_grad_(False).to(device)


@gpu_task
def drum_stem(x, device, *, model=None, progress=None):
    """Discard edge predictions, crossfade the inner estimates in a common stereo timeline."""
    import torch
    from training import thermal
    dev = torch.device(device)
    net = model if model is not None else drum_model(dev)
    n = len(x)
    mean = x.mean(0, dtype=np.float64).astype("f")
    std = float(np.sqrt(np.mean(x*x, dtype=np.float64)))
    if std < 1e-7:
        return np.zeros_like(x)
    # Each 8-second block includes a second of context on both sides, plus overlap.
    span, halo, overlap = 6*SR, SR, SR
    step = span-overlap
    count = max(1,1+(max(0,n-span)+step-1)//step)
    result = np.zeros_like(x)
    ramp = (np.sin(np.linspace(0,np.pi/2,overlap))**2).astype("f")[:,None]
    with torch.inference_mode():
        for j in range(count):
            if dev.type == "cuda":
                thermal.pause_if_hot(block=True)
            a = j*step
            b = min(a+span,n)
            start, stop = max(0,a-halo), min(n,b+halo)
            part = (x[start:stop]-mean)/np.float32(std)
            lead, tail = start-a+halo, b+halo-stop
            part = np.pad(part, ((lead,tail),(0,0)), mode="reflect" if len(part)>1 else "edge")
            inp = torch.from_numpy(np.ascontiguousarray(part.T))[None].to(dev)
            drum = net(inp)[0,0,:,halo:halo+b-a].T.contiguous().cpu().numpy()*np.float32(std)
            if drum.shape != (b-a,2) or not np.isfinite(drum).all():
                raise ValueError("鼓轨输出时间轴或数值异常")
            if j:
                result[a:a+overlap] *= 1-ramp
                drum[:overlap] *= ramp
            result[a:b] += drum
            if progress:
                progress(j+1,count)
    return result


def tonal_shift(x, steps, limit=8000.):
    """One stereo operation. The wrapper already compensates algorithmic latency."""
    import python_stretch as ps
    if not steps or not x.size or not np.any(x):
        return x.copy()
    pre = 8192
    mono = np.array_equal(x[:,0],x[:,1])
    padded = np.pad(x[:,:1] if mono else x, ((pre,pre),(0,0)),
                    mode="reflect" if len(x)>1 else "edge")
    data = np.ascontiguousarray(padded.T,dtype="f")
    engine = ps.Signalsmith.Stretch()
    engine.preset(data.shape[0],SR)
    engine.setTransposeSemitones(float(steps),float(limit/SR))
    y = engine.process(data)
    if y.shape != data.shape:
        raise ValueError("伴奏移调时长异常")
    out = y[:,pre:pre+len(x)].T.copy()
    if mono:
        out = out.repeat(2,axis=1)
    if not np.isfinite(out).all() or (np.max(abs(x))>1.e-5 and np.max(abs(out))<1.e-8):
        raise ValueError("伴奏移调输出异常")
    return out


def transpose(x, semitones, *, device="cpu", mode="smart", report=None, model=None, progress=None):
    if mode not in ("classic","smart") or not np.isfinite(semitones) or abs(semitones)>12:
        raise ValueError("无效伴奏移调方案")
    if x.ndim!=2 or x.shape[1]!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("伴奏必须为有效立体声")
    meta = report if report is not None else {}
    meta.update(mode=mode,semitones=float(semitones),fallbacks=[])
    if not semitones or not np.any(x):
        meta["engine"]="bypass"
        return x
    if mode=="classic":
        meta["engine"]="Rubber Band"
        return audio.shift_stereo(x,semitones)
    data=np.ascontiguousarray(x,dtype="f")
    try:
        drums=drum_stem(data,device,model=model,progress=progress)
        meta.update(drums="HDemucs",weights=SHA)
        # Protect broadband attacks and diffuse hats most strongly. A smaller
        # share of the model tail avoids leaving sustained instrument leakage in the old key.
        from cover.beat_mask import percussion
        ratio = float(np.mean(drums*drums,dtype=np.float64)/max(np.mean(data*data,dtype=np.float64),1e-14))
        if ratio < 0.00045:
            drums = np.zeros_like(data)
            meta["protection"]="negligible"
        else:
            drums = .35*drums+.65*percussion(drums)
            meta["protection"]="hybrid"
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        from cover.beat_mask import percussion
        meta["fallbacks"].append("鼓轨模型不可用，使用立体声瞬态保护。"+str(exc)[:100])
        drums=percussion(data)
        meta["drums"]="spectral"
    if np.array_equal(data[:,0],data[:,1]):
        drums[:]=drums.mean(axis=1,keepdims=True)
    musical=data-drums
    try:
        shifted=tonal_shift(musical,semitones)
        meta.update(engine="Signalsmith Stretch",tonality_hz=8000.)
    except (ImportError,RuntimeError,ValueError) as exc:
        shifted=audio.shift_stereo(musical,semitones)
        meta["fallbacks"].append("乐器移调引擎不可用，改用 Rubber Band。"+str(exc)[:100])
        meta.update(engine="Rubber Band")
    # Keep the instrumental/snare balance without re-normalizing the untouched drum.
    def power(w):
        return float(np.mean(w*w,dtype=np.float64))
    before,after=power(musical),power(shifted)
    delta=float(np.clip(10*np.log10((before+1e-12)/(after+1e-12)),-1.5,1.5))
    meta.update(instrument_gain_db=delta,drums_relative_db=float(10*np.log10(
        (power(drums)+1e-12)/(power(data)+1e-12))))
    y=drums+shifted*np.float32(audio.gain(delta))
    if y.shape!=data.shape or not np.isfinite(y).all():
        raise ValueError("新伴奏无效")
    return y
