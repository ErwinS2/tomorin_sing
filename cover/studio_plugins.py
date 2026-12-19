"""One isolated CPU process for offline vocal inserts. No plugin editor or preset writes."""
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path("C:/Program Files/Common Files/VST3")
PATHS = {
    "Pro-DS": ROOT / "FabFilter/FabFilter Pro-DS.vst3",
    "Pro-C 2": ROOT / "FabFilter/FabFilter Pro-C 2.vst3",
    "ValhallaPlate": ROOT / "ValhallaDSP/ValhallaPlate.vst3",
}
SR = 44100


def settings(params):
    ds = dict(mode="Single Vocal", band_processing="Split Band",
              threshold=params["threshold_ds"], range=params["max_ds"],
              high_pass_frequency=params["ds_hz"], low_pass_frequency=14500., lookahead=6.)
    comp = dict(auto_gain=False, style="Clean", threshold=params["threshold_comp"],
                ratio="2.00:1", range=3.2, knee=8., attack=params["attack_ms"],
                release=params["release_ms"], mix=85.)
    plate = dict(type="Chrome", predelay=params["delay_ms"], decay=f'{params["tail_s"]:.1f} s ',
                 mix=100., size=params["size"], width=100., moddepth=3., loweqfreq=470.,
                 loweqgain=-4., higheqfreq=7200., higheqgain=-3.5)
    return {"Pro-DS": ds, "Pro-C 2": comp, "ValhallaPlate": plate}


def validate(x, y, name):
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("输出长度或采样错误")
    rms = lambda z: np.sqrt(np.mean(z*z, dtype=np.float64))
    fraction = rms(y) / max(rms(x), 1.e-9)
    if not .025 < fraction < 5.:
        raise ValueError("输出静音或增益异常")
    # A failed insert may mute intermittent blocks. Do not publish such a take.
    if name != "ValhallaPlate":
        hop = SR//5
        ref = x[0,:len(x[0])//hop*hop].reshape(-1,hop)
        out = y[0,:ref.size].reshape(-1,hop)
        if len(ref) and np.any((abs(ref).max(1)>.005) & (abs(out).max(1)<1.e-6)):
            raise ValueError("插件间歇静音")
        # Pedalboard compensates reported plugin delay. Reject uncompensated hosts.
        if np.sum(x[0]*y[0],dtype=np.float64) < .4*rms(x)*rms(y)*x.shape[1]:
            raise ValueError("干声相关性或延迟异常")
    elif rms(y-x) < .02*rms(x):
        raise ValueError("混响返回与原轨相同")


def process(folder):
    from pedalboard import load_plugin
    params = json.loads((folder/"params.json").read_text("utf8"))
    source, rate = sf.read(folder/"in.wav", dtype="float32")
    if rate != SR or source.ndim != 1 or not np.isfinite(source).all():
        raise ValueError("输入格式错误")
    data = np.tile(np.pad(source,(SR//2,SR)),(2,1))
    used, errors, values = [], [], {}
    for name, desired in settings(params).items():
        if name == "Pro-C 2" and not params["compress"]:
            continue
        if name == "ValhallaPlate" and not params["room"]:
            continue
        try:
            if not PATHS[name].is_file():
                raise FileNotFoundError("未安装")
            p = load_plugin(str(PATHS[name]), initialization_timeout=.4)
            for key, value in desired.items():
                setattr(p, key, value)
            actual = {k:str(getattr(p,k)).strip() for k in desired}
            out = p.process(data.copy(), SR, buffer_size=2048)
            validate(data,out,name)
            if name == "ValhallaPlate":
                sf.write(folder/"plate.wav",out[:,SR//2:SR//2+len(source)].T,SR,subtype="FLOAT")
            else:
                data = out
            used.append(name)
            values[name] = actual
            del p
        except Exception as exc:
            errors.append(name+" "+str(exc).splitlines()[0][:120])
            # Only use external wet returns generated from a fully validated direct chain.
            if name!="ValhallaPlate":
                break
    sf.write(folder/"dry.wav",data[0,SR//2:SR//2+len(source)],SR,subtype="FLOAT")
    (folder/"result.json").write_text(json.dumps(dict(plugins=used,settings=values,errors=errors),
                                      ensure_ascii=False,allow_nan=False),"utf8")


if __name__ == "__main__":
    process(Path(sys.argv[1]))
