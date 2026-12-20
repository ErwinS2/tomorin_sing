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


def load_insert(path, *, initialization_timeout=.5):
    """Avoid probing thousands of unused controls inside the one-shot VST host.

    This is used only in single-threaded plugin subprocesses. Pedalboard scans
    1,001 values per parameter on an empty preset. Index names first, leaving
    range discovery and all actual conversions to Pedalboard on first access.
    Other Pedalboard versions retain their default loader.
    """
    from pedalboard import load_plugin
    try:
        from pedalboard._pedalboard import (_PythonExternalPluginMixin as mixin,
                                            to_python_parameter_name, PARAMETER_NAME_REGEXES_TO_IGNORE)
        original = mixin.__set_initial_parameter_values__
    except (ImportError, AttributeError):
        return load_plugin(str(path), initialization_timeout=initialization_timeout)

    def skip_empty_preset(plugin, values):
        if values is not None and values != {}:
            return original(plugin, values)

    mixin.__set_initial_parameter_values__ = skip_empty_preset
    try:
        plugin = load_plugin(str(path), initialization_timeout=initialization_timeout)
    finally:
        mixin.__set_initial_parameter_values__ = original
    # The native constructor uses a temporary Python wrapper. Only the
    # returned instance retains the name index for subsequent set/get calls.
    try:
        plugin.__python_to_cpp_names__ = {
            to_python_parameter_name(c): c.name for c in plugin._parameters
            if not any(rx.match(c.name) for rx in PARAMETER_NAME_REGEXES_TO_IGNORE)}
    except (AttributeError, TypeError):
        pass  # Standard parameter lookup will populate its own index.
    return plugin


def settings(params):
    ds = dict(mode="Single Vocal", band_processing="Split Band",
              threshold=params["threshold_ds"], range=params["max_ds"],
              high_pass_frequency=params["ds_hz"], low_pass_frequency=14500., lookahead=6.)
    comp = dict(auto_gain=False, style="Clean", threshold=params["threshold_comp"],
                ratio="2.00:1", range=params.get("comp_limit_db", 3.2),
                knee=params.get("comp_knee", 8.), attack=params["attack_ms"],
                release=params["release_ms"], mix=params.get("comp_mix", 85.))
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


def reduction_stats(before, after):
    """Compare pre/post compressor levels only, excluding makeup and reverb."""
    hop = SR//100
    def rms(x):
        frames = x[:len(x)//hop*hop].reshape(-1, hop)
        return np.sqrt(np.mean(frames**2, axis=1, dtype=np.float64))
    a, b = rms(before), rms(after)
    active = a > max(.075*float(np.percentile(a, 97)), .008*float(a.max()), 1.e-7)
    if not active.any():
        return {}
    diff = 20*np.log10(a[active]/np.maximum(b[active], 1.e-9))
    return dict(active_frames=int(active.sum()), reduction_db_p50_p95_max=[
        round(float(q), 3) for q in np.percentile(diff, [50, 95, 100])])


def process(folder):
    params = json.loads((folder/"params.json").read_text("utf8"))
    source, rate = sf.read(folder/"in.wav", dtype="float32")
    if rate != SR or source.ndim != 1 or not np.isfinite(source).all():
        raise ValueError("输入格式错误")
    data = np.tile(np.pad(source,(SR//2,SR)),(2,1))
    used, errors, values = [], [], {}
    meter = {}
    for name, desired in settings(params).items():
        if name == "Pro-C 2" and not params["compress"]:
            continue
        if name == "ValhallaPlate" and not params["room"]:
            continue
        try:
            if not PATHS[name].is_file():
                raise FileNotFoundError("未安装")
            p = load_insert(PATHS[name], initialization_timeout=.4)
            for key, value in desired.items():
                setattr(p, key, value)
            actual = {k:str(getattr(p,k)).strip() for k in desired}
            out = p.process(data.copy(), SR, buffer_size=2048)
            validate(data,out,name)
            if name == "Pro-C 2":
                at = slice(SR//2, SR//2+len(source))
                meter = reduction_stats(data[0,at], out[0,at])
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
    (folder/"result.json").write_text(json.dumps(dict(plugins=used,settings=values,errors=errors,compression=meter),
                                      ensure_ascii=False,allow_nan=False),"utf8")


if __name__ == "__main__":
    process(Path(sys.argv[1]))
