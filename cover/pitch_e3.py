"""Instrument-only élastique e3 Generic, using one private native Sampler export.

The stock template and constants below match the +7 listening masters. The
temporary project has a one-second lead, then three seconds on either side of
the music for independent pitch/time/channel checks. Neither guard is returned.
"""
import hashlib
from numbers import Real
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from cover import fl_sampler as sampler


ROOT = Path(__file__).resolve().parents[1]
EXE = sampler.TEMPLATE.parents[3] / "FL64.exe"
SR = 44100
PAD = 3 * SR
PILOTS = (227., 363.)
SCALE = .25
# FL Studio 24.2.2.4597, neutral check02 render, 308700 frames. Least-squares
# scalar sum(x*y)/sum(x*x) after the one-second lead. Max inversion error 3e-8.
HOST_GAIN = 0.38962334381314706
TEMPLATE_SHA = "251076a87392d144510384277e0a9df5b0aeb62dfaa60d0234c8bdd8760b79eb"


def _prepare(raw, x):
    t = np.arange(SR) / SR
    pad = np.zeros((PAD, 2), "f")
    for channel, freq in enumerate(PILOTS):
        pad[SR:2*SR, channel] = .16 * np.sin(2*np.pi*t*freq) * np.sin(np.pi*t)**2
    with sf.SoundFile(raw, "x", SR, 2, subtype="FLOAT", format="WAV") as f:
        f.write(pad)
        for start in range(0, len(x), 20 * SR):
            f.write(x[start:start + 20*SR] * np.float32(SCALE))
        f.write(pad)


def _render(project, frames):
    if not EXE.is_file() or not hasattr(subprocess, "STARTUPINFO"):
        raise RuntimeError("élastique e3 需要本机 Windows 上的 FL Studio 24.2.2")
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    try:
        # run() times out only its own child. Never enumerate or stop other
        # instances, including projects the user already has open in FL.
        subprocess.run([str(EXE), "/Ewav", "/R", str(project)], cwd=project.parent,
                       startupinfo=startup, check=True, timeout=120 + frames / SR,
                       creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FL Studio 的 e3 导出超时，请检查宿主能否正常导出 WAV") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"FL Studio 的 e3 导出失败，退出码 {exc.returncode}") from exc
    except OSError as exc:
        raise RuntimeError(f"无法启动 FL Studio 的 e3 导出，{exc}") from exc


def _anchors(z, steps):
    if z.shape != (SR, 2) or not np.isfinite(z).all():
        raise RuntimeError("FL Studio 缺少完整的 e3 立体声校验音")
    result = []
    for channel, freq in enumerate(PILOTS):
        v = z[:, channel]
        hz = np.argmax(abs(np.fft.rfft(v, n=SR*4))) / 4
        cents = 1200 * np.log2(max(hz, 1.) / freq)
        if abs(cents - steps*100) >= 8:
            raise RuntimeError("FL Studio 的 e3 校验音移调量或左右声道不符")
        offset = np.sum(np.arange(SR)*v*v) / np.sum(v*v, dtype="d") - SR/2
        if not abs(offset) < .045 * SR:
            raise RuntimeError("FL Studio 的 e3 校验音位置异常")
        result.append([float(hz), float(offset)])
    return result


def _read(path, params, n, steps):
    if not path.is_file():
        raise RuntimeError("FL Studio 未生成 e3 WAV，请检查宿主导出设置")
    with sf.SoundFile(path) as f:
        if (f.samplerate != SR or f.channels != 2 or f.subtype != "FLOAT" or
                abs(f.frames - params["project_frames"]) > 2 or params["frames"] != n + 2*PAD):
            raise RuntimeError("FL Studio 的 e3 导出需为 44.1 kHz 双声道浮点 WAV，且时长保持不变")
        start = params["offset_samples"]
        anchors = []
        for guard in (start, start + PAD + n):
            f.seek(guard + SR)
            anchors.append(_anchors(f.read(SR, dtype="float32"), steps))
        f.seek(start + PAD)
        y = f.read(n, dtype="float32")
    if (y.shape != (n, 2) or not np.isfinite(y).all() or not np.any(y) or
            max(float(y.max()), -float(y.min())) >= .99):
        raise RuntimeError("FL Studio 的 e3 返回音频无效或电平过高")
    y /= np.float32(SCALE * HOST_GAIN)
    return y, anchors


def transpose(x, steps, *, report=None):
    """Return an aligned, stereo float32 track. Failed exports never substitute another engine."""
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2 or not len(x)
            or x.dtype != np.float32 or not np.isfinite(x).all()):
        raise ValueError("e3 移调需要有效的 44.1 kHz float32 双声道音频")
    if (not isinstance(steps, Real) or isinstance(steps, bool) or
            not -12 <= steps <= 12 or not float(steps).is_integer()):
        raise ValueError("e3 移调需要 −12 到 +12 之间的整数半音数")
    steps = int(steps)
    if not steps or not np.any(x):
        if report is not None:
            report.update(engine="bypass")
        return x.copy()
    if not sampler.TEMPLATE.is_file():
        raise RuntimeError("e3 移调需要本机 FL Studio 24.2.2 的 Sampler.flp 原生模板")
    if hashlib.sha256(sampler.TEMPLATE.read_bytes()).hexdigest() != TEMPLATE_SHA:
        raise RuntimeError("FL Studio 的 Sampler.flp 已变更，需要重新校准 e3 渲染增益")
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    if cache.resolve() != cache:
        raise RuntimeError("e3 临时目录必须位于本项目中")
    try:
        with TemporaryDirectory(prefix="fl-e3-", dir=cache) as tmp:
            raw, project = Path(tmp) / "source.wav", Path(tmp) / "e3.flp"
            _prepare(raw, x)
            params = sampler.create(raw, project, steps)
            _render(project, params["project_frames"])
            y, anchors = _read(project.with_suffix(".wav"), params, len(x), steps)
    except (OSError, sf.LibsndfileError) as exc:
        raise RuntimeError(f"FL Studio 的 e3 工程或 WAV 读写失败，{exc}") from exc
    if report is not None:
        report.update(engine="FL Studio 24.2.2 Sampler e3 Generic", steps=steps,
                      sample_rate=SR, frames=len(x), host_gain=HOST_GAIN,
                      prepared_gain=SCALE, template_sha256=TEMPLATE_SHA,
                      anchors_hz_samples=anchors)
    return y
