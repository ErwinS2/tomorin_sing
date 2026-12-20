"""Prepare one native FL Studio Sampler project for the studio's E option.

References: https://pyflp.readthedocs.io/en/v2.1.0/_modules/pyflp/channel.html
and the corresponding pattern and arrangement event definitions.
Only replace documented musical fields in Image-Line's local Sampler test.
"""
import math
import os
from pathlib import Path
import struct

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
FL_ROOT = Path(os.environ.get("FL_STUDIO_ROOT") or "C:/Program Files/Image-Line/FL Studio 2024")
TEMPLATE = FL_ROOT / "Data/System/Render tests/Sampler.flp"
SR, PPQ, BPM = 44100, 96, 120


def _items(blob):
    """FLP typed events. Unrelated events are passed through as opaque bytes."""
    at = 22
    while at < len(blob):
        start = at
        tag = blob[at]
        at += 1
        if tag < 192:
            n = 1 << (tag//64)
        else:
            n = 0
            for shift in range(0,35,7):
                if at >= len(blob):
                    raise ValueError("模板事件长度不完整")
                b = blob[at]
                at += 1
                n |= (b & 127) << shift
                if b < 128:
                    break
            else:
                raise ValueError("模板事件长度溢出")
        if at+n > len(blob):
            raise ValueError("模板事件内容不完整")
        yield start, tag, at, at+n
        at += n


def _event(tag, payload):
    out = bytearray([tag])
    size = len(payload)
    if tag >= 192:
        while size > 127:
            out.append((size & 127) | 128)
            size >>= 7
        out.append(size)
    elif size != (1 << (tag//64)):
        raise ValueError("模板事件长度异常")
    return out + payload


def create(wav_path, flp_path, steps=7):
    """Generate an effect-free 120 BPM pattern and playlist with a single C5.

    Render at 44100 Hz in FL Studio. The sampler note begins at 1 s. Crop the
    rendered WAV to [offset_samples : offset_samples + frames] after verification.
    The input WAV should have no embedded loop/tempo/root-key metadata.
    """
    wav = Path(wav_path).resolve(strict=True)
    project = Path(flp_path).resolve()
    if (not project.is_relative_to(ROOT) or project.suffix.lower() != ".flp" or
            wav.suffix.lower() != ".wav" or not wav.is_file()):
        raise ValueError("请在项目目录新建 .flp，输入为本地 WAV")
    info = sf.info(wav)
    if info.channels != 2 or info.samplerate != SR or info.frames < 1:
        raise ValueError("需要非空 44.1 kHz 立体声 WAV")
    if not -12 <= steps <= 12 or abs(steps*100-round(steps*100)) > 1.e-7:
        raise ValueError("移调范围为 ±12 半音，最小单位 1 音分")
    cents = round(steps*100)
    bars = math.ceil((info.frames+2*SR)/(2*SR))
    lead = 2*PPQ
    ticks = 4*PPQ*bars
    raw = TEMPLATE.read_bytes()
    if struct.unpack_from("<4sIhHH4sI",raw) != (b"FLhd",6,0,1,PPQ,b"FLdt",len(raw)-22):
        raise ValueError("本机原生 Sampler 渲染模板版本变化")
    edits = {}
    ids = {0, 20, 21, 64, 65, 70, 80, 143, 156, 196, 199, 201, 213,
           215, 219, 224, 233}
    for begin, tag, at, end in _items(raw):
        if tag not in ids:
            continue
        if tag in edits or tag==213:
            raise ValueError("模板不再是单通道无效果工程")
        edits[tag] = (begin, end, raw[at:end])
    def data(tag):
        return edits[tag][2]
    if (data(199)!=b"20.0.3\0" or data(201)!=b"\0\0" or data(21)!=b"\0" or
            data(0)!=b"\1" or data(20)!=b"\0" or data(64)!=b"\0\0" or
            data(65)!=b"\1\0" or data(70)!=b"\0\0" or data(80)!=b"\0\0" or
            data(156)!=struct.pack("<I",BPM*1000) or len(data(215))!=157 or
            len(data(224))!=7*24 or len(data(233))!=0 or
            struct.unpack_from("<i",data(219),8)[0]!=0):
        raise ValueError("原生采样器模板参数不符")
    params = bytearray(data(215))
    # No DC removal, normalisation, inversion, crossfade, trimming or portamento.
    params[9] = params[62] = params[80] = params[81] = 0
    struct.pack_into("<II", params, 84, 0, 0)
    # Original length (Time=none), pitch in cents, neutral log2 multiplier,
    # e3 Generic. The ordinary channel pitch and MIDI note stay at the root.
    struct.pack_into("<Iiii", params, 96, 0, cents, 0, 1)
    # Keep the native test's C5 note attributes including pan and velocity.
    note = bytearray(data(224)[3*24:4*24])
    if struct.unpack_from("<H",note,12)[0]!=60 or note[16]!=120:
        raise ValueError("模板没有标准 C5 音符")
    struct.pack_into("<I",note,0,lead)
    struct.pack_into("<I",note,8,ticks-lead)
    # FL 20.0 uses 32-byte pattern clips, pattern #1 on the first track.
    clip = struct.pack("<IHHIHHHH4Bii", 0,20480,20481,ticks,499,0,120,64,64,100,128,128,-1,-1)
    replace = {196:(str(wav)+"\0").encode("utf-16le"), 215:params, 224:note,
               233:clip, 143:struct.pack("<I",0)}
    result = bytearray(raw)
    for tag in sorted(replace, key=lambda i: edits[i][0], reverse=True):
        start,end,_ = edits[tag]
        result[start:end] = _event(tag, replace[tag])
    struct.pack_into("<I",result,18,len(result)-22)
    for _,tag,at,end in _items(result):
        if tag in replace and result[at:end]!=replace[tag]:
            raise ValueError("写入的模板参数不符")
    project.parent.mkdir(parents=True,exist_ok=True)
    with project.open("xb") as f:
        f.write(result)
    return dict(offset_samples=SR, frames=info.frames, sample_rate=SR,
                project_frames=bars*2*SR, cents=cents, mode="e3 Generic",
                bars=bars, bpm=BPM, template=TEMPLATE.name)
