"""CPU-only conversion of one local dry vocal with the W dual decoder.

python -m training.air14_convert input.wav output-W.wav --shift 7
"""
import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_name] = "3"

import numpy as np
import soundfile as sf
import torch
from cover import air14_dual as dual, audio, infer11, voice
from cover.articulated import Switches
from cover.performance import Controls
from cover.voice_body import lift_voice
from training import air14_train, selected11, train11


def read_vocal(source, start, duration):
    if not source.is_file():
        raise ValueError(f"找不到本地干声文件 {source}")
    if not math.isfinite(start) or start < 0 or (
        duration is not None and (not math.isfinite(duration) or duration < 1)
    ):
        raise ValueError("起始时间应为非负秒数，片段至少 1 秒")
    # Match air14_raw's 44.1 kHz sample grid, including for compressed sources.
    # Decode from zero, prohibit network protocols and cut after resampling.
    end = None if duration is None else start + duration
    args = ["-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file",
            "-ss", "0", "-i", str(source.resolve()), "-map", "0:a:0"]
    if end is not None:
        args.extend(["-t", str(end + 1)])
    data = audio.ffmpeg([*args, "-ac", "2", "-ar", str(audio.SR),
                         "-af", "aresample=resampler=soxr:precision=28"])
    guide = data[round(start * audio.SR):None if end is None else round(end * audio.SR)]
    if len(guide) < audio.SR or not np.isfinite(guide).all():
        raise ValueError("输入片段不足 1 秒或存在无效采样")
    return guide.copy() if start else guide


@torch.inference_mode()
def convert(guide, shift=7):
    weights, index, spec = selected11.resolve()
    metadata = air14_train.read(air14_train.BASE / "训练.json")
    if index != train11.data11.INDEX or metadata["base"] != spec:
        raise ValueError("G 主干或索引与 W 气流解码器不匹配")
    x, pitch, cuts, plan = voice.analyze(guide, "cpu", shift)
    if plan["rvc_semitones"] != shift or plan["vocal_post_semitones"] != 0:
        raise ValueError("声码器移调方案不匹配")
    plan.update(retrieval_mode="base", phrasing=False, noise_scale=.66666, synthesis_seed=2026)
    refined, _ = infer11.refine_pitch(x, pitch)
    field = dual.Air(air14_train.load("cpu"), guide, refined, "cpu")
    torch.manual_seed(plan["synthesis_seed"])
    loaded = train11.bundle(weights, "cpu")
    model = loaded[1]
    original = model.decode_detail
    chunk = 0

    class Captured(Exception):
        pass

    def decode(z, hz, phone, lengths, speaker, acoustic, cues, controls, detail, initial, switch):
        nonlocal chunk
        if controls != Controls() or switch != Switches() or chunk >= len(cuts) - 1:
            raise ValueError("收到意外的解码条件或多余分块")
        state = dict(z=z, hz=hz, phone=phone, lengths=lengths, speaker=speaker,
                     acoustic=acoustic, cues=cues, detail=detail)

        # Capture the same G excitation as voc13_cache.collect, one chunk at a
        # time in RAM. Restore the instance before starting the actual vocoder.
        def capture(dec, segment, film, sid, osc, switches):
            state.update(film=film, osc=osc)
            raise Captured()

        try:
            with patch.object(model, "vocoder", capture):
                original(z, hz, phone, lengths, speaker, acoustic, cues, controls, detail, initial, switch)
        except Captured:
            pass
        else:
            raise ValueError("未获得 G 声源")
        wave = dual.decode_pair(model, state, field, cuts[chunk])["W"]
        chunk += 1
        return wave, None, None, None

    def progress(done, total):
        print(f"W 干声分块 {done}/{total}", flush=True)

    # The existing converter handles overlap, the ride, onset guard and weak
    # syllables. Apply the same final vowel lift as guard11.finish exactly once.
    with patch.object(model, "decode_detail", decode):
        dry = train11.synthesize(x, pitch, cuts, plan, "cpu", .52, guide, progress, loaded=loaded)
    result = lift_voice(dry, pitch, enabled=True)
    if chunk != len(cuts) - 1 or result.shape != (len(guide),) or not np.isfinite(result).all():
        raise ValueError("W 干声输出异常")
    return result


def save_new(path, samples):
    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak) or peak < 1.e-7:
        raise ValueError("未产生有效的干声")
    # A constant gain only if required by the integer PCM export.
    scale = min(1., (1. - 2. ** -22) / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / ("W" + path.suffix.lower())
        sf.write(tmp, samples * np.float32(scale), audio.SR, subtype="PCM_24")
        info = sf.info(tmp)
        if (info.frames, info.channels, info.samplerate, info.subtype) != (
                len(samples), 1, audio.SR, "PCM_24"):
            raise ValueError("导出音轨的长度或格式错误")
        # Both operations fail on an existing destination, even if it was
        # created by a concurrent invocation while synthesis was running.
        if os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    print(f"已导出 {path}  ·  {len(samples)/audio.SR:.3f} 秒  ·  单声道 44.1 kHz / 24 bit"
          f"  ·  导出增益 {20*math.log10(scale):.3f} dB", flush=True)


def main():
    parser = argparse.ArgumentParser(description="使用本地 W 双分支模型转换单人干声，仅用 CPU。")
    parser.add_argument("source", type=Path, help="本地清唱文件，如 WAV、FLAC 或 M4A")
    parser.add_argument("output", type=Path, help="新的 WAV 或 FLAC 文件，禁止覆盖")
    parser.add_argument("--shift", type=int, default=7, help="整数半音，默认 +7，原调填 0")
    parser.add_argument("--start", type=float, default=0., help="片段起点，单位为秒")
    parser.add_argument("--duration", type=float, help="片段长度，默认处理至文件结尾")
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".wav", ".flac"}:
        parser.error("输出文件须为 WAV 或 FLAC")
    if os.path.lexists(args.output):
        parser.error(f"输出文件已存在，拒绝覆盖 {args.output}")
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    try:
        guide = read_vocal(args.source, args.start, args.duration)
        print(f"W  ·  CPU  ·  {args.shift:+d} 半音  ·  {len(guide)/audio.SR:.3f} 秒", flush=True)
        save_new(args.output, convert(guide, args.shift))
    except (ValueError, RuntimeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
