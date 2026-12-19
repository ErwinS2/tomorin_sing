"""Convert one local dry vocal with the W decoder and learned X mixer on CPU.

python -m training.blend15_convert input.wav output-X.wav --shift 7
"""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_name] = "3"

import numpy as np
import torch
from cover import air14_dual as dual, audio, blend15, infer11, voice
from cover.articulated import Switches
from cover.performance import Controls
from cover.voice_body import lift_voice
from training import air14_train, selected11, train11
from training.air14_convert import read_vocal, save_new
from training.blend15_train import load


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
    air_decoder = air14_train.load("cpu")
    air = dual.Air(air_decoder, guide, refined, "cpu")
    field = blend15.Guide(guide, refined, air_decoder, "cpu")
    mixer = load("cpu")
    torch.manual_seed(plan["synthesis_seed"])
    loaded = train11.bundle(weights, "cpu")
    model = loaded[1]
    original, tract = model.decode_detail, model.phones.forward
    chunk = 0

    def decode(z, hz, phone, lengths, speaker, acoustic, cues, controls, detail, initial, switch):
        nonlocal chunk
        if controls != Controls() or switch != Switches() or chunk >= len(cuts) - 1:
            raise ValueError("收到意外的解码条件或多余分块")
        n, start = hz.size(1), cuts[chunk]
        target = hz * (torch.arange(n, device=hz.device)[None] < lengths[:, None])
        fused = False

        def finish_tract(*args):
            nonlocal fused
            if fused:
                raise ValueError("同一分块不能重复融合")
            raw, curves = tract(*args)
            # Match W's frame offset and noise carrier. Guide.span handles
            # its own four-frame overlap, so pass the original cut to X.
            baseline = dual.fuse(raw, target, *air.span(max(0, start - 4), n))
            out, _ = blend15.rebalance(baseline, target, field.span(start, n), mixer)
            fused = True
            return out, curves

        # The hook is local to this synthesizer and active only before its
        # final nonlinearity. Neither decoder's shared module is patched.
        with patch.object(model.phones, "forward", finish_tract):
            result = original(z, hz, phone, lengths, speaker, acoustic, cues, controls,
                              detail, initial, switch)
        if not fused:
            raise ValueError("X 未完成当前分块的气实融合")
        chunk += 1
        return result

    def progress(done, total):
        print(f"X 干声分块 {done}/{total}", flush=True)

    with patch.object(model, "decode_detail", decode):
        dry = train11.synthesize(x, pitch, cuts, plan, "cpu", .52, guide, progress, loaded=loaded)
    result = lift_voice(dry, pitch, enabled=True)
    if chunk != len(cuts) - 1 or result.shape != (len(guide),) or not np.isfinite(result).all():
        raise ValueError("X 干声输出异常")
    return result


def main():
    parser = argparse.ArgumentParser(description="使用本地 X 气实融合模型转换单人干声，仅用 CPU。")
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
        print(f"X  ·  CPU  ·  {args.shift:+d} 半音  ·  {len(guide)/audio.SR:.3f} 秒", flush=True)
        save_new(args.output, convert(guide, args.shift))
    except (ValueError, RuntimeError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
