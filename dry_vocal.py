"""Convert an isolated local vocal with the studio's CPU models."""
import argparse
import os
from pathlib import Path


VOICES = {"adaptive": "自适应气声", "airflow": "基础气声", "regular": "常规版", "range": "全音域增强版"}


def convert(mode, guide, shift, *, body_dynamics=False):
    """Use the same inference code, noise seed and weak-syllable lift as the studio."""
    from cover import voice, v1_infer
    from cover.voice_body import lift_voice

    preset = {"adaptive": v1_infer.ADAPTIVE, "airflow": v1_infer.AIRFLOW,
              "regular": v1_infer.ADAPTIVE, "range": v1_infer.RANGE}[mode]
    if body_dynamics and mode != "range":
        raise ValueError("本色力度仅适用于全音域增强版")
    v1_infer.resolve(preset, checksum=False)
    x, pitch, cuts, plan = voice.analyze(guide, "cpu", shift)
    if plan["rvc_semitones"] != shift or plan["vocal_post_semitones"] != 0:
        raise ValueError("声码器移调方案不匹配")
    plan.update(retrieval_mode="base", phrasing=False, noise_scale=.66666, synthesis_seed=2026)

    def progress(done, total):
        print(f"{VOICES[mode]} 干声分块 {done}/{total}", flush=True)

    dry = v1_infer.synthesize(preset, x, pitch, cuts, plan, "cpu", .52, guide, progress)
    dry = lift_voice(dry, pitch, enabled=True)
    if body_dynamics:
        from cover.voice_dynamics import enhance
        dry, _ = enhance(dry, guide, pitch, shift)
    return dry


def _model_error(exc):
    if isinstance(exc, FileNotFoundError):
        return "缺少歌声生成器或气声模型文件，请运行 python voicepack.py --download。"
    if isinstance(exc, KeyError):
        return "歌声生成器、索引或气声模型不匹配，请运行 python voicepack.py --check。"
    return str(exc)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="dry_vocal.py", description="在本机用 CPU 转换独唱干声，跳过分离、伴奏和混音。")
    parser.add_argument("source", type=Path, help="清唱音频，如 WAV、FLAC 或 M4A")
    parser.add_argument("output", type=Path, help="新建 WAV 或 FLAC 文件，保留已有文件")
    parser.add_argument("--voice", choices=VOICES, default="adaptive",
                        help="range 全音域增强版，regular 常规版，adaptive 自适应气声（兼容默认），airflow 基础气声")
    parser.add_argument("--body-dynamics", action="store_true", help="使用全音域增强版的本色力度控制")
    parser.add_argument("--shift", type=int, default=7, help="整数半音，默认 +7，原调填 0")
    parser.add_argument("--start", type=float, default=0., help="片段起点，单位为秒，默认从头开始")
    parser.add_argument("--duration", type=float, help="片段时长，至少 1 秒，默认处理至结尾")
    args = parser.parse_args(argv)
    if args.body_dynamics and args.voice != "range":
        parser.error("本色力度需要 --voice range")
    if args.output.suffix.lower() not in {".wav", ".flac"}:
        parser.error("输出文件须为 WAV 或 FLAC")
    if os.path.lexists(args.output):
        parser.error(f"输出文件已存在，拒绝覆盖 {args.output}")
    if not args.source.is_file():
        parser.error(f"找不到本地干声文件 {args.source}")

    # Select the offline CPU runtime before importing the inference stack.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "3"
    import torch
    from cover.audio import SR
    from training.air14_convert import read_vocal, save_new
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    try:
        guide = read_vocal(args.source, args.start, args.duration)
        print(f"{VOICES[args.voice]}  ·  CPU  ·  {args.shift:+d} 半音  ·  {len(guide)/SR:.3f} 秒",
              flush=True)
        try:
            dry = convert(args.voice, guide, args.shift, body_dynamics=args.body_dynamics)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            parser.error(_model_error(exc))
        save_new(args.output, dry)
    except (ValueError, RuntimeError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
