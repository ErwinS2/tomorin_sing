"""Convert an isolated local vocal with the studio's CPU models."""
import argparse
import os
from pathlib import Path


VOICES = {"ddsp": "高音增强版", "adaptive": "自适应气声", "airflow": "基础气声", "regular": "常规版", "range": "全音域增强版"}


def ddsp_vocal(guide, shift, device, protect=True, support=True):
    import ddsp_pack
    import numpy as np
    from cover import voice, guide_auto
    from cover.ddsp import runtime
    from training.gpu_slot import gpu_slot
    from training import thermal
    with gpu_slot(device):
        paths = ddsp_pack.resolve()
        x, hz, _, _ = voice.analyze(guide, device, shift)
        reference = guide_auto.enhance(guide.copy(), hz, report={})
        if not np.array_equal(reference, guide):
            x, hz, _, _ = voice.analyze(reference, device, shift)
        voice.clean()

        def progress(done, total):
            if device == "cuda":
                thermal.pause_if_hot(block=True)
            print(f"DDSP {done}/{total}", flush=True)

        raw, refined, _ = runtime.render(reference, x, hz, shift, device, paths,
                                          protect=protect, progress=progress)
        return runtime.finish(raw, reference, hz, refined, shift, support=support)[0]


def convert(mode, guide, shift, *, body_dynamics=False):
    """Use the same inference code, noise seed and weak-syllable lift as the studio."""
    if mode == "ddsp":
        return ddsp_vocal(guide, shift, "cpu")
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
        prog="dry_vocal.py", description="在本机转换独唱干声，跳过分离、伴奏和混音。")
    parser.add_argument("source", type=Path, help="清唱音频，如 WAV、FLAC 或 M4A")
    parser.add_argument("output", type=Path, help="新建 WAV 或 FLAC 文件，保留已有文件")
    parser.add_argument("--voice", choices=VOICES, default="adaptive",
                        help="ddsp 高音增强版，range 全音域增强版，regular 常规版，adaptive 自适应气声（兼容默认），airflow 基础气声")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="DDSP 可选 CUDA")
    parser.add_argument("--no-ddsp-protect", action="store_true", help="关闭 DDSP 声码器前的基频保护")
    parser.add_argument("--no-ddsp-support", action="store_true", help="关闭 DDSP 成声后的弱音补偿")
    parser.add_argument("--body-dynamics", action="store_true", help="使用全音域增强版的本色力度控制")
    parser.add_argument("--shift", type=int, default=7, help="整数半音，默认 +7，原调填 0")
    parser.add_argument("--start", type=float, default=0., help="片段起点，单位为秒，默认从头开始")
    parser.add_argument("--duration", type=float, help="片段时长，至少 1 秒，默认处理至结尾")
    args = parser.parse_args(argv)
    if args.voice != "ddsp" and (args.device != "cpu" or args.no_ddsp_protect or args.no_ddsp_support):
        parser.error("CUDA 与 DDSP 保护开关仅适用于 --voice ddsp")
    if args.body_dynamics and args.voice != "range":
        parser.error("本色力度需要 --voice range")
    if args.output.suffix.lower() not in {".wav", ".flac"}:
        parser.error("输出文件须为 WAV 或 FLAC")
    if os.path.lexists(args.output):
        parser.error(f"输出文件已存在，拒绝覆盖 {args.output}")
    if not args.source.is_file():
        parser.error(f"找不到本地干声文件 {args.source}")

    # Select the offline CPU runtime before importing the inference stack.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "3"
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("未发现 CUDA，请检查驱动，或使用 --device cpu")
    from cover.audio import SR
    from training.air14_convert import read_vocal, save_new
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    try:
        guide = read_vocal(args.source, args.start, args.duration)
        print(f"{VOICES[args.voice]}  ·  {args.device.upper()}  ·  {args.shift:+d} 半音  ·  {len(guide)/SR:.3f} 秒",
              flush=True)
        try:
            if args.voice == "ddsp":
                dry = ddsp_vocal(guide, args.shift, args.device, not args.no_ddsp_protect, not args.no_ddsp_support)
            else:
                dry = convert(args.voice, guide, args.shift, body_dynamics=args.body_dynamics)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            parser.error(str(exc) if args.voice == "ddsp" else _model_error(exc))
        save_new(args.output, dry)
    except (ValueError, RuntimeError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
