"""tomorin_sing · local conversion CLI used by gui.py."""
import argparse
import json
import math
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import shutil
import sys
import time
import traceback
import warnings

from assets import ROOT, VOICE_LABELS as INSTALLED_LABELS, digest, local_voice, architecture_preset
from cover import pitch_choices
from training import thermal
from training.gpu_slot import gpu_slot

STUDIO_VERSION = "2.0"
DDSP_LABEL = "高音增强版"
V1_LABELS = {"stage21": "全音域增强版", "stage15": "常规版", "stage20": "高音特化版", "stage14": "基础气声"}
CURRENT_VOICES = ("ddsp", "stage21", "stage15")
VOICE_LABELS = {**INSTALLED_LABELS, "stage11": "咬字与声区", **V1_LABELS, "ddsp": DDSP_LABEL}
STUDIO_VOICES = ("ddsp", *V1_LABELS, "stage06")
PERFORMANCE_VOICES = (*STUDIO_VOICES, "stage11")
# Saved projects store the original identifiers. Expose descriptive names at the CLI boundary.
VOICE_OPTIONS = {
    "ddsp": "ddsp",
    "high": "stage20",
    "range": "stage21",
    "regular": "stage15",
    "adaptive": "stage15",
    "airflow": "stage14",
    "articulation": "stage11",
    "resonance": "stage06",
    "harmonic": "harmonic",
    "silk": "silk",
    "voicing": "archPitch",
    "finetuned": "selected",
}


def voice_preset(name):
    if name in VOICE_OPTIONS:
        return VOICE_OPTIONS[name]
    if name in VOICE_OPTIONS.values():
        return name
    raise argparse.ArgumentTypeError("未知音色。可选 " + "、".join(VOICE_OPTIONS))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache" / "numba"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"rotary_embedding_torch\..*")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\.nn\.utils\.weight_norm")


def progress(percent, message):
    print(f"[{int(percent)}%] {message}", flush=True)


def body_profile_available(root):
    return (root / "训练记录/力度24/训练/正式校准.json").is_file()


def default_voice():
    """Prefer the latest installed voice. The render checks its complete manifest."""
    import ddsp_pack
    try:
        ddsp_pack.resolve(checksum=False)
        return "ddsp"
    except (OSError, ValueError):
        pass
    for key in V1_LABELS:
        try:
            from cover import v1_infer
            v1_infer.resolve(key, checksum=False)
        except (ImportError, ValueError, OSError):
            continue
        return key
    return "stage06"


def args_for(argv=None):
    parser = argparse.ArgumentParser(description=f"tomorin_sing v{STUDIO_VERSION} · 本机歌曲分离、DDSP 或 RVC 歌声转换及混音")
    parser.add_argument("--version", action="version", version=f"tomorin_sing v{STUDIO_VERSION}")
    parser.add_argument("song", type=Path, help="本地歌曲，指定 --backing 时为独立导唱")
    parser.add_argument("--backing", type=Path, help="与导唱对齐的独立伴奏，跳过歌曲分离")
    parser.add_argument("--quality", choices=["seven", "full"], default="full",
                        help="默认 full 使用七模型、主唱提取和去混响，seven 允许独立选择后两步")
    parser.add_argument("--lead", action="store_true", help="分离主唱，默认将和声保留在伴奏中")
    parser.add_argument("--ai-harmony", action="store_true",
                        help="分轨混音中检测并独立转换和声，DDSP 主唱配合全音域版和声，也可选 RVC 主唱")
    parser.add_argument("--harmony-gain", type=float, default=0.,
                        help="AI 和声相对自动混音的增益，-12 至 +6 dB")
    parser.add_argument("--dereverb", action="store_true", help="seven 模式下对导唱去混响，full 已启用")
    parser.add_argument("--pitch-motion", choices=["legacy", "voiced"], default="legacy",
                        help="咬字与共鸣模式的基频差分。legacy 复现原设置，voiced 只对相邻有声帧作差")
    parser.add_argument("--fullness", choices=["base", "dynamics", "source", "both", "natural", "clean", "smooth"],
                        help="harmonic 使用 natural 原自然、clean 周期与噪声、smooth 谐波与清浊。silk 为平滑高音，resonance 为咬字与共鸣。")
    parser.add_argument("--backing-mode", choices=["parts", "smart", "classic"],
                        help="parts 分声部移调，smart 保护鼓点，"
                             "classic 整条伴奏一起移调。伴奏保持原调时跳过移调处理")
    parser.add_argument("--pitch-engine", choices=pitch_choices.CHOICES,
                        help="分声部移调算法，" + "，".join(
                            f"{key}（{pitch_choices.LETTERS[key]} · {pitch_choices.LABELS[key]}）"
                            for key in pitch_choices.CHOICES))
    parser.add_argument("--mix-mode", choices=["ensemble"], default="ensemble",
                        help="分轨混音，优先使用本机插件")
    parser.add_argument("--pitch", default="auto", help="auto、octave（自动分担）、octave9（模型升9后升3）、post12（原调生成后升八度）或 -12 至 +12 的整数半音")
    parser.add_argument("--formant", type=float, default=0., help="共振峰偏移 -3 到 +3 半音，0 关闭，保持旋律音高")
    parser.add_argument("--gain", type=float, default=0, help="人声音量增益，单位 dB")
    parser.add_argument("--index-rate", type=float)
    parser.add_argument("--retrieval", choices=("base",), default="base", help=argparse.SUPPRESS)
    parser.add_argument("--room", type=float, default=.065, help="立体声混响量，0 至 0.3")
    parser.add_argument("--lift", action="store_true", help="变声后轻度补偿弱唱，最高 2.5 dB")
    parser.add_argument("--ddsp-protect", action=argparse.BooleanOptionalAction,
                        help="在声码器前保护高音基频，DDSP 默认开启")
    parser.add_argument("--ddsp-support", action=argparse.BooleanOptionalAction,
                        help="只补足持续高音的剩余力度缺口，DDSP 默认开启")
    parser.add_argument("--body-dynamics", action="store_true", help="本色力度仅适用于全音域增强版，在压缩前保留基频、增强主唱强弱变化")
    parser.add_argument("--compress", "--dual-compress", action="store_true", help="启用人声双级压缩与联动总线")
    parser.add_argument("--literal-backing", action="store_true", help="指定整数升降调时，伴奏按相同半音数移调，不取最近的八度")
    parser.add_argument("--auto-guide", action="store_true", help="变声前自动检查及优化导唱，保留原分轨")
    parser.add_argument("--phrasing",action="store_true",help="有周期证据时填补短漏音，保护辅音和换气")
    parser.add_argument("--noise-scale",type=float,help="生成器潜变量采样强度，0 到 1")
    parser.add_argument("--start", type=float, default=0, help="开始秒数")
    parser.add_argument("--duration", type=float, help="处理秒数，省略时一直到结尾")
    parser.add_argument("--instrumental", type=float, nargs=2, action="append", default=[],
                        metavar=("START","END"), help="标出纯器乐段起止秒数，相对所选片段，可重复")
    parser.add_argument("--output", type=Path, default=ROOT/"输出")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-cache", action="store_true", help="禁用分轨缓存")
    parser.add_argument("--independent-stems", action="store_true", help="单独保存 01/02，不复用相同分轨的硬链接")
    voices = parser.add_mutually_exclusive_group()
    voices.add_argument("--voice", type=voice_preset, metavar="MODE",
                        help="优先 ddsp（高音增强版），range（全音域增强版），regular（常规版，兼容原 adaptive 自适应气声）。"
                             "其他可用模式取决于本机已安装的音色。"
                             + " ".join(f"{key}（{VOICE_LABELS[value]}）"
                                        for key, value in VOICE_OPTIONS.items() if key not in ('ddsp','range','regular','adaptive')))
    voices.add_argument("--model", type=Path, help="其他可信 RVC v2 F0 推理权重")
    parser.add_argument("--index", type=Path, help="可信的配套 FAISS 索引，用于自定义模型")
    args = parser.parse_args(argv)
    args.voice = "custom" if args.model else (args.voice or default_voice())
    if args.voice == "ddsp":
        if args.index_rate not in (None, 0.):
            parser.error("DDSP 不使用检索索引，请省略 --index-rate")
        if args.noise_scale is not None:
            parser.error("DDSP 不使用 RVC 的 --noise-scale")
        args.index_rate = 0.
        args.ddsp_protect = args.ddsp_protect is not False
        args.ddsp_support = args.ddsp_support is not False
    elif args.ddsp_protect is not None or args.ddsp_support is not None:
        parser.error("基频保护与弱音补偿仅适用于 --voice ddsp")
    if args.body_dynamics and args.voice != "stage21":
        parser.error("本色力度仅适用于全音域增强版")
    if args.backing_mode is None:
        args.backing_mode = "parts"
    if args.backing_mode == "parts":
        args.pitch_engine = args.pitch_engine or pitch_choices.DEFAULT
    elif args.pitch_engine is not None:
        parser.error("--pitch-engine 需要分声部移调，请使用 --backing-mode parts")
    args.dual_compress = args.compress
    if args.fullness is None:
        args.fullness = "natural" if args.voice in ("harmonic","silk",*PERFORMANCE_VOICES) else "base"
    valid_modes = {"harmonic": ("natural","clean","smooth"), "silk": ("natural",),
                   **dict.fromkeys(PERFORMANCE_VOICES, ("natural",)), "archPitch": ("base","dynamics","source","both")}
    if args.fullness not in valid_modes.get(args.voice,("base",)):
        parser.error("档位与所选音色不匹配")
    if args.index_rate is None:
        args.index_rate = .52 if args.voice in ("archPitch","harmonic","silk",*PERFORMANCE_VOICES) else .55
    if args.voice != "ddsp" and args.voice in ("harmonic","silk",*PERFORMANCE_VOICES) and args.index_rate!=.52:
        parser.error("该音色固定使用 52% 检索")
    if args.voice in PERFORMANCE_VOICES and args.phrasing:
        parser.error("该音色已内置乐句控制，请关闭旧乐句修饰")
    if args.pitch_motion != "legacy" and args.voice != "stage06":
        parser.error("有声帧差分仅适用于咬字与共鸣模式")
    if args.noise_scale is None:
        args.noise_scale = .66666
    if args.pitch not in ("auto", "octave", "octave9", "post12"):
        try:
            args.pitch = int(args.pitch)
            if not -12 <= args.pitch <= 12:
                raise ValueError
        except ValueError:
            parser.error("音高应为 auto、octave、octave9、post12 或 -12 至 +12 的整数半音")
    for name, lo, hi in [("start", 0, math.inf), ("duration", 1, math.inf), ("gain", -12, 12),
                         ("index_rate", 0, 1), ("room", 0, .3), ("formant", -3, 3), ("noise_scale",0,1),
                         ("harmony_gain", -12., 6.)]:
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or not lo <= value <= hi):
            parser.error(f"{name} 超出范围 [{lo}, {hi}]")
    if args.literal_backing and (not isinstance(args.pitch,int) or args.backing_mode!="parts"):
        parser.error("伴奏同半音数移调需要整数音高和 parts 模式")
    if args.index and not args.model:
        parser.error("--index 需与自定义 --model 一起使用")
    for a, b in args.instrumental:
        if not 0 <= a < b < math.inf:
            parser.error("纯器乐时间段应满足 0 ≤ 起点 < 终点")
    for path in (args.song, args.backing, args.model, args.index):
        if path and not path.is_file():
            parser.error(f"找不到文件 {path}")
    if args.backing:
        if args.song.samefile(args.backing):
            parser.error("导唱与伴奏必须是不同文件")
        if args.lead or args.instrumental or args.dereverb:
            parser.error("--backing 不能与 --lead、--dereverb 或 --instrumental 同时使用")
        args.quality = "guide"
    elif args.quality == "full":
        args.lead = args.dereverb = True
    if args.ai_harmony and (args.voice not in ("ddsp", *V1_LABELS)
                            or args.backing or not args.lead):
        parser.error("AI 和声需要支持的气声音色和原曲主唱分离")
    if not args.ai_harmony and args.harmony_gain:
        parser.error("和声音量需要同时开启 --ai-harmony")
    # For a whole octave, keep pitch_plan's zero backing shift. Only an
    # explicit CLI --literal-backing should force the instruments up or down.
    if args.backing_mode=="parts" and isinstance(args.pitch,int) and abs(args.pitch)!=12:
        args.literal_backing = True
    return args


def prepare_stems(args, device):
    from cover import audio
    from cover import full_separation
    song, vocals, main, guide, stats = full_separation.extract(
        args.song, args.start, args.duration, args.lead, device, progress,
        dereverb=args.dereverb, cache=not args.no_cache)
    if args.dereverb:
        from cover.guide_integrity import recover

        def retry(stereo):
            progress(51, "导唱局部缺失，正在用单侧主唱复核去混响")
            with full_separation._thermal_guard(device):
                return full_separation.post.separate_stage(
                    stereo, full_separation.post.DRY, device,
                    lambda i, n: progress(51, f"复核去混响  {i}/{n}"))

        # The lead is still used verbatim for accompaniment subtraction. Never
        # commit a replacement guide to the separator's raw cache.
        guide, stats["guide_integrity"] = recover(main, guide, retry=retry)
        if stats["guide_integrity"]["changed"]:
            progress(51, "已恢复异常导唱区间，保留原主唱分轨和伴奏")
    separators = full_separation.separators(args.lead, args.dereverb)
    previous = stats.get("masks", [])
    intervals = [(a,b) for a,b in args.instrumental if [a+args.start,b+args.start] not in previous]
    audio.preserve_instrumentals(vocals, main, intervals)
    if guide is not main and guide is not vocals:
        audio.preserve_instrumentals(guide, guide, intervals)
    return song, vocals, main, guide, stats, separators


def run(args):
    started = time.monotonic()
    progress(1, "正在初始化音频引擎")
    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 CUDA，请检查显卡驱动和 PyTorch 安装。")
    with ExitStack() as resources:
        resources.enter_context(gpu_slot(device))
        return _run(args, device, started, release_gpu=resources.close)


def _run(args, device, started, *, release_gpu=None):
    is_ddsp = args.voice == "ddsp"
    if is_ddsp:
        import ddsp_pack
        resources = ddsp_pack.resolve()
        model, index, experiment = resources["singer.pt"], None, None
        if args.ai_harmony:
            from cover import v1_infer
            v1_infer.resolve(v1_infer.RANGE)
    elif args.voice in V1_LABELS:
        from cover import v1_infer
        model, index, experiment = v1_infer.resolve(args.voice)
    elif args.voice == "stage11":
        from training.selected11 import resolve
        model, index, experiment = resolve()
    else:
        model, index = (args.model, args.index) if args.model else local_voice(args.voice)
        experiment = architecture_preset(args.voice) if args.voice in ("archPitch","harmonic","silk","stage06") else None
    selected_hash = None
    if args.voice == "selected":
        selected_hash=digest(model)
        selected_state=json.loads((model.parent.parent/"状态.json").read_text("utf8"))
        if selected_state.get("best") != 20 or selected_state.get("best_sha")!=selected_hash:
            raise ValueError("净选模型正在更新，请稍后重新生成。")
        report=json.loads((model.parent.parent/f"评估-{selected_state['best']}.json").read_text("utf8"))
        if report["model_sha256"]!=selected_hash or report["index_sha256"]!=digest(index):
            raise ValueError("所选模型或索引与验证记录不匹配")
    import torch
    from cover import audio, voice
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    hw = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    progress(3, f"正在解码  ·  {hw}")
    guide_backing = None
    stem_stats = {}
    if args.backing:
        progress(5, "读取独立导唱与伴奏，跳过歌曲分离")
        vocals, guide_backing = audio.decode_guide(args.song, args.backing, args.start, args.duration)
        lead = guide = vocals
        song = vocals + guide_backing
        separators = []
    else:
        song, vocals, lead, guide, stem_stats, separators = prepare_stems(args, device)
        voice.clean()
    # Direct guides and all-cache hits may not have entered any GPU stage yet.
    if device == "cuda":
        thermal.pause_if_hot(block=True)
    n = len(song)
    progress(52, "RMVPE 正在分析旋律与音域")
    x, pitch, cuts, plan = voice.analyze(guide, device, args.pitch)
    voice.clean()
    guide_stats={}
    reference=guide
    if args.auto_guide:
        from cover.guide_auto import enhance
        import numpy as np
        progress(54, "根据发声区间检查导唱，保留原伴奏和时间轴")
        candidate=enhance(guide.copy(), pitch, report=guide_stats)
        if candidate.shape!=guide.shape or not np.isfinite(candidate).all():
            raise ValueError("优化导唱与原始分轨不符")
        if not np.array_equal(candidate,guide):
            progress(56,"复测优化后的导唱音高和断句")
            x,pitch,cuts,plan=voice.analyze(candidate,device,args.pitch)
            voice.clean()
            reference=candidate
        guide_stats["changed"]=reference is not guide
        del candidate
    if args.literal_backing:
        plan["automatic_backing_semitones"]=plan["backing_semitones"]
        plan["backing_semitones"]=args.pitch
    if plan["output_hz_p10_median_p90_estimate"][2] > 750:
        progress(57, "较高音区已超过 750 Hz，建议对照原调试听高音")
    progress(61, f"人声 {plan['voice_semitones']:+d} 半音，伴奏 {plan['backing_semitones']:+d} 半音  ·  加载音色")
    def update(done, total):
        progress(61+24*done/total, f"AI 歌声转换  {done}/{total}")
        if device == "cuda":
            thermal.pause_if_hot(block=True)
    if selected_hash and digest(model)!=selected_hash:
        raise ValueError("分离期间优选模型已更新，请重新生成以采用新版本。")
    plan["retrieval_mode"] = "none" if is_ddsp else args.retrieval
    plan.update(phrasing=args.phrasing, noise_scale=None if is_ddsp else args.noise_scale)
    if experiment:
        if args.voice in V1_LABELS:
            current = v1_infer.resolve(args.voice)[2]
        else:
            current = resolve()[2] if args.voice == "stage11" else architecture_preset(args.voice)
        if experiment != current:
            raise ValueError("分离期间实验模型已更新")
        plan["architecture"] = experiment
    if is_ddsp:
        from cover.ddsp import runtime
        plan.update(synthesis_seed=2026, index_rate=0., ddsp_protect=args.ddsp_protect,
                    ddsp_support=args.ddsp_support, engine="DDSP-SVC 6.3", training_step=22000,
                    generation_semitones=plan["rvc_semitones"])
        y, refined, plan["ddsp"] = runtime.render(
            reference, x, pitch, plan["generation_semitones"], device, resources,
            protect=args.ddsp_protect, seed=plan["synthesis_seed"], progress=update)
    elif args.voice in V1_LABELS:
        plan["synthesis_seed"] = 2026
        y = v1_infer.synthesize(args.voice, x, pitch, cuts, plan, device, args.index_rate, reference, update)
    elif args.voice == "stage11":
        from training import train11
        plan["synthesis_seed"]=2026
        loaded = train11.bundle(model,device)
        y = train11.synthesize(x,pitch,cuts,plan,device,args.index_rate,reference,update,loaded=loaded)
        del loaded
    elif args.voice == "stage06":
        from cover import stage06_infer, voiced_motion
        loaded = stage06_infer.bundle(model, index, device)
        loaded = voiced_motion.configure(loaded, plan, args.pitch_motion)
        y = stage06_infer.synthesize(x, pitch, cuts, plan, device, args.index_rate, reference,
                                     update, loaded=loaded)
        del loaded
    elif args.voice in ("harmonic","silk"):
        from cover import silk
        mode = "joint" if args.voice=="silk" else args.fullness
        loaded = silk.load_voice(model,index,device,args.index_rate,mode)
        y = voice.convert(x,pitch,cuts,plan,device,args.index_rate,n,update,loaded=loaded)
        del loaded
    elif args.fullness in ("source","both"):
        from cover.fullness import convert_source
        loaded = voice.load_voice(model, index, device, args.index_rate)
        y = convert_source(x, pitch, cuts, plan, device, args.index_rate, n, update, loaded=loaded)
        del loaded
    else:
        y = voice.convert(x, pitch, cuts, plan, device, args.index_rate, n, update, model, index)
    if selected_hash and digest(model)!=selected_hash:
        raise ValueError("变声期间优选模型已更新，请重新生成以采用新版本。")
    voice.clean()
    if plan["vocal_post_semitones"]:
        progress(85, "正在保护高音并完成剩余的人声移调")
        y = audio.shift_solo(y, plan["vocal_post_semitones"])
    if args.formant:
        from cover.formant import shift_formants
        progress(86, f"保持音高，调整共振峰 {args.formant:+g} 半音")
        y = shift_formants(y, args.formant, audio.SR)
    progress(86 if args.ai_harmony else 89, "恢复乐句动态与换气，匹配伴奏调性")
    # These voices already apply light guide following and onset protection.
    dry = y if args.voice in PERFORMANCE_VOICES else audio.ride_voice(reference, y)
    if args.fullness in ("dynamics","both"):
        from cover.fullness import reshape_dynamics
        dry = reshape_dynamics(dry, pitch, plan)
    if is_ddsp:
        dry, plan["body_contour"], plan["weak_note_support"] = runtime.finish(
            dry, reference, pitch, refined, plan["voice_semitones"],
            lift=args.lift, support=args.ddsp_support)
    elif args.lift:
        from cover.voice_body import lift_voice
        dry = lift_voice(dry, pitch, enabled=True)
    if args.body_dynamics:
        from cover.voice_dynamics import enhance
        dry, plan["body_contour"] = enhance(dry, reference, pitch, plan["voice_semitones"])
    del x, y, reference
    chorus = None
    stems, harmony_info = {}, {}
    if args.ai_harmony:
        from cover import harmony
        # Only the manual +12 setting with unshifted instruments is lead-only.
        # Auto and the dedicated octave presets can also yield a +12 lead.
        keep_pitch = args.pitch == 12 and plan["backing_semitones"] == 0
        harmony_steps = 0 if keep_pitch else plan["voice_semitones"]
        harmony_post = 0 if keep_pitch else plan["vocal_post_semitones"]
        progress(86, "检测独立和声，排除主唱残留" + (" · AI 和声保持原调" if keep_pitch else ""))
        chorus, harmony_info = harmony.convert(vocals, lead, harmony_steps, device,
            preset="stage21" if is_ddsp else args.voice, post=harmony_post, formant=args.formant,
            noise_scale=args.noise_scale, progress=lambda fraction, msg: progress(86+3*fraction,msg))
        if is_ddsp:
            harmony_info["voice_preset"] = "stage21"
        if not harmony_info["converted"]:
            progress(89,harmony_info["reason"])
        voice.clean()
    if args.backing_mode == "parts":
        from cover import music17 as backing_engine
        shift_stage = "一次分析伴奏各声部"
    else:
        from cover import backing as backing_engine
        shift_stage = "保护鼓点和镲片"
    # Subtract the *whole* original vocal before pitching. A second harmony on
    # top of an already transposed backing would leave the original singer in.
    source_band = guide_backing if args.backing else song - (vocals if args.ai_harmony else lead)
    shift_info = {}
    engine_opts = {"engine": args.pitch_engine} if args.pitch_engine else {}
    engine_name = pitch_choices.LABELS.get(args.pitch_engine, "伴奏移调")
    progress(90, "准备伴奏 · " + engine_name if plan["backing_semitones"] else "伴奏保持原调，跳过移调")
    backing = backing_engine.transpose(source_band, plan["backing_semitones"], device=device,
        mode=args.backing_mode, report=shift_info, **engine_opts,
        progress=lambda i,n: progress(90+3*i/n, f"{shift_stage}  {i}/{n}"))
    del source_band
    voice.clean()
    # All remaining processing is CPU-only. Let the next source separation
    # start while the isolated VST host renders the current song.
    if release_gpu is not None:
        release_gpu()
    progress(94, "匹配人声、伴奏和混响，检查输出峰值")
    from cover.ensemble import render
    mix, wet, dry, backing, metrics = render(song, backing, dry, guide, pitch, plan["voice_semitones"],
        args.gain, args.room, compress=args.compress, original_lead=lead, harmony=chorus,
        harmony_db=args.harmony_gain, stems=stems if args.ai_harmony else None,
        **({"parallel":True,"preserve_dynamics":True} if args.body_dynamics or is_ddsp else {}))
    if args.compress:
        plan["compressor"] = metrics["production"]["compressor"]
    metrics["production"]["fallbacks"][:0] = shift_info["fallbacks"]
    for message in metrics["production"]["fallbacks"]:
        progress(95, message)
    del pitch
    progress(96, "正在保存分轨、24 位成品和处理记录")
    name = args.model.stem if args.model else "高松灯"
    if not args.model:
        name += "_" + VOICE_LABELS[args.voice]
    folder = args.output.resolve() / f"{args.song.stem[:48]}_{args.quality}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    audio.save(folder/"01_原人声.wav", vocals)
    audio.save(folder/"02_原伴奏.wav", guide_backing if args.backing else song - vocals)
    if args.lead:
        audio.save(folder/"03_主唱.wav", lead)
        audio.save(folder/"04_和声.wav", vocals-lead)
    if args.dereverb:
        audio.save(folder/"08_去混响导唱.wav", guide)
    audio.save(folder/"05_AI干声.wav", dry)
    audio.save(folder/"06_AI人声混音轨.wav", wet)
    audio.save(folder/"07_混音用伴奏.wav", backing)
    if args.ai_harmony:
        audio.save(folder/"09_AI和声.wav", stems["harmony"])
        audio.save(folder/"10_纯乐器.wav", stems["music"])
    result = folder / f"成品_{name[:40]}_AI翻唱.wav"
    audio.save(result, mix, final=True)
    song_hash = digest(args.song)
    if stem_stats and stem_stats["source"] != song_hash:
        raise ValueError("生成期间原曲已变更，请重新选择歌曲")
    if song_hash == "2f2b8fabc5e2607672c6c63c16b1bdd839cbb1b8255e89eb15d9d5100ddc1cfe":
        attribution = ROOT/"输入"/"样例来源.md"
        if attribution.is_file():
            shutil.copyfile(attribution, folder/"样例来源.md")
    report = {
        "studio_version": STUDIO_VERSION,
        "full_song": args.start == 0 and args.duration is None,
        "independent_stems": args.independent_stems,
        "input": args.song.name, "input_sha256": song_hash, "offset_seconds": args.start,
        "duration_seconds": round(n/audio.SR, 6), "samples_per_channel": n, "sample_rate": audio.SR,
        "backing_mode": args.backing_mode, "mix_mode": args.mix_mode,
        "pitch_engine": args.pitch_engine,
        "backing_processing": shift_info,
        "ai_harmony":args.ai_harmony, "harmony_gain_db":args.harmony_gain,
        "harmony_processing":harmony_info,
        "dual_compress":args.compress,
        "body_dynamics":args.body_dynamics,
        "bits": 24, "hardware": hw, "quality": args.quality, "lead_only": args.lead,
        "separators": separators, "separation_cache": stem_stats,
        "dereverb": args.dereverb, "fullness": args.fullness,
        "voice": args.model.name if args.model else VOICE_LABELS[args.voice],
        "voice_preset": "custom" if args.model else args.voice,
        "formant_semitones": args.formant, "lift":args.lift, "compress":args.compress,
        "auto_guide":args.auto_guide, "guide_processing":guide_stats,
        "requested_pitch": args.pitch, **plan, "vocal_gain_db": args.gain, "room": args.room,
        "instrumental_sections_seconds": args.instrumental,
        **metrics, "elapsed_seconds": round(time.monotonic()-started, 2),
    }
    if args.backing:
        report.update(backing_input=args.backing.name, backing_sha256=digest(args.backing))
    if args.model:
        report.update(model_sha256=digest(model), index_sha256=digest(index) if index else None)
        # Browser training snapshots share filenames across runs. Restore the exact run.
        snapshot = model.resolve()
        if (snapshot.parent.parent.parent == ROOT/"训练记录"
                and snapshot.parent.parent.name.startswith("浏览器-")
                and snapshot.parent.name == "模型" and index
                and index.resolve() == snapshot.with_name("voice.index")):
            import hashlib
            key = hashlib.sha256(str(snapshot.relative_to(ROOT)).encode()).hexdigest()[:24]
            report.update(voice_preset="run"+key)
    elif is_ddsp:
        report.update(voice=DDSP_LABEL+" · DDSP-SVC 6.3", index_sha256=None,
                      model_sha256=ddsp_pack.FILES["singer.pt"][3],
                      encoder_sha256=ddsp_pack.FILES[ddsp_pack.ENCODER][3],
                      vocoder_sha256=ddsp_pack.FILES["vocoder/model.ckpt"][3])
    else:
        variant = VOICE_LABELS[args.voice]
        report.update(voice=f"{variant} RVC v2 40k (unofficial AI cover)",
                      model_sha256=selected_hash or digest(model), index_sha256=digest(index))
    if not args.independent_stems:
        from cover.storage import share_stems
        report["shared_stems"] = share_stems(folder, report)
        if report["shared_stems"]:
            progress(99, "已通过硬链接复用相同分轨，编辑 01/02 前请另存副本")
    (folder/"处理记录.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), "utf8")
    progress(100, f"完成  ·  用时 {report['elapsed_seconds']} 秒")
    print(f"RESULT={result}", flush=True)
    return result


if __name__ == "__main__":
    try:
        run(args_for())
    except Exception as exc:
        traceback.print_exc()
        print(f"处理失败  {exc}", file=sys.stderr)
        sys.exit(1)
