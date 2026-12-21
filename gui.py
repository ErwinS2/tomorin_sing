"""Windows desktop controls for the local singing pipeline."""
from __future__ import annotations

import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from assets import ASSETS, digest, local_voice
from audition import harmony_skipped
from sing import (CURRENT_VOICES, STUDIO_VOICES, STUDIO_VERSION, V1_LABELS, VOICE_LABELS,
                  body_profile_available, default_voice)
from cover.listening import Listening
from cover import pitch_choices
from cover.pitch import backing_key

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "输入"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
FORMATS = ".wav .flac .mp3 .m4a .aac .ogg .opus .aiff .aif .wma".split()
PROGRESS = re.compile(r"^\[(\d+(?:\.\d+)?)%\]\s*(.*)$")
BG, CARD, FIELD = "#0E121B", "#171D29", "#0F141F"
TEXT, SOFT, DIM = "#EFF4FC", "#A3B1C7", "#6E7E96"
MINT, GOLD = "#67E3C0", "#FFC088"
QUALITY = {"full": "完整", "seven": "七模型", "guide": "导唱"}
BACKING_MODES = {"parts": "分声部移调", "smart": "鼓点保护", "classic": "整体移调"}
PITCH_OPTIONS = {k: f"{pitch_choices.LETTERS[k]} · {pitch_choices.LABELS[k]}" for k in pitch_choices.CHOICES}
FULLNESS = {"base": "现状", "dynamics": "自主力度", "source": "声源饱满", "both": "两者组合"}
HARMONIC_LEVELS = {"natural": "自然", "clean": "周期与噪声", "smooth": "谐波与清浊"}
VOICE_LEVELS = {"harmonic": HARMONIC_LEVELS, "silk": {"natural": VOICE_LABELS["silk"]},
                "archPitch": FULLNESS, **{key: {"natural": "自然 · 内置乐句规划"} for key in STUDIO_VOICES}}
OPTIONAL_VOICES = ("harmonic", "silk", *STUDIO_VOICES, "classic")
CLASSIC_LABEL = "TogetsuDo · 网络原版"
HISTORY_LABELS = {**VOICE_LABELS, "stage07": "发声细节", "classic": CLASSIC_LABEL}
CLASSIC_PAIR = ("tomori/tomori.pth", "tomori/tomori.index")


def classic_pair(checksum=digest):
    """The archived original is a pinned local pair. Never accept a client path."""
    pair = tuple(ROOT / "models" / name for name in CLASSIC_PAIR)
    for name, p in zip(CLASSIC_PAIR, pair):
        if not p.is_file() or p.resolve() != p or checksum(p) != ASSETS[name][1]:
            raise ValueError("网络原版的模型或索引未通过校验")
    return pair


def saved_preset(info):
    """Custom RVC reports are matched by both hashes, never by filename."""
    preset = info.get("voice_preset")
    if preset == "custom" and (info.get("model_sha256"), info.get("index_sha256")) == tuple(
            ASSETS[name][1] for name in CLASSIC_PAIR):
        return "classic"
    return preset


def saved_backing(info):
    """Unversioned renders used whole-track transposition."""
    backing = info.get("backing_mode")
    return backing if isinstance(backing, str) and backing in BACKING_MODES else "classic"


def mix_label(info):
    return "分轨混音" if info.get("mix_mode") == "ensemble" else "历史混音"


def harmony_available(voice, quality, lead):
    return voice in ("ddsp", *V1_LABELS) and (quality == "full" or (quality == "seven" and lead))


def production_note(info):
    key = info.get("pitch_engine")
    label = PITCH_OPTIONS[key] if key in pitch_choices.CHOICES else BACKING_MODES[saved_backing(info)]
    parts = ["伴奏原调" if info.get("backing_semitones") == 0 else label, mix_label(info)]
    if info.get("body_dynamics") is True:
        parts.append("本色力度")
    if harmony_skipped(info):
        parts.append("无独立和声")
    elif info.get("ai_harmony"):
        gain = info.get("harmony_gain_db", 0)
        parts.append(f"AI 和声 {gain:+g} dB" if isinstance(gain, (int, float)) else "AI 和声")
    status = info.get("production")
    if isinstance(status, dict):
        for key in ("plugins", "fallbacks"):
            items = status.get(key)
            if isinstance(items, list):
                parts.extend(v for v in items if isinstance(v, str) and v)
    return " · ".join(parts)


def experiment_available(preset):
    try:
        if preset == "harmonic":
            from assets import harmonic_preset
            harmonic_preset()
        elif preset == "silk":
            from assets import silk_preset
            silk_preset()
        elif preset == "ddsp":
            import ddsp_pack
            ddsp_pack.resolve()
        elif preset in V1_LABELS:
            from cover import v1_infer
            v1_infer.resolve(preset)
        elif preset == "stage06":
            from assets import stage06_preset
            stage06_preset()
        elif preset == "classic":
            classic_pair()
        else:
            return False
        return True
    except (ImportError, ValueError, OSError):
        return False


def separation_issue(quality, lead=False, dereverb=False):
    """Lightweight preflight. The render process checks the actual file hashes."""
    if quality not in ("full", "seven"):
        return ""
    try:
        from cover.full_separation import available
        if quality == "full":
            lead = dereverb = True
        if available(lead, dereverb):
            return ""
        if available(False, False):
            missing = []
            if lead and not available(True, False):
                missing.append("主唱分离")
            if dereverb and not available(False, True):
                missing.append("去混响")
            what = "、".join(missing) or "后处理"
            return f"缺少{what}模型，请补齐模型后刷新，或选七模型并关闭对应步骤。"
    except (ImportError, OSError, ValueError):
        pass
    return "七模型权重或运行环境不完整，请补齐后刷新，或使用独立导唱和伴奏。"


def default_song() -> str:
    if INPUT.is_dir():
        for path in sorted(INPUT.iterdir(), key=lambda f: f.stat().st_mtime_ns, reverse=True):
            if path.is_file() and path.suffix.lower() in FORMATS:
                return str(path)
    return ""


def command(song, quality, pitch, gain, index_rate, lead, clip=None, *,
            backing=None, room=.065, sections="", voice=None, formant=0,
            dereverb=False, fullness=None, backing_mode="parts", mix_mode="ensemble", compress=False,
            lift=False, auto_guide=False, ai_harmony=False, harmony_gain_db=0., pitch_engine=None,
            body_dynamics=False, ddsp_protect=None, ddsp_support=None):
    path = Path(song.strip().strip('"')).expanduser()
    if not path.is_file():
        raise ValueError("请选择已有的歌曲文件。")
    if pitch not in ("auto", "octave", "octave9", "post12"):
        try:
            pitch = int(pitch)
        except ValueError:
            raise ValueError("音高请输入 -12 到 12 之间的整数。") from None
        if not -12 <= pitch <= 12:
            raise ValueError("音高请设在 -12 到 12 半音之间。")
    if not -3 <= formant <= 3:
        raise ValueError("共振峰请设在 -3 到 +3 半音之间。")
    if voice is None:
        voice = default_voice()
    levels = VOICE_LEVELS.get(voice, FULLNESS)
    if fullness is None:
        fullness = next(iter(levels))
    if not isinstance(fullness, str) or fullness not in levels:
        raise ValueError("请选择该模型支持的声音方案。")
    if fullness != "base" and voice not in VOICE_LEVELS:
        raise ValueError("自主力度和声源饱满仅适用于「连续音高与清浊」。")
    if voice == "ddsp":
        index_rate = 0.
        if any(x is not None and type(x) is not bool for x in (ddsp_protect, ddsp_support)):
            raise ValueError("DDSP 保护开关无效")
    elif ddsp_protect is not None or ddsp_support is not None:
        raise ValueError("高音保护开关仅适用于 DDSP")
    elif voice in VOICE_LEVELS and index_rate != .52:
        raise ValueError("该音色的检索率固定为 52%。")
    if backing is not None:
        # The CLI detects an independent guide from --backing. Ignore stale UI switches.
        quality, lead, dereverb = "full", False, False
    elif quality not in ("seven", "full"):
        raise ValueError("请选择完整流程或七模型。")
    args = [str(PYTHON), "-u", str(ROOT / "sing.py"), str(path.resolve()),
            "--quality", quality, "--pitch", str(pitch), "--gain", f"{gain:g}",
            "--formant", f"{formant:g}",
            "--index-rate", f"{index_rate:.2f}", "--room", f"{room:g}"]
    if voice == "ddsp":
        if ddsp_protect is False:
            args.append("--no-ddsp-protect")
        if ddsp_support is False:
            args.append("--no-ddsp-support")
    if voice == "classic":
        model, index = classic_pair()
        args.extend(["--model", str(model), "--index", str(index)])
    else:
        args.extend(["--voice", voice])
    if backing is not None:
        music = Path(backing.strip().strip('"')).expanduser()
        if not music.is_file() or path.samefile(music):
            raise ValueError("请选择与导唱对齐的独立伴奏文件。")
        args.extend(["--backing", str(music.resolve())])
    elif sections.strip():
        for span in re.split(r"[,，;；]", sections):
            try:
                begin, end = map(float, span.split("-"))
                if not 0 <= begin < end < math.inf:
                    raise ValueError
            except ValueError:
                raise ValueError("纯伴奏区间请按秒填写，例如 0-15, 68.5-77。") from None
            args.extend(["--instrumental", str(begin), str(end)])
    if lead and quality != "full":
        args.append("--lead")
    if dereverb and quality == "seven":
        args.append("--dereverb")
    if fullness != "base":
        args.extend(["--fullness", fullness])
    if not isinstance(backing_mode, str) or backing_mode not in BACKING_MODES:
        raise ValueError("请选择有效的伴奏移调方式。")
    if mix_mode != "ensemble":
        raise ValueError("新作品仅支持分轨混音，请刷新工作室后重新套用参数。")
    args.extend(["--backing-mode", backing_mode, "--mix-mode", "ensemble"])
    if pitch_engine is not None:
        if backing_mode != "parts" or pitch_engine not in pitch_choices.CHOICES:
            raise ValueError("请选择有效的伴奏移调算法。")
        args.extend(["--pitch-engine", pitch_engine])
    if not isinstance(ai_harmony, bool):
        raise ValueError("AI 和声开关无效。")
    if ai_harmony:
        if backing is not None or not harmony_available(voice, quality, lead):
            raise ValueError("AI 和声需要气声音色和主唱分离。")
        if type(harmony_gain_db) not in (int, float) or not -12 <= harmony_gain_db <= 6:
            raise ValueError("和声音量请设在 −12 到 +6 dB 之间。")
        args.extend(["--ai-harmony", "--harmony-gain", f"{harmony_gain_db:g}"])
    if compress:
        args.append("--compress")
    if lift:
        args.append("--lift")
    if body_dynamics:
        if voice != "stage21":
            raise ValueError("本色力度仅适用于全音域增强版")
        if not body_profile_available(ROOT):
            raise ValueError("缺少本色力度校准文件，请刷新工作室。")
        args.append("--body-dynamics")
    if auto_guide:
        args.append("--auto-guide")
    if clip is not None:
        try:
            start, duration = map(float, clip)
        except ValueError:
            raise ValueError("起点和时长请填写秒数，例如 45 或 12.5。") from None
        if not math.isfinite(start) or start < 0 or not math.isfinite(duration) or duration < 1:
            raise ValueError("起点不能为负数，试听时长至少为 1 秒。")
        args.extend(["--start", str(start), "--duration", str(duration)])
    return args


def reset_mix(app):
    stage = app.default_voice in STUDIO_VOICES
    app.backing_mode.set("parts")
    app.pitch_engine.set(pitch_choices.DEFAULT)
    app.harmony_preference = None
    app.harmony_steps.set(0)
    app.compress.set(stage)
    app.lift.set(stage)
    app.body_dynamics.set(True)
    if hasattr(app, "ddsp_protect"):
        app.ddsp_protect.set(True)
        app.ddsp_support.set(True)
    app.auto_guide.set(stage)
    app.room.set(16 if stage else 13)


class Studio(tk.Tk):
    def __init__(self, song):
        super().__init__()
        self.title(f"tomorin_sing v{STUDIO_VERSION}  ·  本地翻唱工作室")
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.scale_factor = self.winfo_fpixels("1i") / 96
        self.process = None
        self.events = queue.Queue()
        self.log = deque(maxlen=500)
        self.log_window = None
        self.output = None
        self.selected = None
        self.source = tk.StringVar(value="song")
        self.backing = tk.StringVar()
        self.sections = tk.StringVar()
        self.room = tk.DoubleVar(value=13)
        self.backing_mode = tk.StringVar(value="parts")
        self.pitch_engine = tk.StringVar(value=pitch_choices.DEFAULT)
        self.ai_harmony = tk.BooleanVar(value=False)
        self.harmony_preference = None
        self.harmony_steps = tk.DoubleVar(value=0)
        self.compress = tk.BooleanVar(value=False)
        self.lift = tk.BooleanVar(value=False)
        self.body_dynamics = tk.BooleanVar(value=True)
        self.ddsp_protect = tk.BooleanVar(value=True)
        self.ddsp_support = tk.BooleanVar(value=True)
        self.auto_guide = tk.BooleanVar(value=False)
        self.song = tk.StringVar(value=song)
        self.quality = tk.StringVar(value="full")
        self.default_voice = CURRENT_VOICES[0]
        self.archive_open = False
        self.available_models = {}
        self.voice = tk.StringVar(value=self.default_voice)
        self.fullness = tk.StringVar(value="natural")
        self.scope = tk.StringVar(value="full")
        self.start = tk.StringVar(value="0")
        self.duration = tk.StringVar(value="30")
        self.lead = tk.BooleanVar(value=True)
        self.dereverb = tk.BooleanVar(value=True)
        self.quality.trace_add("write", self.quality_changed)
        self.pitch = tk.StringVar(value="5")
        self.formant_steps = tk.DoubleVar(value=0)
        self.gain_steps = tk.DoubleVar(value=0)
        self.index_percent = tk.DoubleVar(value=52)
        self.unlocked_rate = None
        self.status = tk.StringVar(value="准备就绪" if song else "请选择一首歌曲")
        self.progress = tk.DoubleVar(value=0)
        self.styles()
        self.build()
        self.sync()
        self.refresh(initial=True)
        self.update_idletasks()
        width = self.px(1116)
        height = self.px(738) + self.footer.winfo_reqheight()
        w = min(width, self.winfo_screenwidth() - self.px(36))
        h = min(height, self.winfo_screenheight() - self.px(108))
        self.geometry(f"{w}x{h}")
        self.minsize(min(w, self.px(568)), min(h, self.px(390)))
        self.bind("<Control-Return>", lambda _: self.run())
        self.bind("<Escape>", lambda _: self.cancel())
        self.bind("<MouseWheel>", self.scroll, add="+")
        self.song.trace_add("write", self.song_changed)
        self.scope.trace_add("write", lambda *_: self.sections.set(""))
        self.pitch.trace_add("write", self.pitch_hint)
        self.after(100, lambda: self.path_entry.xview_moveto(1))

    def px(self, n):
        return round(n * self.scale_factor)

    def styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        p = self.px
        font = ("Microsoft YaHei UI", -p(14))
        self.option_add("*TEntry*Font", font)
        s.configure(".", font=font, background=CARD, foreground=TEXT, borderwidth=0,
                    lightcolor=CARD, darkcolor=CARD, bordercolor=CARD, focuscolor=MINT)
        s.map(".", background=[("disabled", CARD), ("active", "#364e69")], foreground=[("disabled", DIM)])
        s.configure("TLabel", foreground=SOFT)
        s.configure("Plain.TFrame", background=BG)
        s.configure("Plain.TLabel", background=BG, foreground=SOFT)
        s.configure("Title.TLabel", background=BG, foreground=TEXT,
                    font=("Microsoft YaHei UI", 17, "bold"))
        s.configure("Section.TLabel", font=("Microsoft YaHei UI", -p(16), "bold"), foreground=TEXT)
        s.configure("Treeview", rowheight=p(28), font=("Microsoft YaHei UI", -p(13)),
                    fieldbackground=FIELD, background=FIELD, foreground=TEXT,
                    bordercolor=FIELD, lightcolor=FIELD, darkcolor=FIELD, relief="flat")
        s.configure("Treeview.Heading", background="#222D40", foreground=SOFT, padding=p(4),
                    font=("Microsoft YaHei UI", -p(13)), relief="flat")
        s.map("Treeview", background=[("selected", "#1C443F")], foreground=[("selected", MINT)])
        s.configure("Vertical.TScrollbar", background="#384961", troughcolor=FIELD,
                    arrowcolor=SOFT, arrowsize=p(12))
        s.configure("Value.TLabel", foreground=MINT, font=("Consolas", -p(15)))
        s.configure("TButton", background="#263145", padding=(p(11), p(6)), width=0, relief="flat")
        s.map("TButton", foreground=[("disabled", DIM)],
              background=[("disabled", CARD), ("pressed", FIELD), ("active", "#3b5777")])
        s.configure("Primary.TButton", background=MINT, foreground=FIELD,
                    font=("Microsoft YaHei UI", -p(15), "bold"), padding=(p(24), p(8)))
        s.map("Primary.TButton", foreground=[("disabled", DIM)],
              background=[("disabled", CARD), ("pressed", "#4CBFA1"), ("active", "#96FCDC")])
        for kind in ("TSpinbox", "TEntry"):
            pad = (p(6), p(6), p(15), p(6)) if kind == "TSpinbox" else p(6)
            s.configure(kind, fieldbackground=FIELD, insertcolor=TEXT, padding=pad,
                        arrowcolor=SOFT, arrowsize=p(14), borderwidth=1)
            s.map(kind, foreground=[("disabled", DIM)], fieldbackground=[("disabled", CARD)],
                  bordercolor=[("focus", MINT), ("!focus", "#344b67")])
        s.configure("Mode.Toolbutton", background=FIELD, foreground=SOFT,
                    anchor="center", padding=(p(11), p(6)))
        s.map("Mode.Toolbutton", background=[("selected", "#19443F"), ("active", "#294260")],
              foreground=[("disabled", DIM), ("selected", MINT)])
        s.configure("TCheckbutton", indicatorbackground=FIELD, indicatorforeground=FIELD,
                    indicatormargin=(0, 0, p(7), 0), indicatorsize=p(15))
        s.map("TCheckbutton", indicatorbackground=[("selected", MINT)],
              foreground=[("disabled", DIM), ("active", MINT)], background=[("active", CARD)])
        s.configure("Horizontal.TProgressbar", background=MINT, troughcolor="#24364f",
                    lightcolor=MINT, darkcolor=MINT, bordercolor=BG, thickness=p(6))
        s.configure("Horizontal.TScale", background=MINT, troughcolor=FIELD, bordercolor=CARD,
                    lightcolor=MINT, darkcolor=MINT, sliderlength=p(20), sliderthickness=p(15))
        s.map("Horizontal.TScale", background=[("disabled", DIM), ("active", "#affff2")])

    def build(self):
        p = self.px
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        canvas = self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(self, command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        self.form = ttk.Frame(canvas, style="Plain.TFrame", padding=(p(20), p(16), p(20), 0))
        window = canvas.create_window(0, 0, anchor="nw", window=self.form)
        self.form.columnconfigure(0, weight=1, uniform="deck")
        self.wide = None

        def resize(event=None):
            width = canvas.winfo_width()
            wide = width >= p(1040)
            if wide != self.wide:
                self.wide = wide
                self.form.columnconfigure(1, weight=int(wide), uniform="deck" if wide else "")
                self.right.grid(row=1 if wide else 2, column=int(wide), sticky="nsew",
                                padx=(p(7) if wide else 0, 0))
                self.left.grid(row=1, column=0, sticky="nsew", padx=(0, p(7) if wide else 0))
            needed = self.form.winfo_reqheight()
            canvas.itemconfigure(window, width=width, height=max(needed, canvas.winfo_height()))
            canvas.configure(scrollregion=(0, 0, width, needed))
            if needed > canvas.winfo_height():
                bar.grid(row=0, column=1, sticky="ns")
            else:
                bar.grid_remove()
                canvas.yview_moveto(0)

        header = ttk.Frame(self.form, style="Plain.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, p(16)))
        icon = tk.Canvas(header, width=p(45), height=p(34), bg=BG, highlightthickness=0)
        icon.pack(side="left")
        for i, size in enumerate((4, 10, 14, 7, 11, 4)):
            x = p(3 + i * 6)
            icon.create_line(x, p(17-size), x, p(17+size), capstyle="round",
                             fill=GOLD if i == 2 else MINT, width=p(3))
        ttk.Label(header, text=f"tomorin_sing v{STUDIO_VERSION}", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="高松灯  /  本地 AI 翻唱", style="Plain.TLabel").pack(side="left", padx=p(15))
        ttk.Button(header, text="输出目录", command=self.open_folder).pack(side="right")
        self.left = ttk.Frame(self.form, style="Plain.TFrame")
        self.right = ttk.Frame(self.form, style="Plain.TFrame")
        self.left.grid(row=1, column=0, sticky="nsew", padx=(0, p(7)))
        self.right.grid(row=1, column=1, sticky="nsew", padx=(p(7), 0))
        self.form.columnconfigure(1, weight=1, uniform="deck")
        self.form.rowconfigure(1, weight=1)
        self.wide = True
        canvas.bind("<Configure>", resize)
        self.form.bind("<Configure>", resize)

        def panel(parent, title, expand=False):
            frame = ttk.Frame(parent, padding=(p(17), p(11), p(17), p(13)))
            frame.pack(fill="both", expand=expand, pady=(0, p(12)))
            top = ttk.Frame(frame)
            top.pack(fill="x", pady=(0, p(6)))
            ttk.Label(top, text=title, style="Section.TLabel").pack(side="left")
            return frame, top

        def row(parent, title):
            frame = ttk.Frame(parent)
            frame.pack(fill="x", pady=p(4))
            ttk.Label(frame, text=title, width=9).pack(side="left")
            return frame

        def modes(parent, variable, labels):
            for text, value in labels:
                ttk.Radiobutton(parent, text=text, value=value, variable=variable,
                                command=self.sync, style="Mode.Toolbutton").pack(side="left", padx=(0, p(2)))

        source, top = panel(self.left, "音频输入")
        selector = ttk.Frame(top)
        selector.pack(side="right")
        modes(selector, self.source, [("歌曲分离", "song"), ("导唱＋伴奏", "guide")])
        file_row = row(source, "歌曲")
        self.file_label = file_row.winfo_children()[0]
        ttk.Button(file_row, text="选择文件", command=self.choose).pack(side="right", padx=(p(8), 0))
        self.path_entry = ttk.Entry(file_row, textvariable=self.song, width=1)
        self.path_entry.pack(side="left", fill="x", expand=True)
        self.back_row = row(source, "伴奏")
        ttk.Button(self.back_row, text="选择文件", command=lambda: self.choose(True)).pack(side="right", padx=(p(8), 0))
        self.back_entry = ttk.Entry(self.back_row, textvariable=self.backing, width=1)
        self.back_entry.pack(side="left", fill="x", expand=True)
        self.scope_row = scope = row(source, "生成范围")
        modes(scope, self.scope, [("整首", "full"), ("片段", "clip")])
        for title, var in [("开始 / 秒", self.start), ("时长 / 秒", self.duration)]:
            ttk.Label(scope, text=title).pack(side="left", padx=(p(10), p(4)))
            entry = ttk.Entry(scope, textvariable=var, width=6, justify="center")
            entry.pack(side="left")
            if var is self.start:
                self.start_entry = entry
            else:
                self.duration_entry = entry
        self.separator = ttk.Frame(source)
        self.separator.pack(fill="x")
        quality = row(self.separator, "人声分离")
        modes(quality, self.quality, [("完整流程", "full"), ("七模型", "seven")])
        stages = row(self.separator, "处理步骤")
        self.lead_switch = ttk.Checkbutton(stages, text="分离主唱与和声", variable=self.lead, command=self.sync)
        self.lead_switch.pack(side="left")
        self.dry_switch = ttk.Checkbutton(stages, text="去原混响", variable=self.dereverb, command=self.sync)
        self.dry_switch.pack(side="left", padx=p(16))
        self.separation_tip = ttk.Label(self.separator, foreground=MINT, wraplength=p(350))
        self.separation_tip.pack(anchor="w", padx=(p(81), 0))
        sections = row(self.separator, "纯伴奏段")
        ttk.Label(sections, text=" 秒，选填").pack(side="right")
        self.spans = ttk.Entry(sections, textvariable=self.sections, width=1)
        self.spans.pack(side="left", fill="x", expand=True)
        self.guide_tip = ttk.Label(source, text="请对齐两轨起点和节拍，时长差应在 0.1 秒以内。", foreground=MINT)
        self.note = ttk.Label(source, text="例如 0-15, 68-77，时间相对所选片段。", foreground=SOFT)
        self.note.pack(anchor="w", padx=(p(81), 0), pady=(p(2), 0))

        settings, top = panel(self.left, "高松灯音色", expand=True)
        ttk.Button(top, text="重置参数", command=self.reset).pack(side="right")
        self.voice_hint = ttk.Label(top)
        self.voice_hint.pack(side="left", padx=p(12))
        arch = ttk.Frame(settings)
        arch.pack(fill="x", pady=(0, p(4)))
        self.voice_buttons = {}
        self.archive_button = ttk.Button(arch, text="模型归档", command=self.toggle_archive)
        self.archive_button.grid(row=0, column=1, sticky="ew", padx=(0, p(4)), pady=p(2))
        voices = [("ddsp", VOICE_LABELS["ddsp"]), *V1_LABELS.items(), ("stage06", VOICE_LABELS["stage06"]), ("classic", CLASSIC_LABEL),
                  ("silk", VOICE_LABELS["silk"]), ("harmonic", VOICE_LABELS["harmonic"]),
                  ("archPitch", "连续音高与清浊"), ("selected", "联合精训 · 20 轮")]
        for i, (key, label) in enumerate(voices):
            button = ttk.Radiobutton(arch, text=label, value=key, variable=self.voice,
                                     command=self.sync, style="Mode.Toolbutton")
            slot = i + 1 if i else 0
            button.grid(row=slot//2, column=slot%2,
                        sticky="ew", padx=(0, p(4)), pady=p(2))
            self.voice_buttons[key] = button
        self.fullness_row = row(settings, "声音方案")
        self.mode_groups = {}
        for key, levels in VOICE_LEVELS.items():
            group = ttk.Frame(self.fullness_row)
            modes(group, self.fullness, [(v, k) for k, v in levels.items()])
            self.mode_groups[key] = group
        self.pitch_row = pitch = row(settings, "人声音高")
        ttk.Label(pitch, text="半音").pack(side="right")
        self.pitch_box = ttk.Spinbox(pitch, from_=-12, to=12, increment=1,
                                     textvariable=self.pitch, width=4, justify="center")
        self.pitch_box.pack(side="right", padx=p(5))
        ttk.Label(pitch, text="直接生成").pack(side="right")
        self.advice = ttk.Label(settings, foreground=MINT)
        self.advice.pack(anchor="w", pady=(p(3), p(11)))
        modes(row(settings, "伴奏移调"), self.pitch_engine,
              [(PITCH_OPTIONS[k], k) for k in pitch_choices.CHOICES])
        harmony = row(settings, "分轨混音")
        self.harmony_switch = ttk.Checkbutton(harmony, text="AI 和声", variable=self.ai_harmony,
                                             command=self.toggle_harmony)
        self.harmony_switch.pack(side="left")
        self.harmony_tip = ttk.Label(harmony, foreground=SOFT, wraplength=p(235))
        self.harmony_tip.pack(side="left", padx=p(8))
        controls = row(settings, "人声处理")
        ttk.Checkbutton(controls, text="自动优化导唱", variable=self.auto_guide).pack(side="left")
        ttk.Checkbutton(controls, text="弱唱补偿", variable=self.lift).pack(side="left", padx=p(8))
        self.body_switch = ttk.Checkbutton(controls, text="本色力度", variable=self.body_dynamics)
        self.ddsp_row = row(settings, "DDSP 2.0")
        ttk.Checkbutton(self.ddsp_row, text="基频保护", variable=self.ddsp_protect).pack(side="left")
        ttk.Checkbutton(self.ddsp_row, text="高音力度补偿", variable=self.ddsp_support).pack(side="left", padx=p(8))
        self.mix_options = mix_options = row(settings, "")
        ttk.Checkbutton(mix_options, text="双级压缩", variable=self.compress).pack(side="left")
        ttk.Label(mix_options, text="快压控制峰值，慢压平衡乐句音量", foreground=SOFT,
                  wraplength=p(220)).pack(side="left", padx=p(8))
        self.slider(row(settings, "共振峰"), self.formant_steps, -30, 30, .1, "{:+.1f} 半音")
        self.slider(row(settings, "人声音量"), self.gain_steps, -24, 24, 0.5, "{:+.1f} dB")
        self.harmony_slider = self.slider(row(settings, "和声音量"), self.harmony_steps, -24, 12, 0.5, "{:+.1f} dB")
        self.rate_row = row(settings, "索引率")
        self.rate_slider = self.slider(self.rate_row, self.index_percent, 0, 100, 0.01, "{:.0%}")
        self.room_row = row(settings, "成品混响")
        self.slider(self.room_row, self.room, 0, 60, .005, "{:.1%}")
        self.chart = tk.Canvas(settings, bg=FIELD, width=1, height=p(115), highlightthickness=0)
        self.chart.pack(fill="x", pady=(p(14), 0))
        self.chart.bind("<Configure>", self.draw_chart)

        history, top = panel(self.right, "作品对照", expand=True)
        self.reuse = ttk.Button(top, text="套用参数", command=self.apply_settings)
        self.reuse.pack(side="right")
        ttk.Button(top, text="刷新", command=self.refresh).pack(side="right", padx=p(7))
        box = ttk.Frame(history)
        box.pack(fill="both", expand=True, pady=(p(4), 0))
        columns = ("版本", "分离", "人声", "伴奏", "共振峰", "时长")
        self.listing = ttk.Treeview(box, columns=columns, show="headings", height=6, selectmode="browse")
        for title, width in zip(columns, (164, 56, 50, 50, 61, 56)):
            self.listing.heading(title, text=title)
            self.listing.column(title, width=p(width), stretch=title == "版本",
                                anchor="w" if title == "版本" else "center")
        scroll = ttk.Scrollbar(box, command=self.listing.yview)
        scroll.pack(side="right", fill="y")
        self.listing.configure(yscrollcommand=scroll.set)
        self.listing.pack(fill="both", expand=True)
        self.listing.bind("<<TreeviewSelect>>", self.select_take)
        self.listing.bind("<Double-Button-1>", lambda e: self.player.toggle() if self.listing.identify_row(e.y) else None)
        self.production_label = ttk.Label(history, foreground=SOFT, wraplength=p(430), justify="left")
        self.production_label.pack(anchor="w", pady=(p(6), 0))
        audition, top = panel(self.right, "分轨试听")
        self.open_take = ttk.Button(top, text="打开所在目录", command=lambda: self.open_folder(self.selected))
        self.open_take.pack(side="right")
        self.player = Listening(audition, p)
        self.player.pack(fill="x", pady=(p(5), 0))
        self.footer = ttk.Frame(self, style="Plain.TFrame", padding=(p(20), p(4), p(20), p(18)))
        self.footer.grid(row=1, column=0, columnspan=2, sticky="ew")
        status = ttk.Frame(self.footer, style="Plain.TFrame")
        status.pack(fill="x")
        self.percent = ttk.Label(status, text="0%", style="Plain.TLabel", foreground=MINT)
        self.percent.pack(side="right")
        ttk.Label(status, textvariable=self.status, width=1, style="Plain.TLabel").pack(
            side="left", fill="x", expand=True)
        ttk.Progressbar(self.footer, variable=self.progress, maximum=100).pack(
            fill="x", pady=(p(7), p(14)))
        buttons = ttk.Frame(self.footer, style="Plain.TFrame")
        buttons.pack(fill="x")

        def button(label, command, side="left", style="TButton"):
            widget = ttk.Button(buttons, text=label, command=command, style=style)
            widget.pack(side=side, padx=(0, p(7)) if side == "left" else (p(7), 0))
            return widget

        self.submit = button("生成整首", self.run, "right", "Primary.TButton")
        self.stop = button("取消", self.cancel, "right")
        button("运行日志", self.show_log)
        button("使用说明", self.show_help)

    def slider(self, parent, var, low, high, step, fmt):
        value = ttk.Label(parent, text=fmt.format(step * var.get()), width=9, anchor="e", style="Value.TLabel")
        value.pack(side="right")
        var.trace_add("write", lambda *_: value.configure(text=fmt.format(step * var.get())))
        slider = ttk.Scale(parent, from_=low, to=high, variable=var, orient="horizontal",
                           command=lambda v: var.set(round(float(v))))
        slider.pack(side="left", fill="x", expand=True)
        return slider

    def quality_changed(self, *_):
        self.lead.set(self.quality.get() == "full")
        self.dereverb.set(self.quality.get() == "full")

    def toggle_harmony(self):
        self.harmony_preference = self.ai_harmony.get()
        self.sync()

    def scroll(self, event):
        if event.widget.winfo_toplevel() == self and not isinstance(event.widget, ttk.Spinbox):
            if self.canvas.yview() != (0.0, 1.0):
                self.canvas.yview_scroll(-int(event.delta / 120), "units")

    def model_choices(self):
        current = self.default_voice in CURRENT_VOICES
        if current:
            self.archive_button.grid_remove()
        else:
            self.archive_button.grid()
        next_slot = 1 if current else 2
        for key, button in self.voice_buttons.items():
            if self.available_models.get(key, True) and (key == self.default_voice or
                    (key in CURRENT_VOICES if current else self.archive_open)):
                slot = 0 if key == self.default_voice else next_slot
                button.grid(row=slot//2, column=slot%2)
                if slot:
                    next_slot += 1
            else:
                button.grid_remove()
        self.archive_button.configure(text=("模型归档" if not self.archive_open else
                                            "收起归档" if self.voice.get() == self.default_voice else
                                            "回到默认音色"))

    def toggle_archive(self):
        self.archive_open = not self.archive_open
        if not self.archive_open:
            self.voice.set(self.default_voice)
        self.sync()

    def reset(self):
        self.archive_open = False
        self.voice.set(self.default_voice)
        self.quality.set("full")
        reset_mix(self)
        self.fullness.set(next(iter(VOICE_LEVELS[self.default_voice])))
        self.unlocked_rate = None
        self.pitch.set("5")
        self.formant_steps.set(0)
        self.gain_steps.set(0)
        self.index_percent.set(52)
        self.sections.set("")
        self.sync()

    def sync(self):
        busy = self.process is not None
        full = self.scope.get() == "full"
        guide = self.source.get() == "guide"
        self.file_label.configure(text="导唱" if guide else "歌曲")
        if guide:
            self.separator.pack_forget()
            self.note.pack_forget()
            self.back_row.pack(fill="x", pady=self.px(4), before=self.scope_row)
            self.guide_tip.pack(anchor="w", pady=self.px(5))
        else:
            self.back_row.pack_forget()
            self.guide_tip.pack_forget()
            self.separator.pack(fill="x")
            self.note.pack(anchor="w", padx=(self.px(81), 0), pady=(self.px(2), 0))

        def controls(parent):
            for widget in parent.winfo_children():
                if isinstance(widget, ttk.Frame):
                    controls(widget)
                elif isinstance(widget, (ttk.Button, ttk.Checkbutton, ttk.Radiobutton, ttk.Entry, ttk.Scale)):
                    widget.state(["disabled" if busy else "!disabled"])

        controls(self.left)
        quality = self.quality.get()
        self.lead_switch.configure(state="disabled" if busy or quality == "full" else "normal")
        self.dry_switch.configure(state="disabled" if busy or quality != "seven" else "normal")
        problem = "" if guide else separation_issue(quality, self.lead.get(), self.dereverb.get())
        self.separation_tip.configure(text=problem or {
            "full": "七模型提取人声，再分主唱、去混响。选七模型可逐项调整。",
            "seven": "Ugamii 七模型融合。相同选段会复用分轨。",
        }.get(quality, ""), foreground=GOLD if problem else MINT)
        preset = self.voice.get()
        if preset == "stage21" and body_profile_available(ROOT):
            self.body_switch.pack(side="left")
        else:
            self.body_switch.pack_forget()
        if preset == "ddsp":
            self.ddsp_row.pack(fill="x", pady=self.px(4), before=self.mix_options)
        else:
            self.ddsp_row.pack_forget()
        can_harmonize = preset != "ddsp" or self.available_models.get("stage21", False)
        eligible = can_harmonize and harmony_available(preset, "guide" if guide else quality, self.lead.get())
        enabled = eligible and (quality == "full" if self.harmony_preference is None else self.harmony_preference)
        self.ai_harmony.set(enabled)
        self.harmony_switch.configure(state="normal" if eligible and not busy else "disabled")
        self.harmony_slider.state(["!disabled" if enabled and not busy else "disabled"])
        if guide:
            note = "独立导唱没有可分离的和声轨"
        elif not can_harmonize:
            note = "AI 和声还需要安装全音域增强版"
        elif preset not in ("ddsp", *V1_LABELS):
            note = "请选择高音增强版、全音域增强版或常规版"
        elif not eligible:
            note = "请先开启主唱与和声分离"
        else:
            note = "只转换已有和声，多声部重叠时建议先试听" if enabled else "原和声保留在伴奏中"
        self.harmony_tip.configure(text=note)
        self.model_choices()
        fixed = preset in VOICE_LEVELS
        levels = VOICE_LEVELS.get(preset, FULLNESS)
        if not fixed or self.fullness.get() not in levels:
            self.fullness.set(next(iter(levels)))
        if fixed and len(levels) > 1:
            self.fullness_row.pack(fill="x", pady=self.px(4), before=self.pitch_row)
        else:
            self.fullness_row.pack_forget()
        for key, group in self.mode_groups.items():
            if key == (preset if fixed else "archPitch"):
                group.pack(side="left")
                for widget in group.winfo_children():
                    widget.state(["!disabled" if fixed and not busy else "disabled"])
            else:
                group.pack_forget()
        for key in ("archPitch", "selected"):
            if self.default_voice in CURRENT_VOICES:
                continue
            try:
                local_voice(key)
            except (ValueError, OSError):
                self.voice_buttons[key].state(["disabled"])
        if fixed:
            self.rate_row.pack_forget()
            if self.unlocked_rate is None:
                self.unlocked_rate = self.index_percent.get()
            self.index_percent.set(0 if preset == "ddsp" else 52)
        else:
            self.rate_row.pack(fill="x", pady=self.px(4), before=self.room_row)
            if self.unlocked_rate is not None:
                self.index_percent.set(self.unlocked_rate)
                self.unlocked_rate = None
        self.rate_slider.state(["disabled" if busy or fixed else "!disabled"])
        for entry in (self.start_entry, self.duration_entry):
            entry.configure(state="disabled" if full or busy else "normal")
        self.pitch_box.configure(state="disabled" if busy else "normal")
        button = self.voice_buttons[preset]
        missing = not busy and button.instate(["disabled"])
        if preset == "ddsp":
            hint = "缺少 DDSP 主唱依赖" if missing else "DDSP 6.3 · 22,000 步"
        else:
            hint = "缺少模型或配套索引" if missing else "固定索引率 52%" if fixed else "回退音色"
        self.voice_hint.configure(text=hint)
        self.pitch_hint()
        self.submit.configure(state="disabled" if busy else "normal",
                              text="正在生成" if busy else "生成整首" if full else "生成试听")
        self.stop.configure(state="normal" if busy else "disabled")
        self.reuse.configure(state="normal" if self.selected and not busy else "disabled")
        self.open_take.configure(state="normal" if self.selected else "disabled")

    def pitch_value(self):
        try:
            step = int(self.pitch.get())
            if abs(step) <= 12:
                return step
        except ValueError:
            pass
        raise ValueError("请输入 −12 到 +12 之间的整数半音。")

    def pitch_hint(self, *_):
        try:
            shift = Studio.pitch_value(self)
            key = shift if self.backing_mode.get()=="parts" and abs(shift)!=12 else backing_key(shift)
            tip = f"人声 {shift:+d} 半音  /  " + (f"伴奏 {key:+d} 半音" if key else "伴奏原调")
            if shift == 12 and self.ai_harmony.get():
                tip += "  /  AI 和声原调"
        except ValueError as exc:
            tip = str(exc)
        self.advice.configure(text=tip, foreground=MINT)
        self.draw_chart()

    def draw_chart(self, event=None):
        canvas, p = self.chart, self.px
        canvas.delete("all")
        width = canvas.winfo_width()
        if width <= p(240):
            return

        def label(x, y, text, color=SOFT, anchor="w"):
            canvas.create_text(x, p(y), anchor=anchor, text=text, fill=color,
                               font=("Microsoft YaHei UI", -p(13)))

        name = Path(self.song.get().strip('"')).name
        takes = getattr(self, "takes", {})
        records = [takes.get(self.selected, {}), *takes.values()]
        hz = next((r.get("input_hz_p10_median_p90") for r in records if r.get("input") == name
                   and (r.get("quality") == "guide") == (self.source.get() == "guide")), None)
        try:
            if not hz or len(hz) != 3 or not all(0 < float(f) < 2000 for f in hz):
                raise ValueError
            step = self.pitch_value()
            if abs(step) > 12:
                raise ValueError
        except (ValueError, TypeError):
            label(p(14), 24, "音域预览", TEXT)
            label(p(14), 57, "生成一次后，这里会显示原人声和预计演唱音域。")
            label(p(14), 85, "建议先选一段带有主唱和高音的副歌试听。")
            return
        projected = [v*2**(step/12) for v in hz]
        label(p(14), 19, "音域预览   ·   参考同名作品的中间 80% 音高", TEXT)
        label(width-p(13), 19, f"人声 {step:+d} 半音", MINT, "e")
        left, right = p(70), width-p(124)
        floor = min(65, hz[0], projected[0])
        span = math.log2(max(1046, hz[2], projected[2])/floor)
        for y, text, values, color in [(48, "原人声", hz, "#8FA9EA"), (76, "预计", projected, MINT)]:
            label(p(14), y, text)
            lo, center, hi = [left+(right-left)*math.log2(v/floor)/span for v in values]
            canvas.create_line(left, p(y), right, p(y), width=p(4), fill="#293549", capstyle="round")
            canvas.create_line(lo, p(y), hi, p(y), width=p(6), fill=color, capstyle="round")
            canvas.create_oval(center-p(5), p(y-5), center+p(5), p(y+5), fill=TEXT, outline=FIELD)
            label(width-p(13), y, f"{values[0]:.0f} – {values[2]:.0f} Hz", color, "e")
        warning = projected[2] > 750
        label(p(14), 99, "高音可能偏尖，建议对照原调。" if warning else "白点表示音高中位数，生成时将重新分析所选片段。",
              GOLD if warning else SOFT)

    def choose(self, backing=False):
        path = filedialog.askopenfilename(parent=self, title="选择伴奏" if backing else "选择音频",
            initialdir=INPUT if INPUT.is_dir() else ROOT,
            filetypes=[("音频文件", " ".join("*" + ext for ext in FORMATS)), ("所有文件", "*.*")])
        if path:
            (self.backing if backing else self.song).set(path)
            (self.back_entry if backing else self.path_entry).xview_moveto(1)

    def song_changed(self, *_):
        self.sections.set("")
        self.draw_chart()
        self.set_progress(0, "准备就绪" if self.song.get() else "请选择音频文件")

    def refresh(self, folder=None, *, initial=False):
        # Only inspect archived weights when neither current voice is installed.
        self.available_models = available = {key: experiment_available(key) for key in CURRENT_VOICES}
        if any(available.values()):
            available.update({key: False for key in self.voice_buttons if key not in CURRENT_VOICES})
            self.default_voice = next(key for key in CURRENT_VOICES if available[key])
        else:
            available.update({key: key != "stage20" and experiment_available(key)
                              for key in OPTIONAL_VOICES if key not in CURRENT_VOICES})
            self.default_voice = next((key for key in (*STUDIO_VOICES, "harmonic") if available[key]), "archPitch")
        if initial or not available.get(self.voice.get(), True):
            self.archive_open = False
            self.voice.set(self.default_voice)
            if initial:
                reset_mix(self)
        elif self.voice.get() != self.default_voice:
            self.archive_open = True
        self.takes = {}
        self.listing.delete(*self.listing.get_children())
        paths = sorted((ROOT / "输出").glob("*/处理记录.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
        for path in paths:
            try:
                info = json.loads(path.read_text("utf8"))
                if not next(path.parent.glob("成品*.wav"), None):
                    continue
                title = path.parent.name
                if re.search(r"_\d{8}_\d{6}_\d{6}$", title):
                    title = f"{Path(info['input']).stem[:14]}   {title[-13:-11]}:{title[-11:-9]}"
                preset = saved_preset(info)
                badge = "自训" if preset == "local" else HISTORY_LABELS.get(preset)
                if badge and badge not in title:
                    title = f"{badge}  {title}"
                mm, ss = divmod(int(info["duration_seconds"]), 60)
                shifts = [f"{info[k]:+d}" if info[k] else "原调"
                          for k in ("voice_semitones", "backing_semitones")]
                formant = info.get("formant_semitones", 0)
                mode = info.get("fullness", "base")
                levels = VOICE_LEVELS.get(preset, FULLNESS)
                if preset == "harmonic" and mode == "rich":
                    title = "饱满 · " + title
                elif mode in levels and mode != "base" and len(levels) > 1:
                    title = levels[mode] + " · " + title
                backing = saved_backing(info)
                title = mix_label(info) + " · " + title
                if harmony_skipped(info):
                    title = "无独立和声 · " + title
                elif info.get("ai_harmony"):
                    title = "AI 和声 · " + title
                if info["backing_semitones"] and backing != "classic":
                    key = info.get("pitch_engine")
                    label = PITCH_OPTIONS[key] if key in pitch_choices.CHOICES else BACKING_MODES[backing]
                    title = label + " · " + title
                values = ("  " + title, QUALITY.get(info["quality"], "自选"), *shifts,
                          f"{formant:+.1f}" if formant else "—", f"{mm:02d}:{ss:02d}")
            except (OSError, ValueError, TypeError, KeyError):
                continue
            self.takes[path.parent] = info
            self.listing.insert("", "end", iid=str(len(self.takes)-1), values=values)
        choice = folder or self.selected
        if self.takes:
            index = list(self.takes).index(choice) if choice in self.takes else 0
            self.listing.selection_set(str(index))
            self.listing.see(str(index))
            self.select_take()
        else:
            self.selected = None
            self.production_label.configure(text="")
            self.player.shutdown()
        self.sync()

    def select_take(self, event=None):
        if self.listing.selection():
            key = list(self.takes)[int(self.listing.selection()[0])]
            self.production_label.configure(text=production_note(self.takes[key]))
            if key != self.selected:
                self.selected = key
                self.player.load(key)
            self.reuse.configure(state="disabled" if self.process else "normal")
            self.open_take.configure(state="normal")
            self.draw_chart()

    def apply_settings(self):
        if self.process or not self.selected:
            return
        info = self.takes[self.selected]
        preset = saved_preset(info)
        if not self.available_models.get(preset, True) or (
                self.default_voice in CURRENT_VOICES and preset not in CURRENT_VOICES):
            self.set_progress(0, "旧音色已停用，原作品仍可试听。")
            return
        if preset not in ("archPitch", "selected") and not experiment_available(preset):
            self.set_progress(0, "该作品的声音模型已停用，仍可试听。")
            return
        self.archive_open = preset != self.default_voice
        self.voice.set(preset)
        self.backing_mode.set("parts")
        key = info.get("pitch_engine")
        self.pitch_engine.set(key if key in pitch_choices.CHOICES else pitch_choices.DEFAULT)
        migrated = info.get("mix_mode") != "ensemble"
        self.harmony_preference = not migrated and info.get("ai_harmony") is True
        self.harmony_steps.set(0 if migrated else info.get("harmony_gain_db", 0) * 2)
        self.compress.set(bool(info.get("compress")))
        self.lift.set(bool(info.get("lift")))
        if preset == "ddsp":
            self.ddsp_protect.set(info.get("ddsp_protect", True))
            self.ddsp_support.set(info.get("ddsp_support", True))
        if preset == "stage21":
            self.body_dynamics.set(info.get("body_dynamics") is True)
        self.auto_guide.set(bool(info.get("auto_guide")))
        mode = info.get("fullness", "base")
        levels = VOICE_LEVELS.get(preset, FULLNESS)
        self.fullness.set(mode if preset in VOICE_LEVELS and mode in levels else next(iter(levels)))
        pitch = info["voice_semitones"]
        self.pitch.set(str(pitch))
        self.formant_steps.set(round(info.get("formant_semitones", 0) * 10))
        selected_song = Path(self.song.get())
        if info["quality"] == "guide":
            if selected_song.name == info["input"]:
                self.source.set("guide")
                name = info.get("backing_input", "")
                if name and Path(name).name == name and (selected_song.parent / name).is_file():
                    self.backing.set(str(selected_song.parent / name))
                elif name != Path(str(self.backing.get())).name:
                    self.backing.set("")
        else:
            if selected_song.name == info["input"]:
                self.source.set("song")
            quality = "seven" if info["quality"] == "seven" else "full"
            self.quality.set(quality)
            self.lead.set(quality == "full" or bool(info.get("lead_only")))
            self.dereverb.set(quality == "full" or quality == "seven" and bool(info.get("dereverb")))
        if preset not in VOICE_LEVELS:
            self.unlocked_rate = None
            self.index_percent.set(round(info["index_rate"] * 100))
        self.gain_steps.set(info["vocal_gain_db"] * 2)
        self.room.set(info["room"] * 200)
        self.sections.set("")
        same = Path(self.song.get()).name == info["input"] and self.source.get() == "song"
        if same and self.scope.get() == "full" and info["offset_seconds"] == 0 and info.get("full_song", True):
            self.sections.set(", ".join(f"{a:g}-{b:g}" for a, b in info.get("instrumental_sections_seconds", [])))
        hint = "已套用参数，保留当前文件与范围" if info["quality"] in QUALITY else "原分离方式已停用，改用完整流程"
        if preset == "harmonic" and mode == "rich":
            hint = "饱满档已停用，改用自然档"
        if migrated:
            hint += "，新作品改用分轨混音，AI 和声已关闭"
        if saved_backing(info) != "parts" or (key is not None and key not in pitch_choices.CHOICES):
            hint += "，伴奏移调改用 A 现版"
        previous = info.get("backing_semitones")
        if isinstance(pitch, int) and isinstance(previous, int):
            if abs(pitch) == 12 and previous != 0:
                hint += f"，伴奏从 {previous:+d} 半音改为原调"
            elif abs(pitch) != 12 and previous != pitch and (migrated or saved_backing(info) != "parts"):
                hint += f"，伴奏从 {previous:+d} 改为 {pitch:+d} 半音"
        self.set_progress(0, hint + ("，请核对纯伴奏段" if self.sections.get() else ""))
        self.sync()

    def open_folder(self, path=None):
        try:
            if not path:
                path = ROOT / "输出"
                path.mkdir(exist_ok=True)
            os.startfile(path)
        except OSError as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self)

    def show_help(self):
        messagebox.showinfo("快速入门", (
            "先选歌曲，建议从带主唱的片段试听 20 到 40 秒。\n"
            "若有对齐的清唱和伴奏，可切到「导唱＋伴奏」。\n\n"
            "完整流程先用七模型提取人声，再分主唱并去混响。选择七模型可单独开关后两步。\n"
            "优先使用 DDSP 高音增强版。可切换到全音域增强版或常规版。\n"
            "A 现版、E élastique e3、C R3 保留包络。E 需要本机 FL Studio。\n"
            "分声部移调只分析一次伴奏，保持原调时跳过。\n"
            "手动 +12 时仅主唱升八度，AI 和声与伴奏保持原调。手动 −12 时主唱和 AI 和声降八度，伴奏保持原调。\n"
            "其他手动音高下，伴奏跟随人声移调。\n"
            "两种音色均可单独转换原有和声。若和声密集，先试听副歌。\n"
            "关闭 AI 和声可保留伴奏中的原和声。套用历史参数时，新作品统一使用分轨混音。\n"
            "动态 EQ 控制刺耳频段，染色和延迟随混音自动处理。成品混响可调到 0。\n"
            "自动优化导唱、弱唱补偿和双级压缩可分别开关。\n"
            "人声音高由模型按输入的半音数直接生成，默认升 5 个半音。\n"
            "共振峰只调音色，0 为关闭。高音偏薄可试 −1.0 半音，偏暗可试 +1.0 半音。\n"
            "两种音色的检索率固定为 52%。历史作品仍可试听。\n\n"
            "点波形定位，按 1–5 切轨。可用时按 6 听 AI 和声，7 听纯乐器。空格暂停。\n"
            "选择同曲其他版本可保留进度。\n"
            "套用参数后可微调，再次生成会另存一个版本。\n\n"
            "Ctrl+Enter 生成    Esc 取消    详细说明见 README.md"
        ), parent=self)

    def show_log(self):
        if not self.log_window or not self.log_window.winfo_exists():
            self.log_window = tk.Toplevel(self, bg=FIELD)
            self.log_window.title("tomorin_sing · 运行日志")
            self.log_text = tk.Text(self.log_window, bg=FIELD, fg=TEXT, wrap="word", width=78,
                                    height=24, relief="flat", padx=12, pady=12, font=("Consolas", 10))
            bar = ttk.Scrollbar(self.log_window, command=self.log_text.yview)
            bar.pack(side="right", fill="y")
            self.log_text.configure(yscrollcommand=bar.set)
            self.log_text.pack(fill="both", expand=True)
            self.update_log()
        self.log_window.deiconify()
        self.log_window.lift()

    def update_log(self):
        if self.log_window and self.log_window.winfo_exists():
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.insert("end", "\n".join(self.log))
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def set_progress(self, percent, message):
        percent = min(100, max(0, percent))
        self.progress.set(percent)
        self.percent.configure(text=f"{percent:.0f}%")
        self.status.set(message)

    def run(self):
        if self.process is not None:
            return
        try:
            guide = self.source.get() == "guide"
            if not guide:
                problem = separation_issue(self.quality.get(), self.lead.get(), self.dereverb.get())
                if problem:
                    raise ValueError(problem)
            if self.voice.get() == "archPitch":
                from assets import architecture_preset
                architecture_preset("archPitch")
            if self.voice.get() in OPTIONAL_VOICES and not experiment_available(self.voice.get()):
                raise ValueError("音色文件不完整或校验失败，请刷新后重新选择。")
            args = command(self.song.get(), self.quality.get(),
                           self.pitch_value(),
                           self.gain_steps.get() * 0.5, self.index_percent.get() / 100, self.lead.get() and not guide,
                           None if self.scope.get() == "full" else (self.start.get(), self.duration.get()),
                           backing=self.backing.get() if guide else None, room=self.room.get() * .005,
                           sections=self.sections.get(), voice=self.voice.get(), formant=self.formant_steps.get()/10,
                           dereverb=self.dereverb.get() and not guide, fullness=self.fullness.get(),
                           backing_mode="parts", pitch_engine=self.pitch_engine.get(),
                           ai_harmony=self.ai_harmony.get(), harmony_gain_db=self.harmony_steps.get() * .5,
                           compress=self.compress.get(), lift=self.lift.get(), auto_guide=self.auto_guide.get(),
                           ddsp_protect=self.ddsp_protect.get() if self.voice.get() == "ddsp" else None,
                           ddsp_support=self.ddsp_support.get() if self.voice.get() == "ddsp" else None,
                           body_dynamics=(self.voice.get() == "stage21" and body_profile_available(ROOT)
                                          and self.body_dynamics.get()))
            self.process = subprocess.Popen(
                args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
        except (ValueError, OSError) as exc:
            messagebox.showerror("无法开始", str(exc), parent=self)
            return
        self.output = None
        self.started = time.monotonic()
        self.cancelled = False
        self.closing = False
        self.log.clear()
        self.log.append(subprocess.list2cmdline(args))
        self.update_log()
        self.set_progress(0, "正在启动本地引擎…")
        self.sync()
        threading.Thread(target=self.read_process, args=(self.process,), daemon=True).start()
        self.after(100, self.poll)

    def read_process(self, process):
        with process.stdout:
            for line in process.stdout:
                self.events.put(line.strip())
        self.events.put(process.wait())

    def poll(self):
        changed = False
        while not self.events.empty():
            line = self.events.get_nowait()
            if isinstance(line, int):
                self.finish(line)
                return
            if not line:
                continue
            self.log.append(line)
            changed = True
            match = PROGRESS.match(line)
            if match and not self.cancelled:
                self.set_progress(float(match[1]), match[2])
            elif line.startswith("RESULT="):
                self.output = ROOT / line.removeprefix("RESULT=").strip()
        if changed:
            self.update_log()
        elapsed = int(time.monotonic() - self.started)
        self.percent.configure(text=f"{elapsed // 60:02d}:{elapsed % 60:02d}  ·  {self.progress.get():.0f}%")
        self.after(100, self.poll)

    def finish(self, code):
        self.process = None
        if self.closing:
            self.destroy()
            return
        self.update_log()
        error = None
        if self.cancelled:
            self.output = None
            self.set_progress(0, "已取消")
        elif code != 0 or not self.output or not self.output.is_file():
            self.output = None
            self.set_progress(0, "生成失败，请查看运行日志")
            error = list(self.log)[-1][:500] if code else "没有找到导出的音频文件。"
        else:
            self.refresh(self.output.parent)
            msg = "已生成  ·  " + self.output.name
            if self.takes.get(self.output.parent, {}).get("shared_stems"):
                msg += "   ·   原分轨已共享，编辑前请复制"
            self.set_progress(100, msg)
        self.sync()
        if error:
            messagebox.showerror("生成失败", error + "\n\n可在「运行日志」中查看详细信息。", parent=self)

    def cancel(self):
        if self.process and self.process.poll() is None:
            self.cancelled = True
            self.process.terminate()
            self.stop.configure(state="disabled")
            self.status.set("正在取消…")

    def close(self):
        if self.process and not messagebox.askyesno("停止生成", "歌曲尚未生成完毕，确定要停止并退出吗？", parent=self):
            return
        self.player.shutdown()
        if self.process:
            self.closing = True
            self.cancel()
        else:
            self.destroy()


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    app = Studio(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else default_song())
    try:
        app.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        app.cancel()
