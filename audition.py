"""Synchronized local comparison player with a standalone Tk entry point."""
import json
import queue
import sys
import threading
import tkinter as tk
from contextlib import ExitStack
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
SR = 44100
TRACKS = ("AI 成品", "原曲", "AI 干声", "原人声", "原伴奏", "AI 和声", "纯乐器")
BASE_TRACKS = 5


def harmony_skipped(info):
    detail = info.get("harmony_processing")
    return isinstance(detail, dict) and detail.get("converted") is False


class Tracks:
    def __init__(self, folder, stack):
        self.info = json.loads((folder/"处理记录.json").read_text("utf8"))
        self.files = {}
        for name, pattern in [("mix", "成品*.wav"), ("vocals", "01_*.wav"),
                              ("music", "02_*.wav"), ("dry", "05_*.wav")]:
            self.files[name] = stack.enter_context(sf.SoundFile(next(folder.glob(pattern))))
        self.sources = {0: "mix", 2: "dry", 3: "vocals", 4: "music"}
        # Keep the original five shortcut keys stable. A skipped 09 is a silent DAW placeholder.
        for key, name, filename in [(5, "harmony", "09_AI和声.wav"), (6, "band", "10_纯乐器.wav")]:
            path = folder / filename
            if (name == "harmony" and harmony_skipped(self.info)) or not path.is_file() or path.is_symlink():
                continue
            self.files[name] = stack.enter_context(sf.SoundFile(path))
            self.sources[key] = name
        self.available = frozenset((*self.sources, 1))
        self.frames = self.files["mix"].frames
        if not self.frames or any(f.frames != self.frames or f.samplerate != SR
                                  or f.channels not in (1, 2) for f in self.files.values()):
            raise ValueError("分轨的长度或采样率不一致。")
        self.reference_gain = min(1., 10**((self.info["final_lufs"]-self.info["original_lufs"])/20))

    def read(self, which, start, count):
        def read_one(name):
            f = self.files[name]
            if f.tell() != start:
                f.seek(start)
            block = f.read(count, dtype="float32", always_2d=True)
            return block if f.channels == 2 else np.repeat(block, 2, axis=1)
        if which == 1:
            return (read_one("vocals")+read_one("music")) * np.float32(self.reference_gain)
        if which not in self.sources:
            raise ValueError("当前作品没有可试听的这条分轨。")
        return read_one(self.sources[which])

    def waveform(self, columns=240, which=0, stop=None):
        frames = max(1, (self.frames+columns-1)//columns)
        peaks = []
        for start in range(0, self.frames, frames):
            if stop is not None and stop.is_set():
                return []
            block = self.read(which, start, frames)
            peaks.append(float(np.max(np.abs(block)))**.65)
        return peaks


class Engine:
    def __init__(self, folder):
        self.folder = folder
        self.events = queue.SimpleQueue()
        self.stop = threading.Event()
        self.playing = False
        self.track = 0
        self.gain = .55
        self.seek = None
        self.position = 0
        self.waveforms = {}
        self.available = frozenset()

    def load_waveform(self, track):
        # Read a track on first selection, without moving the playback handles.
        try:
            with ExitStack() as stack:
                tracks = Tracks(self.folder, stack)
                self.waveforms[track] = tracks.waveform(which=track, stop=self.stop)
        except (OSError, RuntimeError, ValueError, StopIteration):
            self.waveforms[track] = self.waveforms[0]

    def work(self):
        try:
            with ExitStack() as stack:
                tracks = Tracks(self.folder, stack)
                tracks.info["samples_per_channel"] = tracks.frames
                self.available = tracks.available
                self.waveforms[0] = tracks.waveform(stop=self.stop)
                self.events.put((tracks.info, self.waveforms[0]))
                while not self.stop.is_set():
                    if self.seek is not None:
                        self.position, self.seek = self.seek, None
                    if not self.playing:
                        self.stop.wait(.025)
                        continue
                    if self.position >= tracks.frames:
                        self.position = 0
                    import sounddevice as sd
                    previous = self.track
                    with sd.OutputStream(channels=2, samplerate=SR, dtype="float32",
                                         blocksize=1024, latency="low") as stream:
                        while self.playing and not self.stop.is_set():
                            if self.seek is not None:
                                self.position, self.seek = self.seek, None
                            t, start = self.track, self.position
                            block = tracks.read(t, start, 1024)
                            if not len(block):
                                self.playing = False
                                break
                            if previous != t:
                                prev = tracks.read(previous, start, len(block))
                                fade = np.linspace(0, 1, len(block), dtype="f")[:, None]
                                block = prev*(1-fade) + block*fade
                            previous = t
                            block *= self.gain
                            stream.write(np.clip(block, -1, 1))
                            self.position = start + len(block)
        except Exception as exc:
            self.playing = False
            self.events.put(str(exc) or "试听所需的分轨不完整。")


def clock(frame):
    s = int(frame / SR)
    return f"{s//60:02d}:{s%60:02d}"


class Player(tk.Tk):
    """Use the same listening panel as the main window."""
    def __init__(self, initial=None):
        from cover.listening import Listening, BG, TEXT

        super().__init__()
        self.title("tomorin_sing · 分轨对照试听")
        self.configure(bg=BG)
        self.paths = sorted((ROOT / "输出").glob("*/处理记录.json"),
                            key=lambda p: p.stat().st_mtime_ns, reverse=True)
        self.paths = [p.parent for p in self.paths]
        if initial and (initial / "处理记录.json").is_file():
            initial = initial.resolve()
            self.paths = [initial] + [p for p in self.paths if p != initial]
        if not self.paths:
            self.withdraw()
            messagebox.showinfo("对照试听", "生成一首歌后即可对照试听。", parent=self)
            self.after_idle(self.destroy)
            return
        scale = self.winfo_fpixels("1i") / 96
        px = lambda n: round(n * scale)
        self.minsize(px(480), 1)
        self.resizable(True, False)
        font = ("Microsoft YaHei UI", -px(14))
        self.option_add("*TCombobox*Listbox.font", font)
        panel = tk.Frame(self, bg=BG, padx=px(18), pady=px(16))
        panel.pack(fill="both", expand=True)
        head = tk.Frame(panel, bg=BG)
        head.pack(fill="x", pady=(0, px(12)))
        tk.Label(head, text="对照试听", bg=BG, fg=TEXT,
                 font=("Microsoft YaHei UI", -px(19), "bold")).pack(side="left")
        select = ttk.Combobox(head, state="readonly", font=font, width=44,
                              values=[p.name for p in self.paths])
        select.current(0)
        select.pack(side="right", padx=(px(14), 0), fill="x", expand=True)
        player = Listening(panel, px)
        player.pack(fill="x")

        def choose(event=None):
            player.load(self.paths[select.current()])
            player.focus_set()

        select.bind("<<ComboboxSelected>>", choose)
        choose()


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    Player(Path(sys.argv[1]) if len(sys.argv)>1 else None).mainloop()
