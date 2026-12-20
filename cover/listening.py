"""Embeddable audition panel with optional harmony and instrument tracks."""
from pathlib import Path
import threading
import tkinter as tk

from audition import BASE_TRACKS, Engine, SR, TRACKS, clock, harmony_skipped


BG, FIELD = "#171D29", "#0F141F"
TEXT, SOFT, MINT = "#EFF4FC", "#98A7BD", "#67E3C0"
BAR, BUTTON = "#526784", "#242F41"


class Listening(tk.Frame):
    def __init__(self, parent, px):
        super().__init__(parent, bg=BG, takefocus=True)
        self.px = px
        self.engine = self.timeline = None
        self.resume = self.frames = 0
        self.track = 0
        self.volume = self.unmuted = 55
        self.message = "暂无可试听的作品"
        self.peaks = []
        self.drag_volume = False
        self.font = ("Microsoft YaHei UI", -max(1, px(13)))
        self.mono = ("Consolas", -max(1, px(12)))

        self.info = tk.Label(self, text="人声  —     /     伴奏  —", fg=SOFT, bg=BG, width=1,
                             font=self.font, anchor="w", bd=0, padx=0, pady=0)
        self.info.pack(fill="x", pady=(0, px(9)))
        self.wave = tk.Canvas(self, height=px(117), width=1, highlightthickness=0,
                              bg=FIELD, cursor="hand2")
        self.wave.pack(fill="x")
        self.wave.bind("<Configure>", self._wave)
        self.wave.bind("<Button-1>", self._scrub)
        self.wave.bind("<B1-Motion>", self._scrub)

        self.controls = tk.Canvas(self, height=px(46), width=1, bg=BG, highlightthickness=0)
        self.controls.pack(fill="x", pady=px(11))
        self.controls.bind("<Configure>", self._controls)
        self.controls.bind("<Button-1>", self._press)
        self.controls.bind("<B1-Motion>", self._slide)
        self.controls.bind("<Motion>", self._hover)

        main = tk.Frame(self, bg=BG, height=px(37))
        main.pack(fill="x")
        self.extra = tk.Frame(self, bg=BG, height=px(37))
        for row in (main, self.extra):
            row.grid_propagate(False)
            row.rowconfigure(0, weight=1)
        self.buttons = []
        for i, text in enumerate(TRACKS):
            modes = main if i < BASE_TRACKS else self.extra
            column = i if i < BASE_TRACKS else i - BASE_TRACKS
            modes.columnconfigure(column, weight=1)
            button = tk.Button(modes, text=f"{i+1}  {text}", width=1, bd=0, padx=0, pady=0,
                               font=self.font, relief="flat", cursor="hand2", takefocus=False,
                               activebackground=MINT, activeforeground=FIELD,
                               command=lambda idx=i: self.switch(idx))
            button.grid(row=0, column=column, sticky="nsew", padx=(px(5) if column else 0, 0))
            self.buttons.append(button)
            self.bind(str(i+1), lambda _, idx=i: self.switch(idx))
        self.bind("<space>", self.toggle)
        self.bind("<Left>", lambda _: self.jump(-5))
        self.bind("<Right>", lambda _: self.jump(5))
        self.bind("<Destroy>", lambda _: self.shutdown())
        self._buttons()
        self._timer = None

    def load(self, folder: Path):
        if self.engine:
            if self.frames:
                self.resume = self._position()
            self.engine.stop.set()
        self.message = "正在读取分轨…"
        self.frames = self.track = 0
        self.peaks = []
        self.info.configure(text="人声  —     /     伴奏  —")
        self.engine = Engine(Path(folder))
        self.engine.gain = self.volume / 100
        self._buttons()
        self._wave()
        self._controls()
        threading.Thread(target=self.engine.work, daemon=True).start()
        if self._timer is None:
            self._timer = self.after(50, self._refresh)

    def shutdown(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        if self.engine:
            self.engine.stop.set()
            self.engine = None
        self.frames = 0

    def _position(self):
        if not self.engine or not self.frames:
            return 0
        target = self.engine.seek
        return self.engine.position if target is None else target

    def toggle(self, event=None):
        if self.frames:
            self.engine.playing = not self.engine.playing
            self._controls()
            self.focus_set()
        return "break"

    def switch(self, num):
        if self.frames and num in self.engine.available:
            engine = self.engine
            self.track = engine.track = num
            if num not in engine.waveforms:
                engine.waveforms[num] = None
                threading.Thread(target=engine.load_waveform, args=(num,), daemon=True).start()
            self._buttons()
            self.focus_set()
        return "break"

    def _buttons(self):
        available = self.engine.available if self.frames else ()
        if any(i >= BASE_TRACKS for i in available):
            self.extra.pack(fill="x", pady=(self.px(5), 0))
        else:
            self.extra.pack_forget()
        for i, button in enumerate(self.buttons):
            active = self.frames and i == self.track
            if i >= BASE_TRACKS:
                self.extra.columnconfigure(i - BASE_TRACKS, weight=int(i in available))
                if i in available:
                    left = self.px(5) if any(k in available for k in range(BASE_TRACKS, i)) else 0
                    button.grid(padx=(left, 0))
                else:
                    button.grid_remove()
            button.configure(bg="#20423F" if active else BUTTON, fg=MINT if active else TEXT,
                             state="normal" if i in available else "disabled", disabledforeground=SOFT)

    def jump(self, seconds):
        if self.frames:
            self._seek(self._position() + int(seconds * SR))
        return "break"

    def _seek(self, frame):
        self.engine.seek = max(0, min(self.frames, frame))
        self._progress()
        self.focus_set()

    def _scrub(self, event):
        if self.frames:
            self._seek(round(self.frames * (event.x - self.left) / self.span))

    def _wave(self, event=None):
        c, p = self.wave, self.px
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        self.left, self.span = p(12), max(1, w - p(24))
        if not self.frames:
            c.create_text(w/2, h/2, text=self.message, font=self.font, fill=SOFT)
            return
        # Fit a fixed-density display to the available width without losing transients.
        n = min(len(self.peaks), max(1, self.span // max(1, p(4))))
        y = (h - p(21)) / 2
        self.bars = []
        self.mark = 0
        self.last_pos = None
        for i in range(n):
            a, b = i * len(self.peaks) // n, (i+1) * len(self.peaks) // n
            size = max(1, min(1, max(self.peaks[a:b])) * (y - p(10)))
            x = self.left + (i + .5) * self.span / n
            self.bars.append(c.create_line(x, y-size, x, y+size, fill=BAR, capstyle="round",
                                           width=max(1, self.span / n * .62)))
        for i in range(21):
            x = self.left + self.span * i / 20
            c.create_line(x, h-p(22), x, h-p(20 if i % 5 else 17), fill=BAR)
            if i % 5 == 0:
                anchor = "w" if i == 0 else "e" if i == 20 else "center"
                c.create_text(x, h-p(10), text=clock(self.frames*i//20), font=self.mono,
                              fill=SOFT, anchor=anchor)
        self.playhead = c.create_line(0, p(6), 0, h-p(22), fill=MINT, width=max(1, p(1)))
        self.handle = c.create_polygon(-p(4), p(4), p(4), p(4), 0, p(10), fill=MINT)
        self.head_x = 0
        self._progress()

    def _progress(self):
        pos = self._position()
        if pos == self.last_pos:
            return
        self.last_pos = pos
        self.controls.itemconfigure("time", text=clock(pos))
        mark = round(pos * len(self.bars) / self.frames)
        for bar in self.bars[min(mark, self.mark):max(mark, self.mark)]:
            self.wave.itemconfigure(bar, fill=MINT if mark > self.mark else BAR)
        self.mark = mark
        x = self.left + self.span * pos / self.frames
        for item in (self.playhead, self.handle):
            self.wave.move(item, x - self.head_x, 0)
        self.head_x = x

    def _controls(self, event=None):
        c, p = self.controls, self.px
        c.delete("all")
        w, y = c.winfo_width(), c.winfo_height()/2
        x, r = p(59), p(21)
        self.playing = bool(self.engine and self.engine.playing)
        c.create_oval(x-r, y-r, x+r, y+r, fill=MINT if self.frames else BAR, outline="")
        if self.playing:
            for dx in (-p(4), p(4)):
                c.create_line(x+dx, y-p(8), x+dx, y+p(8), fill=FIELD, width=p(4))
        else:
            c.create_polygon(x-p(5), y-p(9), x+p(9), y, x-p(5), y+p(9), fill=FIELD)
        for sign in (-1, 1):
            x = p(59 + sign * 43)
            c.create_arc(x-p(10), y-p(10), x+p(10), y+p(10), style="arc",
                         start=46 if sign > 0 else 134, extent=305*sign, outline=SOFT, width=p(2))
            c.create_polygon(x+sign*p(9), y-p(5), x+sign*p(9), y-p(12),
                             x+sign*p(3), y-p(8), fill=SOFT)
            c.create_text(x, y, text="5", fill=TEXT, font=self.mono)
        font = ("Consolas", -max(1, p(15)))
        c.create_text(p(132), y, text=clock(self._position()), anchor="w", font=font,
                      fill=TEXT, tags="time")
        c.create_text(p(186), y, text=f"/  {clock(self.frames)}", anchor="w", font=font, fill=SOFT)
        self.end = w - p(47)
        self.start = max(p(302), self.end - p(110))
        x = self.start - p(29)
        c.create_polygon(x-p(9), y-p(3), x-p(5), y-p(3), x, y-p(8), x, y+p(8),
                         x-p(5), y+p(3), x-p(9), y+p(3), fill=SOFT)
        if self.volume:
            for rad in (5, 9):
                c.create_arc(x-p(rad), y-p(rad), x+p(rad), y+p(rad), style="arc",
                             start=-45, extent=90, outline=SOFT, width=p(2))
        else:
            for d in (-1, 1):
                c.create_line(x+p(4), y+d*p(3), x+p(10), y-d*p(3), fill=SOFT, width=p(2))
        thumb = self.start + (self.end-self.start) * self.volume / 100
        for stop, color in ((self.end, BAR), (thumb, MINT)):
            c.create_line(self.start, y, stop, y, fill=color, width=p(3), capstyle="round")
        c.create_oval(thumb-p(5), y-p(5), thumb+p(5), y+p(5), fill=TEXT, outline="")
        c.create_text(w, y, text=f"{self.volume}%", anchor="e", fill=SOFT, font=self.mono)

    def _hover(self, event):
        hot = (self.frames and event.x < self.px(120)) or (
            self.start - self.px(45) < event.x < self.end + self.px(8))
        self.controls.configure(cursor="hand2" if hot else "")

    def _press(self, event):
        self.focus_set()
        x, p = event.x, self.px
        self.drag_volume = self.start - p(10) <= x <= self.end + p(8)
        if self.drag_volume:
            self._slide(event)
        elif self.start - p(45) <= x < self.start - p(10):
            self.volume = 0 if self.volume else self.unmuted
            self._volume()
        elif x < p(120):
            if p(35) <= x <= p(83):
                self.toggle()
            else:
                self.jump(-5 if x < p(35) else 5)

    def _slide(self, event):
        if self.drag_volume:
            fraction = (event.x - self.start) / max(1, self.end - self.start)
            self.volume = max(0, min(100, round(100 * fraction)))
            if self.volume:
                self.unmuted = self.volume
            self._volume()

    def _volume(self):
        if self.engine:
            self.engine.gain = self.volume / 100
        self._controls()

    def _refresh(self):
        engine = self.engine
        if engine and not engine.events.empty():
            result = engine.events.get_nowait()
            if isinstance(result, str):
                self.frames = 0
                self.message = "无法试听，请检查分轨文件或默认播放设备"
            else:
                info, self.peaks = result
                self.frames = info["samples_per_channel"]
                key = (info.get("input_sha256", engine.folder), info.get("offset_seconds", 0),
                       self.frames)
                if key == self.timeline and self.resume < self.frames:
                    engine.seek = self.resume
                self.timeline = key
                voice = info.get("voice_semitones", 0)
                backing = info.get("backing_semitones", 0)
                def key_label(tone):
                    return f"{tone:+d} 半音" if tone else "原调"
                detail = "无独立和声" if harmony_skipped(info) else "44.1 kHz"
                self.info.configure(text=f"人声 {key_label(voice)}     /     伴奏 {key_label(backing)}"
                                    f"      ·      {info['final_lufs']:.1f} LUFS      ·      {detail}")
            self._buttons()
            self._wave()
            self._controls()
        if self.frames:
            peaks = engine.waveforms.get(self.track)
            if peaks and peaks is not self.peaks:
                self.peaks = peaks
                self._wave()
            if self.playing != engine.playing:
                self._controls()
            self._progress()
        self._timer = self.after(50, self._refresh)
