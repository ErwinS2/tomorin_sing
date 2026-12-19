"""Opaque, server-shuffled listening trials with independently verified sets of G songs."""
from collections import OrderedDict
import hashlib
import json
import math
import re
import secrets
from threading import Lock

import soundfile as sf

from training.seven_listen import _regular, _revision

SONGS = ("搁浅", "普通朋友")
EXTRA_SONGS = ("浪漫血液", "黑色幽默")
PAIRS = {"final": ("E", "G2"), "model": ("E", "G"), "compression": ("G", "G2")}
FAILURES = (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError)


def check(condition):
    if not condition:
        raise ValueError("整曲验收记录与试听音轨不一致")


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate(base, titles=SONGS):
    """Require all ten matched deliveries. Do not gate blind playback on a subjective score."""
    manifest = base/"试听"/"验收.json"
    check(_regular(manifest,base) and manifest.stat().st_size<=2**20)
    stamps = {manifest:_revision(manifest)}
    data = manifest.read_bytes()
    rows = json.loads(data)
    check(set(rows)=={f"{i}/{kind}" for i in range(2) for kind in ("dry","mix")})
    files = {}
    for i,title in enumerate(titles):
        frames = rows[f"{i}/dry"]["frames"]
        check(type(frames) is int and frames>=44100)
        for kind in ("dry","mix"):
            row = rows[f"{i}/{kind}"]
            arms = row["versions"]
            check(row["title"]==title and row["pitch"]==7 and row["status"]["technical_passed"] is True
                  and row["frames"]==frames and number(row["seconds"]) and abs(row["seconds"]-frames/44100)<.01
                  and set(arms)==({"E","G"} if kind=="dry" else {"E","G","G2"})
                  and number(row["target_lufs"]) and number(row["spread"]) and 0<=row["spread"]<=.01)
            levels = []
            for key,record in arms.items():
                name = f"{i}/{key}_{kind}.wav"
                path = base/"试听"/name
                check(record["file"]==name and record["frames"]==frames and _regular(path,base))
                stamps[path] = _revision(path)
                info = sf.info(path)
                check(info.format in ("WAV","WAVEX") and info.frames==frames and info.samplerate==44100
                      and info.channels==2 and info.subtype=="PCM_24")
                level = record["output_lufs"]
                check(number(level) and abs(level-row["target_lufs"])<=.005000001
                      and number(record["output_peak"]) and record["output_peak"]<=-1.1)
                levels.append(level)
                with path.open("rb") as stream:
                    check(record["sha256"]==hashlib.file_digest(stream,"sha256").hexdigest())
                files[i,key,kind] = path
            check(max(levels)-min(levels)<=.010000001)
    check(all(_revision(p)==st for p,st in stamps.items()))
    return files, stamps, hashlib.sha256(data).hexdigest()


class _Album:
    def __init__(self,base,titles):
        self.base, self.titles = base, titles
        self.stamps = {}

    def current(self):
        return bool(self.stamps) and all(_regular(p,self.base) and _revision(p)==st
                                         for p,st in self.stamps.items())

    def prepare(self):
        if not self.current():
            self.files,self.stamps,self.revision = validate(self.base, self.titles)


class StudioDuels:
    def __init__(self,base):
        self.albums = (_Album(base, SONGS), _Album(base/"加测", EXTRA_SONGS))
        self.lock = Lock()
        self.rounds = OrderedDict()

    def available(self, extra=False):
        with self.lock:
            try:
                self.albums[int(extra)].prepare()
                return True
            except FAILURES:
                return False

    def start(self,song,mode="final"):
        check(type(song) is int and 0<=song<4 and isinstance(mode,str) and mode in PAIRS)
        with self.lock:
            album = self.albums[song//2]
            album.prepare()
            token = secrets.token_hex(16)
            pair = PAIRS[mode]
            # Pin each trial to its own validated file snapshot. A new publication
            # in either set must not change or invalidate the other pair.
            self.rounds[token] = song, mode, pair if secrets.randbits(1) else pair[::-1], album.stamps
            if len(self.rounds)>128:
                self.rounds.popitem(last=False)
        return dict(token=token)

    def reveal(self,token):
        with self.lock:
            if not isinstance(token,str) or token not in self.rounds:
                raise ValueError("盲听已过期，请重新载入。")
            song,_,order,stamps = self.rounds[token]
            album = self.albums[song//2]
            check(album.stamps is stamps and album.current())
            return dict(order=list(order))

    def audio(self,route):
        # Named files stay private even after reveal. Only slots belong in HTTP paths.
        match = re.fullmatch(r"/trial/([a-f0-9]{32})/([12])_(mix|dry)\.wav",route)
        if not match:
            return None
        token,slot,kind = match.groups()
        with self.lock:
            if token not in self.rounds:
                return None
            song,mode,order,stamps = self.rounds[token]
            if mode=="compression" and kind=="dry":
                return None
            album = self.albums[song//2]
            check(album.stamps is stamps and album.current())
            arm = order[int(slot)-1]
            if kind=="dry" and arm=="G2":
                arm="G"
            return album.files[song%2,arm,kind], album.revision
