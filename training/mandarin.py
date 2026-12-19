"""Matched, resumable Mandarin listening set. python -m training.mandarin"""
from __future__ import annotations

import json
import os
import time
import hashlib
import http.client
from pathlib import Path

from sing import ROOT
from assets import local_voice, digest, verified
import numpy as np
import torch
from cover import audio, voice, full_separation, stem_library  # stem_library is used by historical audits.
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training.choose_mandarin import read, path_for, WORK, MANIFEST, WINDOW, LENGTH, MUSIC
from training.longrun import atomic
from training.paired_check import praat, compare_pitch
from training.thermal import pause_if_hot

OUT = ROOT/"输出"/"华语对照"
STATE = WORK/"进度.json"
SR = audio.SR
MARGIN = (WINDOW-LENGTH)//2
CORE = slice(MARGIN*SR, (MARGIN+LENGTH)*SR)
RATE = .52
PRESETS = ("classic", "selected", "epoch60", "high")


def models():
    paths = {"classic": (verified("tomori/tomori.pth"), verified("tomori/tomori.index"))}
    labels = {"classic":"经典 · TogetsuDo", "epoch60":"联合精训 · 60轮"}
    for key in PRESETS[1:]:
        model, index = paths[key] = local_voice(key)
        home = model.parent.parent
        s = read(home/"状态.json")
        if s["status"] != "done":
            raise ValueError("训练尚未完成")
        epoch = 60 if key == "epoch60" else s["best"]
        if key != "epoch60":
            labels[key] = ("高音增补 · 60+" if key == "high" else "联合精训 · ")+str(epoch)+"轮"
        info = read(home/f"评估-{epoch}.json")
        if info["model_sha256"] != digest(model) or info["index_sha256"] != digest(index):
            raise ValueError(f"{key} 的权重或索引与评估时不同")
    return paths, {k:dict(label=labels[k],model=digest(m),index=digest(i)) for k,(m,i) in paths.items()}


def yield_to_studio():
    while True:
        conn = http.client.HTTPConnection("127.0.0.1",17862,timeout=2)
        try:
            conn.request("GET","/api/job")
            job = json.loads(conn.getresponse().read())
        except (OSError,ValueError,http.client.HTTPException):
            return
        finally:
            conn.close()
        if job.get("status") not in ("busy","stopping"):
            return
        torch.cuda.empty_cache()
        time.sleep(4)


def match_loudness(mixes):
    """Fade all four equally and lower the common LUFS target for the highest peak."""
    peak = -100.
    for y in mixes:
        ramp = np.sin(np.linspace(0,np.pi/2,round(.075*SR)))**2
        y[:len(ramp)] *= ramp[:,None]
        y[-len(ramp):] *= ramp[::-1,None]
        y *= np.float32(audio.gain(-16-audio.loudness(y)))
        peak = max(peak, audio.true_peak(y))
    delta = min(0., -1.12-peak)
    for y in mixes:
        y *= np.float32(audio.gain(delta))
    return round(float(-16+delta),3)


class Session:
    def __init__(self, *, bundle=None, music=MUSIC, out=OUT, state=STATE):
        self.pool = {}
        self.paths, self.identities = bundle or models()
        self.keys = tuple(self.paths)
        self.music, self.out, self.state = music, out, state
        self.voices, self.generators, self.indices = {}, {}, {}
        self.pitch = None

    def analyze(self, y, step):
        if self.pitch is None:
            from vendor.rvc.rmvpe import RMVPE
            self.pitch = RMVPE(str(verified("rmvpe.pt")),False,device="cuda")
        return voice.analyze(y, "cuda", step, pitch_model=self.pitch)

    def convert(self, guide, backing, step, keys=PRESETS, *, dry_out=None, profiles=None,
                inference_out=None):
        x,f0,cuts,plan = self.analyze(guide,step)
        stats = {}
        corrected = enhance(guide.copy(),f0,report=stats)
        if not np.array_equal(guide, corrected):
            x,f0,cuts,plan = self.analyze(corrected,step)
        stats["pitch_plan"] = {k: int(plan[k]) for k in (
            "voice_semitones", "rvc_semitones", "vocal_post_semitones", "backing_semitones")}
        base = audio.shift_stereo(backing,plan["backing_semitones"])
        # Use an independent pitch detector on the source and the processed dry vocals.
        src = audio.resample(guide[CORE].mean(axis=1),SR,16000)
        profile = praat(src)
        energy = audio.rms10(src,16000)
        if ((profile>75)&(energy>.05*np.percentile(energy,97))).sum() < 550:
            return None
        mixes, records, features = [], {}, {}
        for key in keys:
            if key not in self.voices:
                if not self.voices:
                    self.hubert = voice.load_hubert("cuda")
                m, idx = self.paths[key]
                if m not in self.generators:
                    self.generators[m] = voice.load_synth(m,"cuda")
                if idx not in self.indices:
                    self.indices[idx] = voice.Retrieval(idx)
                self.voices[key] = self.hubert, *self.generators[m], self.indices[idx]
            cfg = {} if profiles is None else profiles[key]
            if set(cfg) - {"phrasing","noise_scale","synthesis_seed"}:
                raise ValueError("对照参数只能更改推理选项")
            variant = dict(plan, **cfg)
            y = voice.convert(x,f0,cuts,variant,"cuda",RATE,len(guide),lambda *_:None,
                              loaded=self.voices[key],feature_cache=features)
            if inference_out is not None:
                inference_out[key] = dict(cfg,**variant.get("phrase_stats",{}))
            if plan["vocal_post_semitones"]:
                y = audio.shift_solo(y, plan["vocal_post_semitones"])
            dry = compress_vocal(lift_voice(audio.ride_voice(corrected,y),f0,enabled=True))
            if dry_out is not None:
                dry_out[key] = dry[CORE].copy()
            mixes.append((base+audio.room(dry,.08))[CORE].copy())
            output = praat(audio.resample(dry[CORE],SR,16000))
            records[key] = compare_pitch(profile,output,energy,plan["voice_semitones"])
        return mixes, records, stats

    def render(self, item, spans, index):
        path = path_for(item,self.music)
        folder = self.out/path.stem
        folder.mkdir(exist_ok=True, parents=True)
        summary = folder/"对照.json"
        if summary.exists():
            existing = read(summary)
            if (existing["source"] == item["sha256"] and existing["models"] == self.identities
                  and existing["start"] in [s["start"]+MARGIN for s in spans] and
                  all((folder/(k+".wav")).is_file() and digest(folder/(k+".wav")) == existing["hashes"][k]
                      for k in self.keys)):
                return existing
        # Pre-declared rules shared by all voices. Keep high tenor lines below ~610 Hz at P90.
        for span in spans:
            t0 = time.monotonic()
            def progress(pct,msg):
                if pct == 4 or pct >= 51 or int(pct)%5 == 0:
                    print(index, item["title"], msg, flush=True)
                pause_if_hot(block=True)
                atomic(self.state,dict(index=index,title=item["title"],progress=round(pct),message=msg,
                                  pid=os.getpid(),status="busy",updated=time.time()))
            yield_to_studio()
            start = span["start"]
            song, _, main, vocal, cache = full_separation.extract(
                path, start, WINDOW, True, "cuda", progress, dereverb=True)
            if cache["source"] != item["sha256"]:
                raise ValueError("分离期间音源已变更")
            print("分轨",round(time.monotonic()-t0,1),cache,flush=True)
            if len(song) != WINDOW*SR:
                raise ValueError("片段不完整")
            yield_to_studio()
            step = 0 if item["vocal"] == "女" else min(5,max(0,int(12*np.log2(610/span["pitch90"]))))
            progress(60,"四种音色同段转换")
            try:
                result = self.convert(vocal, song-main, step, keys=self.keys)
            except ValueError as exc:
                if "人声接近静音" in str(exc) or "有音高人声不足" in str(exc):
                    result = None
                else:
                    raise
            if result is None:
                print("更换缺少主唱的窗口",start,flush=True)
                continue
            mixes, scores, guide = result
            progress(92,"对齐响度")
            target = match_loudness(mixes)
            hashes = {}
            for key,y in zip(self.keys,mixes,strict=True):
                tmp = folder/(key+".part.wav")
                audio.save(tmp,y,final=True)
                hashes[key] = digest(tmp)
                tmp.replace(folder/(key+".wav"))
            report = dict(source=item["sha256"],url=item["url"],title=item["title"],artist=item["artist"],
                          focus=item["focus"],start=start+MARGIN,duration=LENGTH,pitch=step,
                          target_lufs=target,rate=RATE,room=.08,models=self.identities,hashes=hashes,
                          separation=cache,guide=guide,praat=scores)
            atomic(summary,report)
            print("已生成",index,item["title"],round(time.monotonic()-t0,1),"秒",flush=True)
            return report
        raise ValueError(f"人声不足 {path.name}")


def main():
    import msvcrt
    WORK.mkdir(exist_ok=True)
    with (WORK/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("需要 CUDA")
        rows = read(MANIFEST)
        windows = read(WORK/"选段.json")
        if len({s['sha256'] for s in rows}) != len(rows):
            raise ValueError("曲目重复")
        session = Session()
        results = []
        for i, item in enumerate(rows,1):
            results.append(session.render(item,windows[item["sha256"]],i))
            atomic(WORK/"实测.json",results)
        atomic(STATE,dict(index=len(rows),status="done",message="四路对照已完成",updated=time.time()))


if __name__ == "__main__":
    main()
