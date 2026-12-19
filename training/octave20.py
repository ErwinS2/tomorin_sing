"""A matched octave stress test. Use only existing cached PCM for all four arms."""
from __future__ import annotations

import msvcrt
import torch
from assets import ROOT, digest
from cover import audio, stem_library
from training import ballads
from training.choose_mandarin import read, path_for, WINDOW, LENGTH
from training.longrun import atomic
from training.mandarin import Session, RATE, MARGIN, SR, match_loudness, yield_to_studio
from training.thermal import pause_if_hot
from training.validation20 import EXCERPTS

OUT = ROOT/"输出"/"升八度对照"
EXTRA = ("可惜没如果", "修炼爱情", "学不会", "沙滩", "黑色幽默")
ARMS = ("direct20","directNew","split20","splitNew")


def inputs():
    for title, start in EXCERPTS.items():
        folder = ROOT/"输出"/f"{title} 精训20轮 升5"
        old = read(folder/"处理记录.json")
        expected = read(ROOT/"训练记录"/"纯净微调"/"评估-0.json")["development"]
        vocal = folder/"01_原人声.wav"
        if not all(x["sha256"] == digest(vocal) for x in expected if x["song"]==title):
            raise ValueError("导唱变更")
        stems = [audio.decode(p, start-MARGIN, WINDOW) for p in (vocal, folder/"02_原伴奏.wav")]
        yield "周杰伦", title, start, old["input_sha256"], *stems
    items = {r["title"]:r for r in read(ballads.MUSIC/"曲目.json")}
    for title in EXTRA:
        row = items[title]
        song = path_for(row, ballads.MUSIC)
        existing = ballads.OUT/song.stem/"对照.json"
        if not existing.is_file():
            continue
        prior = read(existing)
        if prior["source"] != row["sha256"]:
            raise ValueError("曲目已变更")
        start = prior["start"]
        mixture, lead, _, meta = stem_library.extract(song, start-MARGIN, WINDOW, False,
            "cuda", lambda *_:None, cache_only=True)
        if not meta["hit"]:
            raise ValueError("只允许复用分轨")
        yield row["artist"], title, start, row["sha256"], lead, mixture-lead


def run():
    torch.set_num_threads(4)
    paths, ids = ballads.bundle()
    session = Session(bundle=(paths,ids))
    versions = {}
    for k, source in zip(ARMS, ("control", "pure20")*2):
        title = ids[source]["label"].split(" · ")[0] + (" · 直升" if k.startswith("direct") else " · 分担")
        versions[k] = dict(ids[source], label=title)
    results = []
    for artist, title, start, sha, guide, backing in inputs():
        dest = OUT/(artist+" - "+title)
        dest.mkdir(exist_ok=True)
        record = dest/"对照.json"
        if record.exists():
            prev = read(record)
            if (prev["models"]==versions and prev["source"]==sha and prev["start"]==start
                    and all((dest/(k+".wav")).is_file() and digest(dest/(k+".wav"))==prev["hashes"][k]
                            for k in ARMS)):
                results.append(prev)
                continue
        if guide.shape != backing.shape or len(guide) != WINDOW*SR:
            raise ValueError("人声与伴奏未对齐")
        mixes, scores, plans = [], {}, {}
        for step, pair in [(12, ARMS[:2]), ("octave", ARMS[2:])]:
            yield_to_studio()
            pause_if_hot()
            keys = ["control","pure20"]
            result = session.convert(guide, backing, step, keys)
            if result is None:
                raise ValueError("有效人声过短")
            pairmix, stats, info = result
            if step=="octave" and not info["pitch_plan"]["vocal_post_semitones"]:
                pairmix, stats, info = session.convert(guide, backing, "octave9", keys)
            plan = info["pitch_plan"]
            if plan["backing_semitones"] or plan["rvc_semitones"]+plan["vocal_post_semitones"] != 12:
                raise ValueError("伴奏或人声调性不一致")
            mixes.extend(pairmix)
            for key, v in zip(pair,keys,strict=True):
                plans[key] = plan
                scores[key] = stats[v]
        loud = match_loudness(mixes)
        hashes = {}
        for key, mix in zip(ARMS,mixes,strict=True):
            tmp = dest/(key+".part.wav")
            audio.save(tmp,mix,final=True)
            hashes[key] = digest(tmp)
            tmp.replace(dest/(key+".wav"))
        report = dict(artist=artist,title=title,source=sha,start=start,duration=LENGTH,
                      pitch=12,models=versions,hashes=hashes,target_lufs=loud,
                      focus="伴奏原调，留意高音是否消失、变薄或出现电子颤动。",plans=plans,
                      rate=RATE,room=.08,praat=scores)
        atomic(record,report)
        results.append(report)
        print(title, plans["split20"], {k:scores[k]["all"]["within_50_cents_pct"] for k in ARMS}, flush=True)
    atomic(ballads.WORK/"升八度实测.json",results)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run()
