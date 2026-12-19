"""Short D then E dry cues from the eight equal-loudness excerpts."""
import numpy as np
import soundfile as sf
from assets import ROOT, digest
from cover import audio
from training.body_inputs import LENGTH, SR, read, record
from training.onset_listen import PEAKS
from training.phase4_quick import compare
from training.sep_render import load_wav
from training.stage06_listen import BASE, SITE, SONGS, previous

OUT = ROOT / "输出"


def pair(i):
    stems = []
    for home, site, key in ((previous.BASE, previous.SITE, "D_dry"), (BASE, SITE, "E_dry")):
        fp = site / "audio" / str(i) / (key+".wav")
        row = read(home / "work" / str(i) / "metrics.json")
        check = row["checks"]["files"][key]
        if digest(fp) != check["sha256"] or abs(row["target_lufs"]-check["lufs"]) > .025:
            raise ValueError("正式试听包的音轨发生变化")
        stems.append(load_wav(fp, SR*LENGTH, "PCM_24")[:,0])
    return stems


def publish(name, samples, length, timeline):
    dest = OUT / name
    tmp = dest.with_suffix(".part.wav")
    wave = np.concatenate(samples)
    if wave.shape != (SR*length,) or not np.isfinite(wave).all() or audio.true_peak(wave)>-1.:
        raise ValueError("不正确的长度或峰值")
    sf.write(tmp,wave,SR,subtype="PCM_24")
    x,sr = sf.read(tmp,dtype="float32")
    if sr!=SR or np.max(abs(wave-x))>2e-7:
        raise ValueError("速听回读失败")
    tmp.replace(dest)
    return dict(file=dest.name,sha256=digest(dest),duration=length,timeline=timeline)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    excerpts, timeline = [], []
    for i in SONGS:
        row = read(previous.BASE / "work" / str(i) / "metrics.json")
        d,e = pair(i)
        cue, marker = compare(d,e,row["review"])
        excerpts.append(cue)
        timeline.append(dict(title=row["title"],D_s=i*5,E_s=i*5+2.4,**marker))
    songs = publish("阶段版E与D八首速听.wav",excerpts,40,timeline)
    stems = pair(3)
    fade = np.sin(np.linspace(0,np.pi/2,round(.015*SR)))**2
    cues, timeline = [], []
    for j,(t,word,_) in enumerate(PEAKS):
        start = min(t/100-.76,14.4)
        cue = np.zeros(4*SR, dtype="f")
        for x,offset in zip(stems,(0,round(1.8*SR)),strict=True):
            n = round(1.6*SR)
            snippet = x[round(start*SR):round(start*SR)+n].copy()
            snippet[:len(fade)] *= fade
            snippet[-len(fade):] *= fade[::-1]
            cue[offset:offset+n] = snippet
        cues.append(cue)
        timeline.append(dict(word=word,offset_s=t/100,start_s=start,D_s=4*j,E_s=4*j+1.8))
    words = publish("搁浅三个字头D与E.wav",cues,12,timeline)
    record(BASE/"速听时标.json",songs=songs,words=words)
    print(songs["file"],words["file"])


if __name__ == "__main__":
    main()
