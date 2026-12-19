"""Check the actual WAVs, matched playback levels, model hashes and separation reuse."""
from __future__ import annotations

import argparse
import json

import numpy as np
import soundfile as sf

from assets import ROOT, digest
from cover import audio, stem_library
from cover.storage import same_stem, STEMS
from training.longrun import atomic
from training.choose_mandarin import WORK, read, path_for, MANIFEST, WINDOW, LENGTH
from training.mandarin import OUT, MARGIN, PRESETS, models
from training.paired_check import mono, praat, compare_pitch, speakers

SR = audio.SR


def check_clips(row, folder):
    levels = {}
    peaks = {}
    for key in PRESETS:
        path = folder / (key+".wav")
        assert row["hashes"][key] == digest(path) and sf.info(path).subtype == "PCM_24"
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        assert sr == SR and wav.shape == (LENGTH*SR,2) and np.isfinite(wav).all()
        levels[key] = round(float(audio.loudness(wav)),4)
        peaks[key] = round(float(audio.true_peak(wav)),4)
        assert abs(levels[key] - row["target_lufs"]) < .025 and peaks[key] < -1
    assert len(set(row["hashes"].values())) == 4
    return dict(lufs=levels, peak=peaks, spread=round(float(np.ptp(list(levels.values()))),4))


def check_batch():
    rows = read(WORK/"实测.json")
    sources = read(MANIFEST)
    assert len(rows) == len(sources) and len(set(x["source"] for x in rows)) == len(rows)
    _, expected = models()
    details = []
    for row, item in zip(rows,sources,strict=True):
        path = path_for(item)
        folder = OUT/path.stem
        assert row["source"] == item["sha256"] and row == read(folder/"对照.json")
        assert row["models"] == expected
        levels = check_clips(row,folder)
        # When auditing, even one network load is a failing test. There is no fallback inference.
        mix,voc,_,cache = stem_library.extract(path,row["start"]-MARGIN,WINDOW,False,"cpu",
                                               lambda *_:None,cache_only=True)
        assert cache["hit"] and cache["computed"] == 0
        error = float(np.max(np.abs((mix-voc)+voc-mix)))
        assert error < 1e-6
        details.append(dict(title=row["title"],**levels,split_max_error=error,
                            cached_blocks=cache["reused"],predictions=cache["computed"]))
        print(row["title"],levels["spread"],cache["reused"],flush=True)
    means = {}
    for category in ("all","upper_decile","target_c5"):
        records = [item["praat"] for item in rows]
        data = np.array([[v[k][category]["within_50_cents_pct"] for k in PRESETS] for v in records],float)
        lengths = np.array([v["classic"][category]["source_seconds"] for v in records])
        if category == "target_c5":
            data = data[lengths>=.5]
        if not len(data):
            continue
        assert np.isfinite(data).all()
        deltas = data[:,1:] - data[:,0:1]
        # Paired resampling by song, never treating 10 ms frames as independent observations.
        rng = np.random.default_rng(20261217)
        idx = rng.integers(0,len(data),size=(10000,len(data)))
        ci = np.percentile(deltas[idx].mean(axis=1),[2.5,97.5],axis=0)
        means[category] = dict(songs=len(data),mean=dict(zip(PRESETS,data.mean(axis=0).round(2).tolist())),
                  better_than_classic=dict(zip(PRESETS[1:],(deltas>0).sum(axis=0).tolist())),
                  difference_ci=dict(zip(PRESETS[1:],ci.T.round(2).tolist())))
    result = dict(songs=details,summary=means,peak=max(max(x["peak"].values()) for x in details),
                  spread=max(x["spread"] for x in details))
    atomic(WORK/"交付核验.json",result)
    print(json.dumps(means,ensure_ascii=False),flush=True)
    return result


def check_full(name):
    import torch
    torch.set_num_threads(2)
    _, identities = models()
    names = ("经典","精训20轮","精训60轮","增补60+4轮")
    dirs = {k:ROOT/"输出"/f"{name} {s} 升5" for k,s in zip(PRESETS,names,strict=True)}
    info = {k:read(d/"处理记录.json") for k,d in dirs.items()}
    ref = info["classic"]
    orig = ROOT/"输入"/ref["input"]
    assert ref["input_sha256"] == digest(orig)
    song = audio.decode(orig,0,None)
    raw,_ = sf.read(dirs["classic"]/STEMS[0],dtype="float32")
    backing,_ = sf.read(dirs["classic"]/STEMS[1],dtype="float32")
    err = float(np.max(np.abs(song-(raw+backing))))
    assert err < 1e-6
    del song,raw,backing
    report = {"input_sha256":ref["input_sha256"],"split_max_error":err,"versions":{}}
    for key,folder in dirs.items():
        row = info[key]
        assert row["full_song"] and row["voice_semitones"] == row["backing_semitones"] == 5
        assert row["model_sha256"] == identities[key]["model"] and row["index_sha256"] == identities[key]["index"]
        for setting in ("input_sha256","instrumental_sections_seconds","index_rate","room",
                        "lift","compress","formant_semitones","auto_guide","samples_per_channel","vocal_gain_db"):
            assert ref[setting] == row[setting]
        if key in ("epoch60","high"):
            assert row["separation_cache"]["hit"] and row["separation_cache"]["computed"] == 0
        for stem in STEMS:
            assert same_stem(dirs["classic"]/stem,folder/stem)
        path = next(folder.glob("成品*.wav"))
        assert sf.info(path).subtype == "PCM_24"
        mix,sr = sf.read(path,dtype="float32")
        assert sr==SR and mix.shape==(ref["samples_per_channel"],2) and np.isfinite(mix).all()
        peak = round(float(audio.true_peak(mix)),3)
        assert peak < -1.0
        lufs = round(float(audio.loudness(mix)),2)
        assert abs(row["final_lufs"]-lufs)<.05
        report["versions"][key] = dict(model=row["model_sha256"],sha256=digest(path),
            lufs=lufs,peak=peak,file=str(path.relative_to(ROOT)))
        del mix
    guide = mono(dirs["classic"]/STEMS[0])
    p = praat(guide)
    energy = audio.rms10(guide,16000)
    waves = {k:mono(d/"05_AI干声.wav") for k,d in dirs.items()}
    report["praat"] = {k:compare_pitch(p,praat(y),energy,5) for k,y in waves.items()}
    report["speaker"] = speakers({"source":guide,**waves},p,energy,5)
    atomic(WORK/(name+"四版核验.json"),report)
    print(name,report["speaker"]["voiced"],{k:v["upper_decile"] for k,v in report["praat"].items()},flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=("华语","搁浅","安静"))
    args=parser.parse_args()
    if args.group=="华语":
        check_batch()
    else:
        check_full(args.group)
