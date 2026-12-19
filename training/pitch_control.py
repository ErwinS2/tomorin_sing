"""Measure agreement between the dry source pitch tracker and the actual pitch control sent to RVC."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from assets import verified
from cover import audio, stem_library
from cover.guide_auto import enhance
from training.mandarin import CORE, MARGIN, WINDOW
from training.choose_mandarin import WORK, MUSIC, read, path_for
from training.paired_check import praat, compare_pitch
from training.longrun import atomic
from vendor.rvc.rmvpe import RMVPE
from cover.voice import analyze


def check(ballads=False):
    torch.set_num_threads(2)
    music=MUSIC.with_name("慢情歌对照") if ballads else MUSIC
    work=WORK.with_name("慢情歌对照") if ballads else WORK
    control=RMVPE(str(verified("rmvpe.pt")),False,device="cpu")
    results=[]
    for item,row in zip(read(music/"曲目.json"),read(work/"实测.json"),strict=True):
        assert row["source"]==item["sha256"]
        _,vocal,_,cache=stem_library.extract(path_for(item,music),row["start"]-MARGIN,WINDOW,
                                             False,"cpu",lambda *_:None,cache_only=True)
        assert cache["hit"]
        src=audio.resample(vocal[CORE].mean(axis=1),audio.SR,16000)
        energy=audio.rms10(src,16000)
        x,base,_,_=analyze(vocal,"cpu",row["pitch"],pitch_model=control)
        guide=enhance(vocal.copy(),base)
        changed=not np.array_equal(guide,vocal)
        f0=analyze(guide,"cpu",row["pitch"],pitch_model=control)[1] if changed else base
        p=praat(src)
        control_pitch=f0[MARGIN*100:MARGIN*100+len(p)]
        scale=2**(row["pitch"]/12)
        metrics=compare_pitch(p,control_pitch*scale,energy,row["pitch"])
        assert metrics["all"]["source_seconds"]==row["praat"]["selected"]["all"]["source_seconds"]
        voiced=(p>75)&(control_pitch>0)&(energy>.05*np.percentile(energy,97))
        cents=1200*np.log2(control_pitch[voiced]/p[voiced])
        octave=(np.abs(np.abs(cents)-1200)<80)
        result=dict(title=row["title"],source=row["source"],guide_changed=changed,
                    control_vs_praat=metrics,octave_difference_s=round(float(octave.sum()*.01),2))
        results.append(result)
        print(item["title"],metrics["all"]["within_50_cents_pct"],result["octave_difference_s"],flush=True)
    atomic(work/"导唱交叉检查.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ballads",action="store_true")
    check(parser.parse_args().ballads)
