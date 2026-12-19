"""Separate verified live excerpts for *audition only*, with guarded margins."""
import os
import numpy as np
import soundfile as sf
from assets import digest
from cover import audio, full_separation
from training.vocal_features import HOME, read, save

SOURCES=HOME/"网上来源"
STEMS=HOME/"网上分轨"
WINDOWS={"BV1LmCsBzEis": [(14,59),(107,139)], "BV18YyzBuEmF":[(38,59),(92,114)]}


def separate(windows):
    os.environ["RVC_THERMAL_GUARD"]="1"
    STEMS.mkdir(parents=True,exist_ok=True)
    chunks,rows=[],[]
    for name,bounds in windows.items():
        p=SOURCES/(name+".m4a")
        meta=read(p.with_suffix(".json"))
        if digest(p)!=meta["sha256"]:raise ValueError(name)
        for a,b in bounds:
            target=STEMS/f"{name}_{a}_{b}.wav"
            if target.exists():
                old=read(target.with_suffix(".json"))
                if digest(target)!=old["sha256"] or old["source"]!=meta["sha256"]:
                    raise ValueError(target)
                continue
            # Pad every excerpt with its own original audio to isolate the retained windows.
            wave=audio.decode(p,a-6,b-a+12)
            assert wave.shape==((b-a+12)*audio.SR,2)
            chunks.append(wave)
            rows.append((target,a,b,meta,len(wave)))
    if not chunks:return
    progress=set()
    def report(fraction,step):
        key=int(fraction*14)
        if key not in progress:
            print(round(fraction*100),step,flush=True)
            progress.add(key)
    signal=np.concatenate(chunks)
    print("窗口数",len(rows),"含保护区总秒数",len(signal)/audio.SR,flush=True)
    vocals=full_separation._seven(signal,"cuda",report)
    assert vocals.shape==signal.shape and np.isfinite(vocals).all()
    pos=0
    for out,a,b,meta,length in rows:
        track=vocals[pos+6*audio.SR:pos+length-6*audio.SR]
        assert len(track)==(b-a)*audio.SR
        pos+=length
        sf.write(out,track,audio.SR,subtype="FLOAT")
        save(out.with_suffix(".json"),dict(url=meta["url"],start=a,end=b,context_s=6,
             source=meta["sha256"],sha256=digest(out),models=full_separation.separators(False,False)))
        print(out.name,flush=True)


def post_live():
    """Compare the full lead and dereverb path when live ambience fails screening."""
    from training.sep_post import run_post
    import torch
    torch.set_num_threads(3)
    os.environ["RVC_THERMAL_GUARD"]="1"
    for key in ("BV18YyzBuEmF_38_59","BV1LmCsBzEis_14_59","BV18YyzBuEmF_92_114","BV1LmCsBzEis_107_139","BV1kPpeemEXz_7_98"):
        p=STEMS/(key+".wav")
        raw=read(p.with_suffix(".json"))
        if digest(p)!=raw["sha256"]:raise ValueError(p)
        out=STEMS/(key+"_dry.wav")
        if out.exists():
            if digest(out)!=read(out.with_suffix(".json"))["sha256"]:raise ValueError(out)
            continue
        y,sr=sf.read(p,dtype="float32")
        _,dry=run_post(y)
        sf.write(out,dry,sr,subtype="FLOAT")
        save(out.with_suffix(".json"),dict(raw,models=full_separation.separators(True,True),
              seven_sha256=raw["sha256"],sha256=digest(out)))
        print(out.name,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--post-live",action="store_true")
    if parser.parse_args().post_live:post_live()
    else:separate({**WINDOWS,"BV1kPpeemEXz":[(7,98)]})
