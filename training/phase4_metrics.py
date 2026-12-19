"""Post-render, CPU-only measurements on the same attack windows for every model."""
import numpy as np
from scipy.signal import butter,sosfiltfilt
import soxr
import torch

from assets import digest
from cover import audio
from training.silk_metrics import _transient,_pitch
from training import phase4_guide as inputs
from training.phase4_listen import BASE,SITE,LABELS,SONGS
from training.body_inputs import SR,LENGTH,MARGIN,read,record
from training.body_render import CORE
from training.sep_render import load_wav
from training.retrieval_similarity import speaker


def spikes(x):
    # 4–14 kHz 10 ms frame peaks relative to their own nine-frame median.
    # This statistic is independent of the optional guard detector.
    return _transient(x,audio.rms10(x))


def outlines(x):
    # Shape comparison in mid- and high-frequency bands, with no target absolute level.
    # Return one centre-normalized profile per band on the same 10 ms grid.
    output=[]
    for low,high in [(900,2800),(3200,9800)]:
        band=sosfiltfilt(butter(3,[low,high],btype="bandpass",fs=SR,output="sos"),x)
        level=audio.rms10(band)
        output.append(np.log(level+.01*np.percentile(level,97)+1e-8))
    return np.array(output)


def attack_windows(points,seconds=LENGTH,margin=MARGIN):
    # Reference timestamps from the guide only. Require context on both sides.
    return [slice(j-4,j+8) for j in (k-100*margin for k in points) if 15<=j<=100*seconds-18]


def measures(y,windows,anchor,profile):
    tr=spikes(y)
    shape=outlines(y)
    excursions=[]
    errors=[]
    for i,s in enumerate(windows):
        excursions.append(max(0.,float(np.max(tr[s]))-anchor[i]))
        # Relative contour discrepancy. Does not compare singer loudness or static EQ.
        delta=shape[:,s]-profile[:,s]
        errors.append(float(np.abs(delta-delta.mean(axis=-1,keepdims=True)).mean()*20/np.log(10)))
    return dict(excess_db=excursions,contour_error_db=errors)


def evaluate(i,cosine):
    meta,signals=inputs.load(i)
    row=read(BASE/"work"/str(i)/"metrics.json")
    if (row["stems"]!=meta["stems"] or row["source"]!=meta["source"]):
        raise ValueError("对照来源有变化")
    guide=signals["dry"][CORE].mean(1)
    points=row["plans"]["D"]["articulation"]["points"]
    windows=attack_windows(points)
    if not windows:raise ValueError("无可用字头")
    profile=outlines(guide)
    peaks=spikes(guide)
    anchor=[float(peaks[s].max()) for s in windows]
    ref_hz=_pitch(guide)
    rms=audio.rms10(guide)
    ref=(ref_hz>75)&(rms>.07*np.percentile(rms,97))
    ref[:10]=False
    ref[-10:]=False
    table={}
    for key in LABELS:
        p=SITE/"audio"/str(i)/(key+"_dry.wav")
        if digest(p)!=row["checks"]["files"][key+"_dry"]["sha256"]:
            raise ValueError("干声校验失败")
        y=load_wav(p,SR*LENGTH,"PCM_24")[:,0].copy()
        a=measures(y,windows,anchor,profile)
        hz=_pitch(y)
        cents=1200*np.log2(np.maximum(hz,1)/np.maximum(ref_hz,1))-row["pitch"]*100
        close=ref&(hz>75)&(np.abs(cents)<=50)
        a.update(speaker=float(cosine(soxr.resample(y,SR,16000))),
                 within_50_cents_pct=round(float(100*close.sum()/max(ref.sum(),1)),3))
        table[key]=a
    def inside(x):
        return [dict(offset_s=round(e["time_s"]-MARGIN,4),attenuation_db=e["attenuation_db"])
                for e in x["events"] if MARGIN<=e["time_s"]<MARGIN+LENGTH]
    guard=inside(row["plans"]["D"]["onset_guard"])
    flagged={key:inside(row["detected"][key]) for key in LABELS}
    return dict(title=meta["title"],offsets=[(s.start+4)/100 for s in windows],
                results=table,flagged=flagged,protected=guard,review=row["review"])


def summarize(songs):
    aggregate={}
    for k in LABELS:
        vals=[r["results"][k] for r in songs]
        excess=np.concatenate([t["excess_db"] for t in vals])
        diff=np.concatenate([t["contour_error_db"] for t in vals])
        aggregate[k]=dict(attack_count=len(excess),
                          p90_excess_db=round(float(np.percentile(excess,90)),4),
                          over_6db=int((excess>6).sum()),
                          contour_error_db=round(float(diff.mean()),4),
                          speaker=round(float(np.mean([v["speaker"] for v in vals])),5),
                          pitch_pct=round(float(np.mean([v["within_50_cents_pct"] for v in vals])),3),
                          flagged=sum(len(r["flagged"][k]) for r in songs))
    return aggregate


if __name__=="__main__":
    torch.set_num_threads(2)
    cosine=speaker()
    songs=[]
    for i in SONGS:
        row=evaluate(i,cosine)
        print(i,row["title"],row["protected"],flush=True)
        songs.append(row)
    summary=summarize(songs)
    print(summary)
    record(BASE/"字头复核.json",songs=songs,summary=summary,
           notes="声学代理量仅用于定位差异。候选时标来自导唱，不能用作歌词识别正确率或主观质量分。")
