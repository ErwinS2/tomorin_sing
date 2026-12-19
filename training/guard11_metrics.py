"""Paired, guide-anchored diagnostics for G. These are proxies, not perceptual labels."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter1d
from assets import digest
from training import scores07 as legacy, p0_metrics as p0
from training.guard11 import BASE, TITLES, ARMS, source, require, read, write


def relative_gap(y, pitch, frames):
    """Same 40-ms window and 4-14 kHz interharmonic test as quality11, per frame."""
    half = 882
    wav = np.lib.stride_tricks.sliding_window_view(np.pad(y,half),2*half)
    win = np.hanning(2*half)
    freq = np.fft.rfftfreq(2048,1/p0.SR)
    high = (freq>=4000)&(freq<=14000)
    band = (freq>=170)&(freq<=14000)
    out = np.full(len(pitch),np.nan)
    for b in range(0,len(frames),256):
        js = frames[b:b+256]
        p = abs(np.fft.rfft(wav[js*p0.HOP]*win,n=2048))**2
        fundamental = pitch[js,None]
        distance = abs(freq[high]-np.rint(freq[high]/fundamental)*fundamental)
        noise = (p[:,high]*(distance>np.maximum(55.,.15*fundamental))).sum(1)
        out[js] = 10*np.log10((noise+1.e-15)/(p[:,band].sum(1)+1.e-15))
    return out


def attack_index(ref, guide, events):
    # Only use periodic guide frames. Peak in the first 80 ms versus both the
    # same guide and a short later note. An unpitched s or t is not a bad vowel.
    valid = np.zeros(len(ref.valid),bool)
    valid[ref.fixed[ref.period>=.6]]=True
    share = ref.feature["power"]/(ref.feature["rms"]**2+1.e-14)
    valid &= maximum_filter1d(share,3)<.10
    frames = np.flatnonzero(valid)
    ref_db = relative_gap(guide,ref.feature["hz"],frames)
    ref_peak = maximum_filter1d(np.nan_to_num(ref_db,nan=-180.),3)
    groups = {}
    for j in events:
        a = np.flatnonzero(valid[j:j+9])+j
        b = np.flatnonzero(valid[j+9:j+18])+j+9
        if len(a) and len(b)>=3:
            groups[j] = a,b
    return frames,ref_peak,groups


def short_bursts(ref, feat, scale, events):
    """Separate no-F0 leading consonants. No attribution to electrical noise."""
    def hf(f):
        return 10*np.log10(f["power"]+1.e-15)
    def share(f):
        return hf(f)-20*np.log10(f["rms"]+1.e-10)
    high = hf(feat)-20*np.log10(scale)
    excess = high-maximum_filter1d(hf(ref.feature),3)
    delta = share(feat)-maximum_filter1d(share(ref.feature),3)
    floor = 20*np.log10(np.median(ref.feature["rms"][ref.valid]))-28.
    candidates = {}
    for j in events:
        ix = np.arange(j-4,j+4)
        ix = ix[~ref.valid[ix]]
        if not len(ix):
            continue
        local = high[ix]-np.maximum(high[ix-3],high[ix+3])
        m = np.minimum.reduce([excess[ix]-6.,delta[ix]-3.,high[ix]-floor,local-3.])
        k = np.argmax(m)
        candidates[j] = dict(frame=int(ix[k]),margin=float(m[k]),high_db=float(high[ix[k]]))
    return candidates


def analyze(i, extra=False):
    folder = BASE/str(i)
    proof = read(folder/"对齐.json")
    src,x,row = source(i)
    require(proof["identity"]["input"]==digest(src/"source.json") and proof["shift"]==7, "输入不同")
    keys = ARMS+(("T",) if extra else ())
    paths = {k:folder/(k+".npy") for k in keys}
    hashes = {k:digest(path) for k,path in paths.items()}
    for k in ARMS:
        require(proof["files"][k]==hashes[k], "干声变化")
    if extra:
        meta = read(folder/"T.json")
        require(meta["sha256"]==hashes["T"] and meta["input"]==hashes[meta["parent"]],"附加分支来源异常")
    ref = legacy.prepare(x["guide"],x["hz"],7)
    guide = p0._mono(x["guide"])
    feat,scales,body = {},{},{}
    for k,path in paths.items():
        y = np.load(path,mmap_mode="r",allow_pickle=False)
        require(y.shape==(row["n"],) and np.isfinite(y).all(), "干声时间轴或数值异常")
        feat[k] = p0._features(y)
        scales[k] = float(np.median(feat[k]["rms"][ref.valid])/np.median(ref.feature["rms"][ref.valid]))
        b = legacy._body(legacy._at16(y),len(ref.valid))
        body[k] = [float(np.median(b[ref.valid&(ref.groups==j)])) for j in range(3)]
    events = [p0._event(j,ref.feature,ref.valid,feat,scales) for j in ref.points]
    events = {e["frame"]:e for e in events if e["eligible"]}
    frames,ref_peak,groups = attack_index(ref,guide,events)
    stats = {}
    for k in keys:
        f = feat[k]
        db = relative_gap(np.load(paths[k],mmap_mode="r"),ref.target,frames)
        leading = short_bursts(ref,f,scales[k],events)
        for j,ev in events.items():
            if j in groups:
                early,late = groups[j]
                # Require excess over both comparators. Keep the G peak times
                # fixed as well as rescanning every version for replacement peaks.
                contrast = db[early]-np.maximum(ref_peak[early],np.median(db[late]))
                winner = int(early[contrast.argmax()])
                fixed = winner if k=="G" else ev["G"]["peak_frame"]
                ev[k].update(peak_frame=winner,contrast_db=float(contrast.max()),
                             fixed_db=float(db[fixed]),peak_db=float(db[winner]),
                             flag=bool(contrast.max()>=6. and db[winner]>=-30.))
            if j in leading:
                ev[k]["unvoiced"] = leading[j]
            rms = float(np.sqrt(np.mean(f["rms"][j:j+3]**2)))
            ev[k]["early_db"] = float(20*np.log10(rms/scales[k]))
        notes,errors = legacy._consonants(ref,f)
        def energy(t):
            j = round(t*100)
            return float(10*np.log10(np.mean(f["rms"][j:j+3]**2)/
                          (scales[k]**2*np.mean(ref.feature["rms"][j:j+3]**2))))
        def new(name):
            return [j/100 for j,e in events.items() if e[k].get(name) and not e["G"].get(name)]
        before = [e for e in events.values() if e["G"].get("flag")]
        delta = [e[k]["fixed_db"]-e["G"]["fixed_db"] for e in before]
        hit = (f["hz"]>75.) & (legacy._cents(f["hz"],ref.target)<=50.)
        stats[k] = dict(notes=notes,body=body[k],pitch_pct=float(hit[ref.valid].mean()*100),
                        weak_new=new("weak_risk"),lost_new=new("anchor_lost"),noise_new=new("flag"),
                        level_error_db=errors["level_db"],timing_ms=errors["timing_ms"],
                        old={str(t):energy(t) for t in (28.12,209.70)} if i==3 else {},
                        early_worst_db=min(e[k]["early_db"]-e["G"]["early_db"] for e in events.values()),
                        flagged=sum(e[k]["flag"] for j,e in events.items() if j in groups),
                        unvoiced=sum(v["margin"]>=0. for v in leading.values()),
                        hotspots_mean_db=float(np.mean(delta)) if delta else None,
                        better_1db=sum(d<=-1 for d in delta), worse_1db=sum(d>=1 for d in delta))
        print(TITLES[i],k,"weak/lost",notes["weak"],notes["lost"],"noise",stats[k]["flagged"],
              len(groups),"early",stats[k]["unvoiced"],"hotspot Δ",stats[k]["hotspots_mean_db"],
              "better",stats[k]["better_1db"],"weak+",stats[k]["weak_new"],flush=True)
    report = dict(title=TITLES[i],key=i,identity=proof["identity"],inputs=hashes,
                  analysis=digest(Path(__file__)),anchors=len(events),measured=len(groups),
                  unvoiced_measured=len(leading),stats=stats,events=list(events.values()))
    write(folder/("复核.json" if extra else "消融.json"),report)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",type=int,nargs="+",choices=range(4))
    p.add_argument("--extra",action="store_true")
    args=p.parse_args()
    for song in args.ids:
        analyze(song,args.extra)
