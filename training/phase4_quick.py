"""Extract paired two-second listening cues from already matched C and D dry stems."""
import numpy as np
import soundfile as sf
from assets import digest,ROOT
from training.body_inputs import SR,LENGTH,read,record
from training.phase4_listen import BASE,SITE,SONGS
from training.sep_render import load_wav
from training.phase4_metrics import outlines


OUT=ROOT/"输出"/"八首字头速听.wav"


def compare(c,d,spots):
    """Find one informative marked location without requiring either variant to win."""
    if not spots:
        raise ValueError("缺少复听时标")
    energy=np.abs(outlines(c)-outlines(d)).mean(0)
    def difference(spot):
        j=round((spot["offset_s"]+.5*spot["duration_s"])*100)
        return energy[max(0,j-10):j+10].mean()
    marker=max(spots,key=difference)
    pivot=marker["offset_s"]+.5*marker["duration_s"]
    start=float(np.clip(pivot-.78,0,LENGTH-2.15))
    # Both excerpts use identical ramps. Keep 0.25 s between versions and 0.45 s between songs.
    out=np.zeros(5*SR,dtype=np.float32)
    offset=round(start*SR)
    n=round(2.15*SR)
    fade=np.sin(np.linspace(0,np.pi/2,round(.022*SR)))**2
    for wave,k in [(c,0),(d,round(2.40*SR))]:
        piece=wave[offset:offset+n].copy()
        piece[:len(fade)]*=fade
        piece[-len(fade):]*=fade[::-1]
        out[k:k+n]=piece
    return out,dict(marker_s=marker["offset_s"],start_s=round(start,4))


def build():
    pieces,timeline=[],[]
    for i in SONGS:
        meta=read(BASE/"work"/str(i)/"metrics.json")
        def stem(key):
            p=SITE/"audio"/str(i)/(key+"_dry.wav")
            if digest(p)!=meta["checks"]["files"][key+"_dry"]["sha256"]:
                raise ValueError("对照音轨已经变更")
            return load_wav(p,SR*LENGTH,"PCM_24")[:,0]
        pair,span=compare(stem("C"),stem("D"),meta["review"])
        pieces.append(pair)
        timeline.append(dict(title=meta["title"],C_s=5*i,D_s=5*i+2.4,**span))
    wave=np.concatenate(pieces)
    if not np.isfinite(wave).all() or np.max(abs(wave))>=1:
        raise ValueError("速听文件有溢出")
    OUT.parent.mkdir(exist_ok=True)
    tmp=OUT.with_suffix(".part.wav")
    sf.write(tmp,wave,SR,subtype="PCM_24")
    x,s=sf.read(tmp,dtype="float32")
    if s!=SR or x.size!=40*SR or np.max(abs(x-wave))>2.e-7:
        raise ValueError("速听文件回读失败")
    tmp.replace(OUT)
    record(BASE/"速听时标.json",timeline=timeline,sha256=digest(OUT),duration=40)
    print(OUT,[r["marker_s"] for r in timeline])


if __name__=="__main__":
    build()
