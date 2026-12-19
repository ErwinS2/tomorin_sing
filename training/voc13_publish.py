"""Release full songs against the exact historical 24-bit G audio. No mastering."""
import sys
import shutil
import numpy as np
from assets import digest
from training import voc13_listen as player,classic09,publish11
from training.voc13_cache import BASE,require,read,write
from training.voc13_score import paths
from training.voc13_probe import points,from_wave

ARMS={"G":"原版 G","V":"双级校正 · 保留咬字","U":"双级校正 · 无力度保护"}


def checks():
    spectra=[]
    for i in range(4):
        proof,files,_=paths(i)
        peak,_=points(i)
        # Non-kHz, 100 Hz bins in the existing 4-14 kHz evaluation band.
        ix=np.asarray([n for n in range(160,560,4) if n%40])
        def unit(file):
            z=from_wave(np.load(file,mmap_mode="r"),peak)[:,ix]
            return z/np.maximum(np.abs(z),1.e-12)
        spectra.append({k:unit(files[k]) for k in ("G","V")})
    groups=[]
    for i in range(4):
        r=read(BASE/str(i)/"字头.json")
        ev=[e for e in r["events"] if "flag" in e["G"]]
        template=np.concatenate([p["G"] for j,p in enumerate(spectra) if j!=i]).mean(0)
        template=template.conj()/np.maximum(abs(template),1.e-12)
        a,b=[(spectra[i][k]*template).real.mean(1) for k in ("G","V")]
        scores=[dict(at=e["time_s"],G=float(u),V=float(v),flag=e["G"]["flag"])
                for e,u,v in zip(ev,a,b)]
        write(BASE/str(i)/"跨曲相位.json",scores)
        spots={0:[(206.69,"高音起字 Ⅰ"),(210.82,"高音起字 Ⅱ"),(217.13,"高音起字 Ⅲ")],
               2:[(209.70,"弱字头边界")],3:[(28.12,"历史弱字 Ⅰ"),(209.70,"历史弱字 Ⅱ")]}.get(i,[])
        def add(t,name):
            if all(abs(t-u)>2.4 for u,_ in spots):
                spots.append((t,name))
                return True
            return False
        # Put counterexamples alongside the best cases. A risk flag is not an
        # audible error label. None of these timestamps are used in inference.
        for t in r["stats"]["V"]["weak_new"]:
            add(t,"弱字复核")
        for e in ev:
            if e["G"]["flag"] and e["V"]["fixed_db"]-e["G"]["fixed_db"]>=1.:
                if all(abs(e["time_s"]-t)>.5 for t,_ in spots):
                    spots.append((e["time_s"],"高频增强复核"))
        flagged=[e for e in scores if e["flag"]]
        for key,label in ((lambda e:-e["G"],"强重复纹理"),(lambda e:e["V"]-e["G"],"校正对照"),
                          (lambda e:e["G"]-e["V"],"残留复核")):
            for item in sorted(flagged,key=key):
                if add(item["at"],label):
                    break
        for e in sorted(r["events"],key=lambda e:e["G"]["level_delta_db"]):
            if add(e["time_s"],"轻辅音"):
                break
        groups.append([dict(at=t,label=label) for t,label in sorted(spots)])
    return groups


def song(i):
    proof,files,_=paths(i)
    folder=BASE/str(i)
    audit=read(folder/"字头.json")
    require(audit["source"]==digest(folder/"整曲.json"),"审查过期")
    versions={}
    for k in ARMS:
        file=files[k]
        item=dict(file=f"{i}/{k}.wav",input=digest(file),manifest=digest(file.with_suffix(".json")))
        require(item["input"]==audit["inputs"][k],"未通过指纹检查")
        item.update(publish11._measure(file,"dry",proof["frames"],item))
        versions[k]=item
    target=classic09.paired_target(-16.,versions)
    require(target==-16.,"余量不足，禁止限幅")
    dst=player.HERE/str(i)
    dst.mkdir(exist_ok=True,parents=True)
    for k,item in versions.items():
        audio=player.HERE/item["file"]
        if k=="G":
            album=files[k].parents[2]/"试听"
            old=read(album/"验收.json")[f"{i%2}/dry"]["versions"]["G"]
            prior=album/old["file"]
            require(old["input"]==item["input"] and digest(prior)==old["sha256"],"基准音频变化")
            if not audio.exists():
                shutil.copyfile(prior,audio)
            item.update({a:old[a] for a in ("output_lufs","output_peak","gain_db","frames","sha256")})
        else:
            classic09.emit(files[k],audio,item,target,proof["frames"])
        publish11._check_wave(audio,files[k],item,target,proof["frames"],remeasure=True)
        print(i,k,item["output_lufs"],item["output_peak"],flush=True)
    levels=[v["output_lufs"] for v in versions.values()]
    spread=max(levels)-min(levels)
    require(spread<.01,"响差超过限制")
    write(folder/"等响.json",dict(title=proof["title"],frames=proof["frames"],seconds=proof["seconds"],
                  target_lufs=target,spread=spread,pitch=7,versions=versions,audit=digest(folder/"字头.json")))


def finish():
    songs=[]
    for i,spots in enumerate(checks()):
        folder=BASE/str(i)
        record=read(folder/"等响.json")
        require(record["audit"]==digest(folder/"字头.json"),"评分与试听不一致")
        songs.append(dict(record,spots=spots))
    write(player.HERE/"音轨.json",dict(songs=songs,preferred="V",arms=ARMS))
    player.build()
    print(player.URL)


if __name__=="__main__":
    for s in sys.argv[1:]:
        finish() if s=="finish" else song(int(s))
