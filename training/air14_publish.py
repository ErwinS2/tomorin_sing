"""Publish dry G and W, keeping the sealed G WAV and real timing of every breath."""
from pathlib import Path
import sys,shutil
import numpy as np
import soundfile as sf
from assets import digest
from training import air14_listen as player,classic09,publish11,air14_metrics
from training.air14_render import BASE,paths,read,write,require

NAMES=dict(G="G · 原版",W="W · 独立气流")
KINDS={"inhale":"吸气候选","breathy":"带音气声","transition":"气实交界"}


def spots(audit,attacks):
    events=audit["events"]
    picked=[]
    def add(at,label,pad=2.6):
        if all(abs(at-s["at"])>pad for s in picked):
            picked.append(dict(at=round(at,3),label=label))
            return True
    for t in attacks["stats"]["W"]["weak_new"]:add(t,"轻字复核")
    for e in events:
        if e["arms"]["W"]["risk"]:add(e["time_s"],"残留复核")
    for kind,name in KINDS.items():
        scope=[e for e in events if e["kind"]==kind]
        for criterion,label in [
            (lambda e:e["start_s"]-e["end_s"],name+" · 长"),
            (lambda e:e["arms"]["W"]["peak_line_db"]-e["arms"]["G"]["peak_line_db"],name+" · 对比"),
            (lambda e:e["arms"]["G"]["peak_line_db"]-e["arms"]["W"]["peak_line_db"],name+" · 复核")]:
            for e in sorted(scope,key=criterion):
                if add(e["time_s"],label): break
    return sorted(picked,key=lambda s:s["at"])


def song(key):
    raw=key.startswith("raw")
    root=BASE/key
    proof,files,x=paths(key)
    audit=read(root/"气流.json")
    require(audit["input"]==digest(root/"整曲.json") and
            audit["analysis"]==digest(Path(air14_metrics.__file__)),"评分需要更新")
    dst=root if raw else player.HERE/key
    dst.mkdir(exist_ok=True,parents=True)
    values={}
    for k,f in files.items():
        item=values[k]=dict(file=key+"/"+k+".wav",input=digest(f),manifest=digest(f.with_suffix(".json")))
        item.update(publish11._measure(f,"dry",proof["frames"],item))
    loud=classic09.paired_target(-16.,values)
    require(raw or loud==-16.,"禁止额外限幅")
    for k,item in values.items():
        wav=dst/(k+".wav")
        if k=="G" and not raw:
            prior=files[k].parents[2]/"试听"
            old=read(prior/"验收.json")[f"{int(key)%2}/dry"]["versions"]["G"]
            original=prior/old["file"]
            require(old["input"]==item["input"] and digest(original)==old["sha256"],"原版变化")
            if not wav.exists():shutil.copyfile(original,wav)
            item.update({z:old[z] for z in ("output_lufs","output_peak","gain_db","frames","sha256")})
        else:
            classic09.emit(files[k],wav,item,loud,proof["frames"])
        publish11._check_wave(wav,files[k],item,loud,proof["frames"],remeasure=True)
    diff=abs(values["G"]["output_lufs"]-values["W"]["output_lufs"])
    require(diff<.01,"响度误差")
    record=dict(title=proof["title"],versions=values,frames=proof["frames"],seconds=proof["seconds"],
                pitch=7,target_lufs=loud,spread=diff,audit=digest(root/"气流.json"))
    if not raw:
        attack=read(root/"字头.json")
        require(attack["input"]==audit["input"],"字头检查过期")
        record["spots"]=spots(audit,attack)
    write(root/"等响.json",record)
    print(key,proof["title"],loud,diff,flush=True)


def finish():
    songs=[]
    for i in range(4):
        root=BASE/str(i)
        rec=read(root/"等响.json")
        require(rec["audit"]==digest(root/"气流.json"),"验收版本错位")
        # Include the baseline threshold event even where W cleared the flag.
        # Check a known weak consonant and a high note separately.
        extra={0:[(217.13,"高音字头")],1:[(89.73,"换气对听")],3:[(75.20,"轻字对听")]}.get(i,[])
        extra+=[(e["time_s"],"交界对听") for e in read(root/"气流.json")["events"]
               if e["arms"]["G"]["risk"] and not e["arms"]["W"]["risk"]]
        rec["spots"]+= [dict(at=t,label=l) for t,l in extra if all(abs(s["at"]-t)>1. for s in rec["spots"])]
        rec["spots"].sort(key=lambda s:s["at"])
        songs.append(rec)
    write(player.HERE/"音轨.json",dict(songs=songs,preferred="W",arms=NAMES))
    player.build()
    print(player.URL)


if __name__=="__main__":
    for key in sys.argv[1:]:
        finish() if key=="finish" else song(key)
