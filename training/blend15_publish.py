"""Check full length X masters at the exact same loudness as sealed W."""
import sys,shutil
from pathlib import Path
from training import blend15_listen as player,classic09,publish11,blend15_metrics as metrics
from training.blend15_render import paths,BASE,W,read,write,digest,require

KINDS=dict(breathy="带音气声",light="轻高音",transition="气实转换")


def points(key,audit,air,attack):
    picked=[]
    def add(t,label):
        if all(abs(t-z["at"])>2.0 for z in picked):
            picked.append(dict(at=t,label=label))
            return True
        return False
    for e in attack["events"]:
        if e["X"]["weak_risk"] and not e["W"]["weak_risk"]:add(e["time_s"],"轻字复核")
    for e in audit["events"]:
        if e["arms"]["X"]["tone_risk"] and not e["arms"]["W"]["tone_risk"]:
            add(e["time_s"],"窄带音复核")
        if e["arms"]["X"]["harmonic_risk"] and not e["arms"]["W"]["harmonic_risk"]:
            add(e["time_s"],"谐波复核")
    for t in ((122.05,217.13),(89.73,),(21.1,),(61.095,75.2))[int(key)]:
        add(t,"W 版对听点")
    for kind,name in KINDS.items():
        rows=[e for e in audit["events"] if e["kind"]==kind]
        field=dict(breathy="air_mae_db",light="tilt_mae_db",transition="transition_mae_db")[kind]
        def change(e):return e["arms"]["X"][field]-e["arms"]["W"][field]
        for fn,title in [(change,"对照"),(lambda e:e["start_s"]-e["end_s"],"长音" if kind!="transition" else "衔接"),
                         (lambda e:-change(e),"复核")]:
            for e in sorted(rows,key=fn):
                if add(e["time_s"],name+" · "+title):break
    return sorted(picked,key=lambda t:t["at"])


def release(key):
    root=BASE/key
    proof,files,_=paths(key)
    ratings=[read(root/(k+".json")) for k in ("发声","气流","字头")]
    require(all(s["input"]==digest(root/"整曲.json") for s in ratings) and
            ratings[0]["analysis"]==digest(Path(metrics.__file__)),"评分不匹配")
    directory=player.HERE/key
    directory.mkdir(exist_ok=True,parents=True)
    items={}
    old=read(W/"试听/验收.json")["songs"][int(key)]["versions"]["W"]
    n=proof["frames"]
    for k,f in files.items():
        item=items[k]=dict(file=key+"/"+k+".wav",input=digest(f),manifest=digest(f.with_suffix(".json")))
        item.update(publish11._measure(f,"dry",n,item))
    require(classic09.paired_target(-16.,items)==-16.,"峰值余量不足")
    for k,item in items.items():
        wave=directory/(k+".wav")
        if k=="W":
            ref=W/"试听"/old["file"]
            require(old["input"]==item["input"] and old["sha256"]==digest(ref),"原版音频变化")
            if not wave.exists():shutil.copyfile(ref,wave)
            item.update({n:old[n] for n in ("output_lufs","output_peak","gain_db","frames","sha256")})
        else:classic09.emit(files[k],wave,item,-16.,n)
        publish11._check_wave(wave,files[k],item,-16.,n,remeasure=True)
    delta=abs(items["W"]["output_lufs"]-items["X"]["output_lufs"])
    require(delta<.01,"响度失配")
    write(root/"等响.json",dict(title=proof["title"],versions=items,frames=n,seconds=proof["seconds"],
           pitch=7,target_lufs=-16.,spread=delta,spots=points(key,*ratings),audit=digest(root/"发声.json")))
    print(key,proof["title"],delta,items["X"]["output_peak"],flush=True)


def finish():
    songs=[]
    for i in range(4):
        folder=BASE/str(i)
        s=read(folder/"等响.json")
        require(s["audit"]==digest(folder/"发声.json"),"验收过期")
        songs.append(s)
    write(player.HERE/"音轨.json",dict(songs=songs,preferred="X",arms=dict(W="W · 阶段基准",X="X · 学习融合")))
    player.build()
    print(player.URL)


if __name__=="__main__":
    for key in sys.argv[1:]:
        finish() if key=="finish" else release(key)
