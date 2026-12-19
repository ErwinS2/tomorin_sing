"""Independent air, pitch and consonant screens on matched stems."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,shutil
import numpy as np
from assets import digest
from training import air14_metrics as metrics,guard11_metrics as attack,guard11
from training.air14_render import BASE,paths,require,read,write

def score(key):
    proof,files,x=paths(key)
    folder=BASE/key
    ys={k:np.load(f,mmap_mode="r") for k,f in files.items()}
    r=metrics.analyze(x["guide"],x["hz"],ys)
    r.update(input=digest(folder/"整曲.json"),analysis=digest(Path(metrics.__file__)))
    print(key,r["counts"],flush=True)
    for k,s in r["stats"].items():
        print(k,*[s[z] for z in ("risk","tone","periodic","spike","weak","new_weak","improved","worse")],flush=True)
    write(folder/"气流.json",r)
    if key.startswith("raw"):return
    with TemporaryDirectory(prefix="air-",dir=BASE) as tmp:
        p=Path(tmp)/key
        p.mkdir()
        for k,v in files.items():shutil.copyfile(v,p/(k+".npy"))
        write(p/"对齐.json",dict(identity=proof["identity"],shift=7,files=proof["versions"]))
        with patch.object(attack,"BASE",Path(tmp)),patch.object(attack,"ARMS",tuple(files)):
            old=attack.analyze(int(key))
    require(old["stats"]["G"]==read(guard11.BASE/key/"复核.json")["stats"]["G"],"旧 G 复核不一致")
    old["input"]=r["input"]
    write(folder/"字头.json",old)

def finish():
    groups=[]
    for i in range(4):
        folder=BASE/str(i)
        record=read(folder/"气流.json")
        attacks=read(folder/"字头.json")
        require(record["analysis"]==digest(Path(metrics.__file__)) and
            record["input"]==attacks["input"]==digest(folder/"整曲.json"),"分数已过期")
        groups+=record["events"]
    result={}
    for kind in ("all",*metrics.KINDS):
        rows=[e for e in groups if kind=="all" or e["kind"]==kind]
        result[kind]={k:metrics._summary(rows,k)[0] for k in ("G","W")}
        print(kind,result[kind],flush=True)
    write(BASE/"汇总.json",result)

if __name__=="__main__":
    for key in sys.argv[1:]:
        finish() if key=="all" else score(key)
