"""Publish loudness-matched full-length dry vocals. Use --finish after 0 1 2 3."""
import argparse
import json
from pathlib import Path
import numpy as np
from assets import ROOT, digest
from cover import guard11_edge as edge
from training import classic09, publish11, guard11_metrics, guard11, selected11
from training.guard11 import BASE, TITLES, ARMS, read, write, require
from training.guard11_listen import HERE, PORT, catalog

NAMES = dict(G="原版 G",P="仅恢复尖峰抑制",N="仅恢复谐波间降噪",PN="同时恢复两项",T="G＋字头局部降噪")
CHECKS = {
    0:[(206.69,"高音起字 Ⅰ"),(210.82,"高音起字 Ⅱ"),(217.13,"高音起字 Ⅲ")],
    2:[(209.70,"弱字头边界")],
    3:[(28.12,"历史弱字头 Ⅰ"),(209.70,"历史弱字头 Ⅱ")]
}


def spots(i,events):
    out = [dict(at=t,label=label) for t,label in CHECKS.get(i,[])]
    def add(t,label):
        if all(abs(s["at"]-t)>2.4 for s in out):
            out.append(dict(at=t,label=label))
            return True
        return False
    flags = [e for e in events if e["G"].get("flag")]
    for e in sorted(flags,key=lambda e:-e["G"]["contrast_db"]):
        if add(e["time_s"],"高频突起"):
            break
    for e in sorted(flags,key=lambda e:e["T"]["fixed_db"]-e["G"]["fixed_db"]):
        if add(e["time_s"],"降噪对照"):
            break
    for e in sorted(flags,key=lambda e:e["G"]["fixed_db"]-e["T"]["fixed_db"]):
        if add(e["time_s"],"残留复核"):
            break
    for e in sorted(events,key=lambda e:e["G"]["level_delta_db"] or 0.):
        if add(e["time_s"],"轻辅音复核"):
            break
    return sorted(out,key=lambda s:s["at"])


def publish(i,verify=False):
    folder = BASE/str(i)
    r = read(folder/"复核.json")
    seal = read(folder/"对齐.json")
    selected = selected11.resolve()[2]
    n = seal["frames"]
    require(seal["identity"]==r["identity"] and seal["identity"]["model_sha256"]==selected["weights"]
            and seal["identity"]["index_sha256"]==selected["index"]
            and seal["identity"]["program"]==digest(Path(guard11.__file__))
            and seal["shift"]==7 and seal["baseline_max_error"]<1.e-4
            and r["analysis"]==digest(Path(guard11_metrics.__file__)), "版本或指纹不一致")
    info = read(folder/"T.json")
    require(info["algorithm"]==digest(Path(edge.__file__)) and info["parent"]=="G" and
            info["input"]==seal["files"]["G"], "T 必须单独以原版 G 为输入")
    dst = HERE/str(i)
    dst.mkdir(exist_ok=True,parents=True)
    record = folder/"等响.json"
    old = read(record) if record.exists() else None
    refresh = old and old["versions"]["T"]["input"]!=info["sha256"]
    if refresh:
        previous = read(folder/"双项叠加局部降噪试验.json")["info"]
        require(old["versions"]["T"]["input"]==previous["sha256"] and previous["parent"]=="PN"
                and digest(dst/"T.wav")==old["versions"]["T"]["sha256"], "不是本次中间试听文件")
    group = {}
    for k in NAMES:
        file = folder/(k+".npy")
        item = dict(input=r["inputs"][k],manifest=digest(file.with_suffix(".json")),file=f"{i}/{k}.wav")
        require(digest(file)==item["input"],"试听来源改变")
        if k in ARMS:
            require(item["input"]==seal["files"][k],"消融干声指纹不符")
        if old and not (refresh and k=="T"):
            ref = old["versions"][k]
            require(all(ref[key]==val for key,val in item.items()),"需要独立输出目录")
            group[k] = ref
        else:
            group[k] = dict(**item,**publish11._measure(file,"dry",n,item))
    target = classic09.paired_target(-16.,group)
    if old:
        require(target==old["target_lufs"], "目标响度改变")
    for k,item in group.items():
        file = folder/(k+".npy")
        wav = HERE/item["file"]
        if not old or (refresh and k=="T"):
            classic09.emit(file,wav,item,target,n)
        publish11._check_wave(wav,file,item,target,n,remeasure=verify)
        print(TITLES[i],k,round(item["output_lufs"],5),round(item["output_peak"],3),flush=True)
    levels = [d["output_lufs"] for d in group.values()]
    spread = max(levels)-min(levels)
    require(spread<=.01,"等响复核失败")
    row = dict(title=TITLES[i],frames=n,seconds=n/44100,shift=7,versions=group,target_lufs=target,
               spread=spread,report=digest(folder/"复核.json"),identical=seal["identical"])
    if old and not refresh:
        require(old==row,"记录变更")
    else:
        write(record,row)
    return row


def finish():
    rows,playlist = [],[]
    for i in range(4):
        folder = BASE/str(i)
        row = read(folder/"等响.json")
        require(row["report"]==digest(folder/"复核.json"), "审核报告变化")
        info = read(folder/"T.json")
        require(info["algorithm"]==digest(Path(edge.__file__)) and info["parent"]=="G" and
                info["sha256"]==row["versions"]["T"]["input"], "T 不符")
        result = read(folder/"复核.json")
        rows.append(row)
        playlist.append(dict(title=TITLES[i],seconds=row["seconds"],spots=spots(i,result["events"]),
                             files={k:d["file"] for k,d in row["versions"].items()}))
    doc = dict(songs=playlist,arms=NAMES,preferred="T")
    page = (ROOT/"studio/g_guard.html").read_text("utf8")
    marker = "/*MANIFEST*/null"
    require(page.count(marker)==1,"模板指纹异常")
    page = page.replace(marker,json.dumps(doc,ensure_ascii=False,allow_nan=False))
    path = HERE/"index.html"
    path.write_text(page,"utf8")
    write(HERE/"验收.json",dict(html=digest(path),songs=rows,playlist=doc))
    require(len(catalog())==21,"试听音轨总数不符")
    print(f"http://127.0.0.1:{PORT}/")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",type=int,nargs="*")
    p.add_argument("--verify",action="store_true")
    p.add_argument("--finish",action="store_true")
    a=p.parse_args()
    for i in a.ids:
        require(i in range(4),"曲目越界")
        publish(i,a.verify)
    if a.finish:
        finish()
