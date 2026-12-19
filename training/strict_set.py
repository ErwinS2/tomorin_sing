"""Build the final joint dataset from reviewed clips without touching the first pass."""
import csv
import json
import shutil
import os
from assets import ROOT, digest
from train import require_features


def rebuild():
    records=ROOT/"训练记录"
    src=records/"净选"/"特征"
    target=records/"精训"
    require_features(src)
    if target.exists():
        raise FileExistsError(target)
    audits,plan=[json.loads((src/f).read_text("utf8")) for f in ("audit.json","plan.json")]
    with (records/"纯度核查"/"逐段复核.csv").open(encoding="utf-8-sig",newline="") as f:
        review=list(csv.DictReader(f))
    blocked={r["net_clip"] for r in json.loads((records/"纯度核查"/"高风险.json").read_text("utf8")) if r["in_net"]}
    approved={}
    for r in review:
        clip=r["net_clip"]
        if r["in_net"]!="1" or not clip or clip in blocked:continue
        if float(r["harmonic_peak"])>=.020:continue
        if r["in_strict"]!="1" and not ("AI" in r["source"] and r["strict_reasons"]=="纯声仅用真人"):continue
        if clip in approved:raise ValueError("重复片段")
        approved[clip]=r
    dest=target/"特征"
    (dest/"train").mkdir(exist_ok=False,parents=True)
    (dest/"holdout").mkdir()
    filtered=[]
    meta=[]
    for entry,source in zip(audits,plan,strict=True):
        rows=[]
        if entry["split"]!="train":continue
        for row in entry["fragments"]:
            name=row.get("clip")
            if name not in approved:continue
            record=approved[name]
            if (record["bvid"],float(record["start"]),float(record["end"]))!=(source["bvid"],row["start"],row["end"]):
                raise ValueError("时间或来源不一致 "+name)
            path=src/"train"/name
            if path.parent!=src/"train" or path.resolve()!=path or digest(path)!=record["sha256"]:
                raise ValueError("片段校验失败 "+name)
            out=dest/"train"/name
            try:os.link(path,out)
            except OSError:shutil.copyfile(path,out)
            if digest(out)!=record["sha256"]:raise ValueError("复制校验失败")
            rows.append(row)
        if not rows:continue
        updated={**entry,"clips":len(rows),"candidates":len(rows),"fragments":rows,
                 "seconds":round(sum(r["end"]-r["start"] for r in rows),2)}
        for k in ("voiced_s","g4_s","c5_s"):
            updated[k]=round(sum(r[k] for r in rows),2)
        filtered.append(updated)
        meta.append({**source,"regions":[[r["start"],r["end"]] for r in rows]})
    count=sum(a["clips"] for a in filtered)
    if count!=len(approved) or count!=178:raise ValueError(count)
    def save(p,data):
        with p.open("x",encoding="utf8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
    save(dest/"audit.json",filtered)
    save(dest/"plan.json",meta)
    save(ROOT/"训练素材"/"精训.json",meta)
    save(target/"逐段白名单.json",approved)
    (dest/"READY").write_text(digest(dest/"audit.json"),"ascii")
    require_features(dest)
    print("通过复核",count,"排除",len(blocked))
    for ai in (True,False):
        x=[a for a,b in zip(filtered,meta) if ("AI" in b["origin"])==ai]
        print("AI" if ai else "真人",len(x), {k:round(sum(i[k] for i in x),2) for k in ["clips","seconds","g4_s","c5_s"]})


if __name__=="__main__":
    rebuild()
