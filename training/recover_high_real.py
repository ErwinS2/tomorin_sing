"""Local CPU-only audit of unseen high vocal intervals in existing tracks."""
import os

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")

import json
from pathlib import Path
from collections import defaultdict
from itertools import groupby
from functools import cache
import runpy

import numpy as np
import torch
from scipy import signal

from assets import digest, verified
from cover import audio
from training.pure20 import encoder
from training.prepare import periodicity
from vendor.rvc.rmvpe import RMVPE

root=Path(__file__).resolve().parents[1]
D=root/'训练素材'
R=root/'训练记录'
T=D/'真人高音复查'


def read(p):
    return json.loads(Path(p).read_text("utf-8-sig"))


@cache
def helpers():
    return runpy.run_path(str(D/"新声真人"/"核验.py"))


def tracks():
    tracks={r["bvid"]:r for r in read(D/"进阶.json") if r["origin"]=="真人歌曲分轨"}
    s=D/"候选"/"BV1pYJ7zpEuy-P4.json"
    info=read(s)
    tracks["BV1pYJ7zpEuy"]=dict(title="春日影 MyGO ver.",bvid="BV1pYJ7zpEuy",url=info["url"],
                    file="候选/"+s.stem+".m4a",sha256=info["sha256"])
    return tracks


def intervals():
    # Collect actual accepted fragments, not just the planned unprocessed regions.
    used=defaultdict(set)
    for folder in sorted(R.glob("*/特征")):
        if not (folder/"audit.json").exists():continue
        for src,r in zip(read(folder/"plan.json"),read(folder/"audit.json"),strict=True):
            if src.get("origin","真人歌曲分轨")!="真人歌曲分轨":continue
            rid=src.get("bvid",Path(src["file"]).stem.split("-")[0])
            for f in r["fragments"]:
                if f.get("clip"):
                    used[rid].add(tuple(round((f[k]+src.get("offset_s",0))*100) for k in ("start","end")))
    for g in ["高音真人","新声真人"]:
        for s in read(D/g/"精选.json"):
            used[s["bvid"]].add((round(s["offset_s"]*100),round(s["source_end_s"]*100)))
    return used


def gaps(n,occupied):
    mask=np.ones(n,dtype=bool)
    for a,b in occupied:
        mask[max(0,a-2):b+2]=False
    return np.where(np.diff(np.r_[0,mask,0].astype(int)))[0].reshape(-1,2)


def scan():
    used=intervals()
    gathered=[]
    for id,s in tracks().items():
        path=D/s['file']
        assert digest(path)==s["sha256"]
        stereo=audio.decode(path,0,None)
        mid,side=stereo.mean(axis=1),(stereo[:,0]-stereo[:,1])*.5
        n=len(mid)//441
        y=audio.resample(mid[:n*441],44100,16000)
        y=signal.sosfiltfilt(signal.butter(5,48,"high",fs=16000,output="sos"),y).astype("f")
        hz,conf=helpers()["pitch_fast"](y)
        samples=mid[:441*n].reshape(-1,441)
        loud=np.sqrt((samples**2).mean(1))
        strong=loud>.10*np.percentile(loud,97)
        ok=strong & (conf>=.80) & (hz>=659.25) & (hz<1000)
        hits=[]
        for a,b in gaps(n,used[id]):
            if (b-a)<120:continue
            for row in np.split(np.where(ok[a:b])[0]+a,np.where(np.diff(np.where(ok[a:b])[0])>25)[0]+1):
                if len(row)<10:continue
                p,q=row[0],row[-1]+1
                snr=float(10*np.log10((np.sum(side[p*441:q*441]**2)+1e-10)/(np.sum(mid[p*441:q*441]**2)+1e-10)))
                hits.append(dict(gap=[int(a),int(b)],span=[int(p),int(q)],e=len(row),f=int((hz[row]>=698.46).sum()),side=round(snr,2)))
        print(s["title"][:15],n,round(ok.sum()/100,2),round(sum(h["e"] for h in hits)/100,2),len(hits),flush=True)
        gathered.append(dict(title=s["title"],bvid=id,frames=n,eligible_count=int(ok.sum()),hits=hits))
    return gathered


def longest(bits):
    return max((sum(1 for _ in g) for key,g in groupby(bits) if key),default=0)


def analyze(sr,rm):
    n=len(sr)//441
    stereo=sr[:n*441].reshape(n,441,2)
    mid=stereo.mean(2)
    power=(mid**2).mean(1)
    side=(((stereo[:,:,0]-stereo[:,:,1])*.5)**2).mean(1)
    x=audio.resample(mid.ravel(),44100,16000)
    x=signal.sosfiltfilt(signal.butter(5,48,"high",fs=16000,output="sos"),x).astype("f")
    x*=.88/max(np.max(np.abs(x)),1e-7)
    with torch.inference_mode():
        p=rm.infer_from_audio(np.pad(x,(16000,16000),"reflect"),thred=.03)[100:100+n]
    hz,conf=helpers()["pitch_fast"](x)
    voiced=(np.sqrt(power)>.068*np.percentile(np.sqrt(power),97)) & (p>=85) & (p<=1000)
    high=(conf>=.8)&(np.abs(p-hz)<.035*p)&voiced
    return dict(x=x,rm=p,ac=hz,conf=conf,power=power,side=side,voiced=voiced,corr=periodicity(x,p),
            c=high&(p>=523.25)&(hz>=523.25),d=high&(p>=587.33)&(hz>=587.33),
            e=high&(p>=659.25)&(hz>=659.25),f=high&(p>=698.46)&(hz>=698.46))


def metrics(d,a,b):
    v=d["voiced"][a:b]
    c=d["corr"][a:b][v]
    p=d["rm"][a:b]
    raw=(d["power"][a:b].sum()+1e-10)
    side=(d["side"][a:b].sum()+1e-10)
    jumps=(np.abs(np.diff(np.log2(np.maximum(p,1))))>.6)&v[1:]&v[:-1]
    return dict(start=a,end=b,c5=int(d["c"][a:b].sum()),d5=int(d["d"][a:b].sum()),
            e5=int(d["e"][a:b].sum()),f5=int(d["f"][a:b].sum()),
            run=longest(d["e"][a:b]),side_db=round(float(10*np.log10(side/raw)),2),
            voiced=round(float(v.mean()),3),weak=round(float(np.mean(c<.70)),4) if len(c) else 1.,
            periodic=round(float(np.median(c)),4) if len(c) else 0.,jumps=int(jumps.sum()),
            spikes=int(np.sum(p>1000)))


def check():
    rm=RMVPE(str(verified("rmvpe.pt")),False,device="cpu")
    score=encoder()
    records=[]
    for q in read(T/"初检.json"):
        id=q["bvid"]
        if not q["hits"]:continue
        src=tracks()[id]
        path=D/src["file"]
        assert digest(path)==src["sha256"]
        sr=audio.decode(path,0,None)
        for h in q["hits"]:
            a,b=h["gap"]
            p,r=h["span"]
            # Additional context well outside each usable region protects F0 near cuts.
            start,stop=max(0,p-395),min(len(sr)//441,r+395)
            d=analyze(sr[start*441:stop*441],rm)
            lo,hi=p-start,r-start
            rec=dict(title=q["title"],bvid=id,hit=h,double_e=int(d["e"][lo:hi].sum()),
                double_f=int(d["f"][lo:hi].sum()),run=longest(d["e"][lo:hi]),
                median_rm=round(float(np.median(d["rm"][lo:hi])),1))
            if rec["double_e"]>=8:
                cand=[]
                for dur in (320,270,230,200,180,160,140,120):
                    for st in set([max(a,p-dur+10),min(b-dur,p-5),*range(max(a,p-dur+10),min(b-dur,p)+1,12)]):
                        if not a<=st<=p or st+dur>b or st+dur<r:continue
                        m=metrics(d,st-start,st-start+dur)
                        cand.append(m)
                def cost(m):
                    return (m["weak"]>.15)+(m["periodic"]<.90)+(m["side_db"]>-12)+(m["voiced"]<.57)+m["jumps"]+m["spikes"]-m["e5"]*.001-m["voiced"]*.1-m["periodic"]*.08-(m["end"]-m["start"])*.0005
                best=[]
                for m in sorted(cand,key=cost):
                    i,j=m["start"],m["end"]
                    if any(abs(i+start-u["start"])<30 and abs(j+start-u["end"])<30 for u in best):continue
                    x=d["x"][i*160:j*160]
                    m["harmonic_peak"]=helpers()["harmonic_peak"](x,d["rm"][i:j])
                    m["score"],m["high_sim"]=score(x,id)
                    m["start"]+=start
                    m["end"]+=start
                    best.append(m)
                    if len(best)==5:break
                rec["trials"]=best
            records.append(rec)
            print(src["title"][:9],p,rec["double_e"],rec["double_f"],rec["run"],rec["median_rm"],flush=True)
    return records

def gate(m):
    reasons=[]
    if m["side_db"]>-12:reasons.append("侧声")
    if m["weak"]>.15:reasons.append("弱周期")
    if m["periodic"]<.9:reasons.append("周期")
    if m["voiced"]<.57:reasons.append("少声")
    if m["jumps"] or m["spikes"]:reasons.append("跳变")
    if m["harmonic_peak"]>=.016:reasons.append("多声")
    if m["score"]<.435 and not (m["high_sim"]>=.435 and m["c5"]>.35*100):reasons.append("低声纹")
    return reasons

def wav_only():
    import soundfile as sf
    rm=RMVPE(str(verified("rmvpe.pt")),False,device="cpu")
    score=encoder()
    old={s.get("sha256") for p in R.glob("*/特征/plan.json") for s in read(p)}
    rows=[]
    for folder in ("高音真人","新声真人"):
        for q in read(D/folder/"精选.json"):
            if q["sha256"] in old or q["metadata"]["double_e5_s"]<.20:continue
            y,sr=sf.read(D/folder/q["file"],dtype="float32")
            assert sr==44100
            data=analyze(np.stack((y,y),1),rm)
            hits=np.where(data["e"])[0]
            row=dict(title=q["title"],bvid=q["bvid"],file=folder+"/"+q["file"],
                     offset_s=q["offset_s"],risk=q["metadata"]["risk"],e5=int(len(hits)),run=longest(data["e"]),spans=[])
            for cluster in np.split(hits,np.where(np.diff(hits)>1)[0]+1):
                if len(cluster)<20: continue
                i,j=int(cluster[0]),int(cluster[-1]+1)
                row["spans"].append([i,j])
            if not row["bvid"] in tracks() and row["spans"]:
                groups=[]
                for i,j in row["spans"]:
                    for s in range(0,i+1,4):
                        for e in range(max(j,s+120),len(data["e"])+1,16):
                            m=metrics(data,s,e)
                            if m["periodic"]<.9 or m["weak"]>.15 or m["voiced"]<.57 or m["jumps"] or m["spikes"]:continue
                            x=data["x"][s*160:e*160]
                            m["harmonic_peak"]=helpers()["harmonic_peak"](x,data["rm"][s:e])
                            if m["harmonic_peak"]>=.016: continue
                            groups.append(m)
                keep=[]
                for m in sorted(groups,key=lambda r: -r["e5"]*.01-r["voiced"]*.2+r["harmonic_peak"]*3-(r["end"]-r["start"])*.001):
                    i,j=m["start"],m["end"]
                    if any(abs(i-r["start"])<20 and abs(j-r["end"])<20 for r in keep):continue
                    m["score"],m["high_sim"]=score(data["x"][i*160:j*160],q["bvid"])
                    m["side_db"]=q["metadata"]["side_db"]
                    keep.append(m)
                    if len(keep)>=4:break
                row["trials"]=keep
            rows.append(row)
    return rows

def crop(start=158,end=278):
    import soundfile as sf
    folder=D/"高音真人"
    source=next(s for s in read(folder/"精选.json") if s["file"]=="精选/4501_騒混出.wav")
    path=folder/source["file"]
    assert digest(path)==source["sha256"]
    y,sr=sf.read(path,dtype="float32")
    assert sr==44100 and y.ndim==1
    z=y[441*start:441*end].copy()
    assert len(z)==441*(end-start)
    fade=np.linspace(0,1,round(.006*44100),dtype="f")
    z[:len(fade)]*=fade
    z[-len(fade):]*=fade[::-1]
    return z,source



# Indices refer to the exact, hashed measurement report. Raw audio is never changed.
LISTENED=[3,5,10,14,15,17,19,22,25,26,27,28,29,30,32,35,36,37,43,45,47,49,50,51,52]
COMMENTS={
    3:"旋律清晰，但声纹偏低，原分轨整体滤波重，二基频未通过。",
    5:"接近喊白。",
    10:"同步声部密集。",
    14:"后面紧跟低声部应答，前段单独截取仍超过二基频线。",
    19:"尾部第二声部进入，缩短仍有重叠风险。",
    25:"统计可过线，实为喊白。",
    28:"尾字延长有重叠感，二基频和跳变均未通过。",
    29:"前半听出齐唱，后半独唱截至已使用片段前可用歌声过短。",
    35:"尾音混响重，原曲有成员和声。",
    36:"多人交叠喊白。",
    37:"喊白和残响。",
    43:"喊白与异声部接续。",
    45:"喊白。",
    47:"喊白。",
    49:"喊白后出现异声部。",
    50:"音高断续越过 E5，最长 70 ms。",
    52:"另一遍相同旋律，音高断续越过 E5，最长 90 ms。",
}
CHECKSUMS={
    "初检.json":"1d1ca03acc7a841ef77df2a840814db6626c65d118846fd334b2b5b916a88384",
    "双测.json":"03cc8d87eabc3371b14eef9069366ca65ce0c907da76a6437980b34f300644d6",
    "旧片.json":"95b9a5516a5af9c096594496c25776fa736dec0f160eb1e4a7d574193b20fc62"
}


def check_archive(recompute=False):
    for k,sha in CHECKSUMS.items():
        if digest(T/k)!=sha:raise ValueError("测量记录变更 "+k)
    if recompute:
        for key,func in zip(CHECKSUMS,(scan,check,wav_only)):
            if func()!=read(T/key):
                raise ValueError("完整重测与历史结果不同，请另行复核 "+key)
    used=intervals()
    records=read(T/"双测.json")
    raw=tracks()
    for src in raw.values():
        if digest(D/src["file"])!=src["sha256"]:raise ValueError(src["file"])
    if any(r["bvid"] not in raw for r in records):raise ValueError("音源清单变更")
    for row in records:
        for m in row.get("trials",[]):
            if any(m["start"]<b and m["end"]>a for a,b in used[row["bvid"]]):
                raise ValueError("所检片段与现有训练区间重叠，需重新标注")
            if m["run"]>=20 and not gate(m):
                raise ValueError("发现通过数值线的持续 E5，需要独立听评")
    return records,raw


def quarantine():
    # Only a conveniently playable lead for future authentication. Never export a train plan.
    import soundfile as sf
    z,src=crop()
    target=T/"隔离_騒混出_171.45-172.65.wav"
    if src["sha256"]!="5843e74846775c36f0f2deb368a85ddecb71c6b928895a19d69fdd108f11fa8b":
        raise ValueError("4501 原切片变更")
    if any(s.get("bvid")==src["bvid"] for p in R.glob("*/特征/plan.json") for s in read(p)):
        raise ValueError("本歌曲已经进入特征库，需重新检查范围")
    if not target.exists():sf.write(target,z,44100,subtype="PCM_24")
    y,sr=sf.read(target,dtype="float32")
    if sr!=44100 or len(y)!=len(z) or np.max(abs(y-z))>2**-22:raise ValueError(target)
    rm=RMVPE(str(verified("rmvpe.pt")),False,device="cpu")
    score=encoder()
    d=analyze(np.stack((y,y),1),rm)
    m=metrics(d,0,len(y)//441)
    m["run_f5"]=longest(d["f"])
    m["harmonic_peak"]=helpers()["harmonic_peak"](d["x"],d["rm"])
    m["score"],m["high_sim"]=score(d["x"],src["bvid"])
    m.pop("side_db")  # mono cut cannot independently verify stereo side
    return dict(training_eligible=False,reason=["原曲有成员和声","原整片二基频高于门槛",
                "现仅存单声道裁剪，无法回查完整原轨和左右声道"],
        title=src["title"],url=src["url"],bvid=src["bvid"],file=target.name,sha256=digest(target),
        offset_s=171.45,source_end_s=172.65,source_sha256=src["source_sha256"],
        cut_from="高音真人/"+src["file"],cut_sha256=src["sha256"],cut_from_s=1.58,cut_to_s=2.78,
        parent_harmonic_peak=src["metadata"]["harmonic_peak"],parent_side_db=src["metadata"]["side_db"],
        metrics_10ms=m)


def main():
    import argparse
    torch.set_num_threads(2)
    p=argparse.ArgumentParser(description="本地真人高音复查，只验证旧素材，不执行分离或训练")
    p.add_argument("--recompute",action="store_true",help="重算初检、双测、旧片")
    args=p.parse_args()
    rows,sources=check_archive(args.recompute)
    checks=[]
    for i,r in enumerate(rows):
        src=sources[r["bvid"]]
        checks.append(dict(id=i,title=r["title"],url=src["url"],source_sha256=src["sha256"],
            span_s=[v/100 for v in r["hit"]["span"]],longest_e5_s=r["run"]/100,reviewed=i in LISTENED,
            review=COMMENTS.get(i,""),issues=[gate(m) for m in r.get("trials",[])]))
    archive=quarantine()
    for file,data in (("逐点复核.json",checks),("隔离.json",[archive]),("精选.json",[])):
        dest=T/file
        if not dest.exists():
            dest.write_text(json.dumps(data,ensure_ascii=False,indent=2),"utf8")
        if data!=read(dest):raise ValueError("复核结果不一致 "+dest.name)
    print("正式新增 0 段；隔离候选 1 段。",archive["metrics_10ms"])


if __name__=="__main__":main()
