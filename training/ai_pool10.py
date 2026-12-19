"""Build synthetic candidates from their original separated stems, on CPU only."""
from pathlib import Path
import hashlib
import json
import unicodedata

import numpy as np
import parselmouth
import soundfile as sf
import soxr
from scipy.ndimage import median_filter
from scipy.signal import correlate

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/"训练记录"
M = ROOT/"训练素材"
BASE = LOG/"数据集10"/"AI候选"
ARCHIVE = LOG/"架构06-咬字与声源"/"AI候选诊断.json"
LOCK = "db52e4fa8129823b4998ded3d45d831f5ecde7d3d0bc89fdf5e066952bfefb89"
SR = 44100
C5 = 440*2**.25


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s).lower() if c.isalnum())


def forbidden():
    refs = read(LOG/"P0审查"/"独立留出"/"冻结清单.json")["references"]
    refs += [r for r in read(M/"持续寻声"/"第三轮精选"/"试听清单.json") if r["bvid"]=="BV1xzcuewEKT"]
    for songlist in (ROOT/"输入").glob("*/曲目.json"):
        refs += read(songlist)
    titles = [*read(ARCHIVE)["scope"]["held_out"],"浪漫血液","黑色幽默","猛独が襲う","猛独侵袭","僕は","搁浅","茜","花海"]
    return set(map(key,titles + [r["title"] for r in refs])), {
        r.get(k) for r in refs for k in ("bvid","sha256","source_sha256") if r.get(k)
    } | {"BV1Ti42197N8","BV1xzcuewEKT","a74b99107c6c43e620fdf94f6d973bd4afd8d3530f1c089168d8488273798e01"}


def boundaries(mask, minimum=1):
    a,b = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2).T
    return [[int(i)/100,int(j)/100] for i,j in zip(a,b) if j-i>=minimum]


def seconds(intervals):
    return round(sum(b-a for a,b in intervals),2)


def features(stereo):
    """Secondary periodicity and harmonic-tilt screen, not a physiological label."""
    mono = stereo.mean(1)
    n = len(mono)//441
    amp = np.sqrt(np.mean(mono[:n*441].reshape(n,441)**2,axis=1)+1.e-14)
    x = soxr.resample(mono, SR, 16000)
    pitch = parselmouth.Sound(x, sampling_frequency=16000).to_pitch_ac(
        time_step=.01,pitch_floor=78,pitch_ceiling=1050)
    ids = np.rint(((np.arange(n)+.5)/100-pitch.x1)/pitch.dx).astype(int)
    valid = (ids>=0)&(ids<pitch.nx)
    ids = np.clip(ids,0,pitch.nx-1)
    hz = pitch.selected_array["frequency"][ids]
    strength = pitch.selected_array["strength"][ids]
    active = valid & (hz>0) & (amp>.065*np.percentile(amp,97)) & (strength>=.60)
    hz = np.where(active,hz,0.)
    # Project 40 ms tapered windows onto individual harmonics at measured F0.
    t = np.arange(-320,320)
    xx = np.pad(x,320)[(np.arange(n)*160+400)[:,None]+t] * np.hanning(len(t))
    ph = np.exp(-2j*np.pi*hz[:,None]*t/16000)
    mags = np.stack([np.abs((xx*ph**k).sum(1)) for k in range(1,6)])
    db = 20*np.log10(np.maximum(mags,1e-7))
    tilt = median_filter(db[0]-db[1],5)
    high = boundaries((hz>=C5)&(hz<870))
    hint = (hz>=390)&(hz<870)&(strength>=.77)&(tilt>=5.) & (
        median_filter(db[0]-np.max(db[2:],axis=0),5)>3.)
    airy = boundaries(median_filter(hint.astype(int),5).astype(bool)&active&(hz>=390),12)
    side = 10*np.log10((np.mean((stereo[:,0]-stereo[:,1])**2)+1e-12)/
                      (np.mean((stereo[:,0]+stereo[:,1])**2)+1e-12))
    return dict(c5_s=seconds(high),high_ranges=high,g4_s=int((hz>=392).sum())/100,
                falsetto_s=seconds(airy),falsetto_ranges=airy,falsetto_confirmed=False,
                tags=(["C5+"] if high else [])+(["轻高音/假声倾向待核"] if airy else []),
                side_db=round(float(side),3),voiced_s=int(active.sum())/100,
                median_strength=round(float(np.median(strength[active])),3) if active.any() else 0.,
                over870_s=int((hz>=870).sum())/100)


def sources():
    require(digest(ARCHIVE)==LOCK, "AI 诊断清单发生变动")
    data = read(ARCHIVE)
    plans = {}
    for folder, sums in data["scope"]["manifests"].items():
        if folder=="新训163":
            continue
        f = LOG/folder/"特征"/"plan.json"
        require(digest(f)==sums["plan"], "历史特征计划变动 "+folder)
        for row in read(f):
            if row["origin"]=="AI翻唱":
                plans[row["sha256"]] = row
    picked = []
    for item in data["candidates"]:
        e = item["evidence"]
        row = plans[e["media_sha256"]]
        require(all(e[k]==row[k] for k in ["title","bvid","source_sha256"]), "来源未匹配")
        picked.append(dict(row,id=item["id"],start_s=e["start_s"],end_s=e["end_s"],
                           source_group="历史独立片段",archive_c5_s=item["metrics"]["c5_s"]))
    for group in ("高音AI","新声AI"):
        for row in read(M/group/"候选清单.json"):
            if row["sha256"] in plans:
                continue
            a,b = row["regions"][0]
            picked.append(dict(row,id=f"AI{len(picked)+3:03}",file=group+"/"+row["file"],
                               start_s=round(row["offset_s"]+a,2),end_s=round(row["offset_s"]+b,2),
                               source_group="旧库复听入选未训练",archive_c5_s=row["c5_s"]))
    return picked


def check_source(row, reserved):
    titles, protected = reserved
    require(row["origin"]=="AI翻唱" and row["bvid"] in row["url"], "AI 信息不符")
    require(row["bvid"] not in protected and row["sha256"] not in protected and
            row["source_sha256"] not in protected and key(row["title"]) not in titles and
            not any(x in key(row["title"]) for x in ("黑色幽默","浪漫血液","猛独が襲う","僕は")), "曲目或来源冲突")
    media = (M/row["file"]).resolve()
    require(M in media.parents and media.suffix.lower()==".wav" and digest(media)==row["sha256"],
            "原始分轨校验失败 "+str(media))
    return media


def extract(row, reserved):
    src = check_source(row, reserved)
    a,b = [round((row[k]-row["offset_s"])*SR) for k in ("start_s","end_s")]
    require(0<=a<b<=sf.info(src).frames and (b-a)%441==0, "切片时标异常 "+str(row))
    wave, sr = sf.read(src,start=a,stop=b,dtype="float32",always_2d=True)
    require(wave.shape==(b-a,2) and sr==SR and np.isfinite(wave).all() and
            np.abs(wave).max()>.005, "候选数据异常")
    return src,wave


def export(row, src, wave, metrics):
    out = BASE/"原片"/(row["id"]+".wav")
    out.parent.mkdir(exist_ok=True, parents=True)
    if not out.exists():
        sf.write(out,wave,SR,subtype="FLOAT")
    copy, rate = sf.read(out,dtype="float32", always_2d=True)
    require(rate==SR and sf.info(out).subtype=="FLOAT" and np.array_equal(copy,wave), "副本不一致")
    keys = ("id","origin","source_group","title","bvid","url","source_sha256","start_s",
            "end_s","offset_s","separation","archive_c5_s","review","risk")
    return dict({k:row[k] for k in keys if k in row},file=out.relative_to(ROOT).as_posix(),
                sha256=digest(out),stem_file=src.relative_to(ROOT).as_posix(),
                stem_sha256=row["sha256"],duration_s=len(wave)/SR,
                pcm_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),**metrics)


def overlap(x, y):
    return (x["source_sha256"]==y["source_sha256"] or x["bvid"]==y["bvid"]) and (
        max(x["start_s"],y["start_s"])<min(x["end_s"],y["end_s"]))


def signature(wave):
    x = soxr.resample(wave.mean(1),SR,8000)
    return x/max(float(np.linalg.norm(x)),1.e-12)


def run():
    reserved = forbidden()
    rows = sources()
    seen, accepted = [], []
    for row in rows:
        src, wave = extract(row, reserved)
        require(not any(overlap(row,prev) for prev in accepted), "同源重叠")
        x = signature(wave)
        peak = max((float(np.max(abs(correlate(x,x0,method="fft")))) for x0 in seen), default=0)
        require(peak<.95, "近重复 "+row["id"])
        detail = features(wave)
        record = export(row,src,wave,detail)
        accepted.append(dict(record,highest_prior_corr=round(peak,5)))
        seen.append(x)
    counts = dict(clips=len(accepted),sources=len(set(q["bvid"] for q in accepted)),
                  **{k:round(sum(q[k] for q in accepted),2) for k in [
                      "duration_s","c5_s","g4_s","falsetto_s"]})
    meta = dict(summary=counts,clips=accepted,archive_sha256=LOCK,
                note="本机实验候选。原调、44.1 kHz 双声道浮点。片内范围为左闭右开。假声倾向采用高区稳定基频和前五谐波衰减线索，未确认为生理假声。未混入真人索引。")
    (BASE/"清单.json").write_text(json.dumps(meta,ensure_ascii=False,allow_nan=False,indent=2)+"\n","utf8")
    print(counts)


# Local stem offsets on the 10 ms grid. These regions do not overlap the first
# bank. New proposals go through the holdout, timing, and waveform checks below.
EXTRA = {
 "说了再见": [ [0.92, 4.27], [9.32, 12.88], [12.88, 16.7], [17.49, 19.04], [19.89, 22.27], [22.27, 24.04]],
 "借口": [ [1.46, 5.69], [8.28, 10.81], [10.81, 14.24], [20.25, 24.08]],
 "燕无歇": [ [0.97, 3.72], [4.66, 7.86], [7.86, 10.87], [14.11, 17.59]],
 "泡沫": [ [21.16, 24.03]],
 "谁": [ [7.92, 11.08], [17.41, 20.26]],
 "最佳损友": [ [0.97, 3.5], [13.43, 16.84]],
 "恋人": [ [1.72, 4.76], [4.76, 8.58], [8.58, 11.65], [11.65, 15.44], [15.44, 18.41], [21.95, 24.68]],
 "无数": [ [0.85, 2.81], [9.48, 12.74], [20.07, 22.82], [22.82, 25.07], [25.07, 27.29]],
 "雨爱": [ [1.25, 3.92]]
}
OTHERS = {
    "恋人": ("BV1bi6GBmEPm",45,"e1657ed801a4b60504ca010bd7bd4999c587b8310b9bc1bee8f8c3252cb3bf3a"),
    "无数": ("BV1k54TzgEUe",58,"b2a9c5dac8749d9ba117b37648dfdfb01f42355b76356e2bf3eed6bc2848ebfb"),
}


def recheck_time(original,stem,offset):
    """Verify independent time anchors of previously unindexed stems."""
    import subprocess
    pcm = subprocess.check_output(["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(original),
                                   "-ac","1","-ar","8000","-f","f32le","-"])
    src = np.frombuffer(pcm,"<f4")
    ref = signature(sf.read(stem,dtype="float32",always_2d=True)[0])
    anchors = []
    for t in (1,6,11,16,21,24):
        region = ref[t*8000:(t+4)*8000]
        j = int(np.argmax(np.abs(correlate(src,region,mode="valid",method="fft"))))
        score = float(np.corrcoef(src[j:j+len(region)],region)[0,1])
        if abs(j-(offset+t)*8000)<=16 and score>.38:
            anchors.append(dict(at_s=t,measured_offset_s=j/8000-t,correlation=round(score,4)))
    require(len(anchors)>=3, "原始时间校验不通过")
    return anchors


def extra_source(title,old):
    item={}
    if title in OTHERS:
        bv, offset, sha = OTHERS[title]
        path = M/"候选"/"进阶分离"/(title+".wav")
        original = M/"候选"/(bv+".m4a")
        meta = read(original.with_suffix(".json"))
        require(title in meta["title"] and "高松灯" in meta["title"] and meta["uploader"]=="Mrcower"
                and digest(path)==sha and digest(original)==meta["sha256"], "投稿来源不符")
        item=dict(title=title,origin="AI翻唱",bvid=bv,url=meta["url"],offset_s=offset,
                  sha256=sha,file=path.relative_to(M).as_posix(),source_sha256=meta["sha256"],
                  separation="旧进阶分轨，未存分离参数",
                  review="沿用原投稿音高。投稿标注升12key，依投稿系列和标题归入AI，音色待核。",
                  offset_anchors=recheck_time(original,path,offset), source_title=meta["title"])
    elif title=="雨爱":
        path = M/"持续寻声/发声专项/AI参考/分轨/BV1LQdUBMEzK_019_030.wav"
        raw = read(path.with_suffix(".json"))
        item=dict(title=title,bvid=raw["name"],url=raw["url"],offset_s=raw["start"],origin="AI翻唱",
                  sha256=raw["sha256"],file=path.relative_to(M).as_posix(),source_sha256=raw["source"],
                  separation=raw["separation"]["model"], review="专项原分轨早段，仅作轻声候选")
    else:
        item = next(row for row in old if row["title"]==title and row["offset_s"]<100
                    and row["source_group"]=="历史独立片段")
        item = {k:item[k] for k in ["title","bvid","url","offset_s","origin","file","sha256",
                                      "source_sha256","separation"]}
    require(digest(M/"候选"/(item["bvid"]+".m4a"))==item["source_sha256"], "对应原混音已变动")
    return item


def extra():
    import sys
    from training.register10 import analyze
    sys.path.insert(0,str(ROOT/".cache"/"purity_ort"))
    from training.retrieval_similarity import speaker
    from scipy.fft import rfft
    from scipy.ndimage import maximum_filter1d,uniform_filter1d
    score = speaker()
    initial = read(BASE/"清单.json")["clips"]
    reserved = forbidden()
    old = sources()
    seen, bank, kept, rejected = [], [], [], []
    for clip in initial:
        path = ROOT/clip["file"]
        require(digest(path)==clip["sha256"], "原片变动")
        seen.append(signature(sf.read(path,dtype="float32",always_2d=True)[0]))
        bank.append(clip)
    number=50
    for title, intervals in EXTRA.items():
        template = extra_source(title,old)
        for a,b in intervals:
            number+=1
            row=dict(template,id=f"AI{number:03}",start_s=round(template["offset_s"]+a,2),
                     end_s=round(template["offset_s"]+b,2),source_group="增补原分轨独立窗口")
            require(not any(overlap(prev,row) for prev in bank), "与已选素材重叠 "+row["id"])
            path,wave=extract(row,reserved)
            sig=signature(wave)
            peak=max(float(np.max(np.abs(correlate(sig, earlier,method="fft")))) for earlier in seen)
            acoustic=features(wave)
            reg=analyze(wave.mean(1),SR)
            mono=soxr.resample(wave.mean(1),SR,16000)
            sim=score(mono)
            # Scan for persistent residual second harmonics, using the existing
            # 80 ms purity audit with the pitch re-estimated on these new cuts.
            p=parselmouth.Sound(mono,sampling_frequency=16000).to_pitch_ac(
                time_step=.01,pitch_floor=75,pitch_ceiling=1050)
            idx=np.arange(4,len(mono)//160-4,2)
            k=np.clip(np.rint((idx*.01-p.x1)/p.dx).astype(int),0,p.nx-1)
            hz=p.selected_array["frequency"][k]
            frames=mono[idx[:,None]*160+np.arange(-640,640)]
            level=np.sqrt((frames**2).mean(1))
            mask=(hz>130)&(hz<880)&(level>.14*np.percentile(level,95))
            spec=abs(rfft((frames*np.hanning(1280)).astype("f"),4096,axis=1)[:,:770])
            energy=np.sqrt((spec**2).sum(1)+1.e-12)
            line=np.arange(spec.shape[1])*16000/4096
            ref=hz[:,None].clip(90,1000)
            dist=abs(line-np.round(line/ref)*ref)
            spec[(dist<np.maximum(35,line*.035))|(line[None]<110)] = 0.
            tones=np.arange(155,700,5)
            loc=np.rint(tones[:,None]*np.arange(1,5)*4096/16000).astype(int)
            amps=maximum_filter1d(spec,size=5,axis=1)[:,loc]
            rank=np.sqrt(np.partition(amps,1,axis=-1)[:,:,1]*np.minimum(amps[:,:,0],amps[:,:,1]))
            rank/=energy[:,None]
            rank[(abs(tones[None]/ref-1)<.16)|(~mask[:,None])] = 0.
            risk=float(uniform_filter1d(maximum_filter1d(rank,8,axis=1),11,axis=0,mode="constant").max())
            reasons=[]
            if sim<.27:
                reasons.append("相似度过低")
            if peak>=.90:
                reasons.append("疑似近重复")
            if not (reg["high_candidate"] or reg["falsetto_candidate"]):
                reasons.append("缺少连续高音或轻薄声")
            if acoustic["over870_s"]>.14 or acoustic["side_db"]>-8.5 or risk>.04:
                reasons.append("高频或侧声、重叠风险")
            extra_fields=dict(similarity=round(sim,4), second_pitch_risk=round(risk,5),
                              highest_prior_corr=round(peak,5),register10=reg)
            if reasons:
                rejected.append(dict(row,reasons=reasons,**extra_fields))
            else:
                record=export(row,path,wave,acoustic)
                record.update(extra_fields)
                for key_ in ("offset_anchors","source_title"):
                    if key_ in row:
                        record[key_]=row[key_]
                kept.append(record)
                bank.append(record)
                seen.append(sig)
            print(row["id"],title,a,b,round(sim,3),round(risk,4),round(peak,3),reasons or "ok",flush=True)
    counts=dict(clips=len(kept),duration_s=round(sum(x["duration_s"] for x in kept),2),
                sources=len(set(q["bvid"] for q in kept)),
                clear_c5_s=round(sum(x["register10"]["clear_c5_s"] for x in kept),2),
                falsetto_s=round(sum(x["register10"]["falsetto_s"] for x in kept),2))
    meta=dict(summary=counts,clips=kept,rejected=rejected,base_sha256=digest(BASE/"清单.json"),
              note="原始分轨增补候选，考虑保量适当放宽门槛，未作人工音质保证。假声仅为线索，建议按 register10 复核。")
    (BASE/"增补清单.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf8")
    print(counts)


def verify():
    """No training code or model is loaded. Compare source samples and protected takes."""
    from training import p0_holdout as p0
    first=read(BASE/"清单.json")
    second=read(BASE/"增补清单.json")
    require(first["archive_sha256"]==digest(ARCHIVE)==LOCK and
            second["base_sha256"]==digest(BASE/"清单.json"), "批次校验失败")
    rows=first["clips"]+second["clips"]
    p0_doc=read(p0.MANIFEST)
    require(digest(p0.MANIFEST)==p0.FROZEN,"留出清单改变")
    refs=list(p0_doc["references"])
    refs += [dict(r,path="训练素材/"+r["file"]) for r in read(M/"持续寻声"/"第三轮精选"/"试听清单.json")
             if r["bvid"]=="BV1xzcuewEKT" and r["offset_s"] in (167.31,176.81)]
    require(len(refs)==4, "留出片段缺失")
    black,=[x for x in read(ROOT/"输入/慢情歌对照/曲目.json") if x["title"]=="黑色幽默"]
    held=p0.occupied(refs+[p0_doc["practical_comparison"],black])
    prior=p0.occupied(read(LOG/"新训163"/"特征"/"plan.json"))
    require(not p0.occupied(rows)&(held|prior), "与原训练或留出曲目冲突")
    require(len(rows)==len(set(r["id"] for r in rows))==len(set(r["pcm_sha256"] for r in rows)),
            "候选波形或编号重复")
    refs_wave=[]
    for ref in refs:
        path=ROOT/ref["path"]
        require(digest(path)==ref["sha256"],"留出文件变动")
        w,sr=sf.read(path,always_2d=True,dtype="float32")
        refs_wave.append(p0.mono(w.mean(1),sr))
    names=forbidden()
    comparisons=[]
    earlier=[]
    for i,item in enumerate(rows):
        require(not any(overlap(prev,item) for prev in rows[:i]), "同源重叠")
        path=ROOT/item["file"]
        require(path.resolve().parent==BASE/"原片" and digest(path)==item["sha256"],"副本校验失败")
        stem=Path(item["stem_file"]).relative_to("训练素材")
        _,raw=extract(dict(item,file=stem,sha256=item["stem_sha256"]),names)
        w,sr=sf.read(path,dtype="float32",always_2d=True)
        require(sr==SR and sf.info(path).subtype=="FLOAT" and np.array_equal(w,raw)
                and hashlib.sha256(raw.tobytes()).hexdigest()==item["pcm_sha256"],"原片失配")
        x=p0.mono(w.mean(1),sr)
        held_score=max(p0.correlation(y,x) for y in refs_wave)
        best,nearest=max(((p0.correlation(y,x),uid) for uid,y in earlier),default=(0.,None))
        comparisons.append(dict(id=item["id"], max_reference_corr=round(held_score,6),
                               max_prior_ai_corr=round(best,6), nearest=nearest))
        earlier.append((item["id"],x))
    a=max(r["max_reference_corr"] for r in comparisons)
    b=max(r["max_prior_ai_corr"] for r in comparisons)
    result=dict(clips=len(rows),sources=len(set(r["bvid"] for r in rows)),
                seconds=round(sum(r["duration_s"] for r in rows),2),
                sums={n:digest(BASE/n) for n in ("清单.json","增补清单.json")},
                script=digest(Path(__file__)), original_sample_exact=True, reference_count=len(refs),
                threshold=p0.THRESHOLD, max_reference_corr=a, max_prior_ai_corr=b,
                pairs=comparisons, ok=max(a,b)<p0.THRESHOLD)
    (BASE/"核验.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf8")
    print({k:v for k,v in result.items() if k!="pairs"})
    require(result["ok"],"需复查相似片段")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--extra",action="store_true")
    mode.add_argument("--verify",action="store_true")
    opt=parser.parse_args()
    if opt.verify:
        verify()
    elif opt.extra:
        extra()
    else:
        run()
