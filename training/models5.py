"""One model comparison per song. No octave or post-pitch trials."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import islice

import torch

from assets import ROOT, digest, verified
from cover import audio, stem_library
from training import mandarin as m, ballads, octave20, retrieval_akane, thermal
from training.longrun import atomic
from training.post_octave import fingerprints
from training.verify_ballads import read, require, check_song, observations, summarize, SCOPES

GROUP = "模型对照升5"
OUT = ROOT / "输出" / GROUP
WORK = ROOT / "训练记录" / GROUP
SOLO = ROOT / "训练记录" / "浏览器-20261218-004553-c7c212"
LABELS = dict(classic="网络经典", selected="联合精训 20", pure20="纯净微调 20+2", solo="独唱增补 20+2")
KEYS = tuple(LABELS)


def bundle():
    paths, _ = ballads.bundle()
    model = SOLO / "模型" / "voice-2.pth"
    index = model.with_name("voice.index")
    scores = read(SOLO / "评估-2.json")
    cfg = read(SOLO / "配置.json")
    require(cfg["dataset"] == "独唱增补" and cfg["parent"] == "精训20"
            and cfg["audit_sha256"] == digest(SOLO.parent / "独唱增补" / "特征" / "audit.json")
            and (digest(model),digest(index)) == (scores["model_sha256"],scores["index_sha256"]),
            "独唱增补模型校验失败")
    paths = dict(classic=(verified("tomori/tomori.pth"), verified("tomori/tomori.index")),
                 selected=paths["selected"], pure20=paths["pure20"], solo=(model,index))
    ids = {k:dict(label=LABELS[k],model=digest(a),index=digest(b)) for k,(a,b) in paths.items()}
    return paths, ids


def catalog():
    # Freeze offsets & source hashes independently of legacy auditions.
    head = list(islice(octave20.inputs(), len(octave20.EXCERPTS)))
    for artist, title, start, sha, _, _ in head:
        yield dict(artist=artist, title=title, start=start, source=sha, collection="开发",
                   focus="听字头、强声和长音的稳定性。")
    for folder in ("慢情歌对照","华语对照"):
        music = ROOT / "输入" / folder
        for r in read(music / "曲目.json"):
            old = read(ROOT / "输出" / folder / Path(r["file"]).stem / "对照.json")
            require(old["title"] == r["title"] and old["source"] == r["sha256"], "原曲或选段变更")
            yield dict(artist=r["artist"], title=r["title"], start=old["start"], source=r["sha256"],
                       collection=folder, file=r["file"], focus=r["focus"])
    artist,title,start,sha,_,_ = retrieval_akane.inputs()
    yield dict(artist=artist,title=title,start=start,source=sha,collection="开发",
               focus="听日语发音、换气与高音的连贯性。")


def sources(row):
    start = row["start"] - m.MARGIN
    if row["collection"] == "开发":
        if row["title"] == "茜":
            artist, title, pos, sha, vox, bed = retrieval_akane.inputs()
            require((artist,title,pos,sha) == tuple(row[k] for k in ("artist","title","start","source")),
                    "日语选段与原曲不符")
            return vox, bed
        base = ROOT/"输出"/(row["title"]+" 精训20轮 升5")
        return tuple(audio.decode(base/f, start, m.WINDOW) for f in ("01_原人声.wav","02_原伴奏.wav"))
    music = ROOT / "输入" / row["collection"]
    path = m.path_for(dict(file=row["file"],sha256=row["source"]), music)
    song, vox, _, meta = stem_library.extract(path,start,m.WINDOW,False,"cuda",
                                             lambda *_:None,cache_only=True)
    require(meta["hit"] and not meta["computed"], "未找到原始分轨缓存")
    return vox, song-vox


def validate(folder, row, ids):
    require(row["pitch"] == 5 and row["rate"] == m.RATE and row["room"] == .08 and
            row["guide"]["pitch_plan"] == dict(voice_semitones=5,rvc_semitones=5,
                                               backing_semitones=5,vocal_post_semitones=0),
            "只允许直接升五半音")
    require(row["models"] == ids, "模型配置变化")
    for scope in SCOPES:
        observations(row,scope,keys=KEYS)
    spread, peak = check_song(folder,row,{k:(v["model"],v["index"]) for k,v in ids.items()},keys=KEYS)
    return dict(spread_lu=spread, peak_dbtp=peak)


def render(session, row, ids, audit):
    name = row["artist"]+" - "+row["title"]
    folder = OUT/name
    dest = folder/"对照.json"
    expected = dict(**row, pitch=5, duration=m.LENGTH, room=.08, rate=m.RATE, models=ids)
    if dest.exists():
        prev = read(dest)
        require(all(prev[k]==v for k,v in expected.items()), f"{name} 已有其他版本，请先归档")
        if audit:
            require(prev["pcm_sha256"] == fingerprints(*sources(row)), "源分轨变化")
            validate(folder,prev,ids)
        else:
            require(all(digest(folder/(k+".wav"))==prev["hashes"][k] for k in KEYS), "试听文件损坏")
        return prev
    require(not audit,f"{name} 尚未生成")
    m.yield_to_studio()
    thermal.pause_if_hot(block=True)
    vox, bed = sources(row)
    expected["pcm_sha256"] = fingerprints(vox,bed)
    result = session.convert(vox,bed,5,keys=KEYS)
    require(result is not None, f"{name} 人声不足")
    mixes, scores, guide = result
    expected.update(target_lufs=m.match_loudness(mixes),guide=guide,praat=scores,hashes={})
    with TemporaryDirectory(dir=WORK) as td:
        stage=Path(td)
        for key, mix in zip(KEYS,mixes,strict=True):
            wav = stage/(key+".wav")
            audio.save(wav,mix,final=True)
            expected["hashes"][key] = digest(wav)
        expected["checks"] = validate(stage,expected,ids)
        folder.mkdir(exist_ok=True,parents=True)
        for key in KEYS:
            (stage/(key+".wav")).replace(folder/(key+".wav"))
        atomic(dest,expected)
    return expected


def report(rows):
    songs = [r for r in rows if r["collection"] != "开发"]
    require(len(songs)==40 and {r["title"] for r in rows if r["collection"]=="开发"}==
            {"安静","搁浅","茜"}, "开发曲目划分有变")
    lines = ["# 升 5 半音模型复测", "",
        "[打开盲听](http://127.0.0.1:17862/compare) · [逐曲参数与校验值](实测.json)", "",
        "43 首沿用已有选段，每首四版各 16 秒。模型直接升 5 半音，伴奏同步升 5，人声后移调为零。"
        "各模型使用自己的索引，原版检索，索引率 52%，混响 8%。比较的是实际使用的模型和索引组合。", "",
        f"172 条均为 44.1 kHz、24 位立体声。同一首歌四版的最大响度差为 "
        f"{max(r['checks']['spread_lu'] for r in rows):.7f} LU，最高真峰值 "
        f"{max(r['checks']['peak_dbtp'] for r in rows):.2f} dBTP。", "",
        "## 干声音准", "",
        "Praat 对照原唱升 5 半音后的目标频率。误差不超过 50 音分计为命中，漏检计未命中。"
        "按曲等权平均，目标 C5 及以上的统计只纳入该音区至少有 0.5 秒的曲目。"
        "《安静》《搁浅》《茜》参与开发选轮，单列这三首以外的 40 首。", "",
        "| 范围 | 音区 | 曲数 | " + " | ".join(LABELS.values()) + " | 独唱增补减纯净微调（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, group in [("对照曲", songs), ("含开发曲", rows)]:
        scores = summarize(group,keys=KEYS,pairs=(("增补","solo","pure20"),))
        for scope,title in SCOPES.items():
            s = scores[scope]
            if not s["n"]:
                continue
            delta = s["pairs"]["solo","pure20"]
            ci = delta["ci"]
            interval = f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else ""
            lines.append(f"| {label} | {title} | {s['n']} | " +
                         " | ".join(f"{s['means'][k]:.2f}%" for k in KEYS) +
                         f" | {delta['mean']:+.2f}{interval} |")
    lines += ["", "方括号是按整首歌配对重采样 10,000 次的 95% 区间。"
              "这些数据只反映选段的音准，无法评判相似度、咬字或听感。", "",
              "## 曲目与原曲起点", "", "| 曲目 | 歌手 | 起点 | 分组 |", "|---|---|---:|---|"]
    for r in rows:
        minute, second = divmod(r["start"],60)
        lines.append(f"| {r['title']} | {r['artist']} | {minute:02.0f}:{second:02.0f} | {r['collection']} |")
    return "\n".join(lines)+"\n"


def run(audit=False):
    torch.set_num_threads(4)
    os.environ.setdefault("RVC_THERMAL_GUARD","1")
    paths,ids = bundle()
    session = None if audit else m.Session(bundle=(paths,ids))
    playlist = list(catalog())
    require(len(playlist)==len({r["title"] for r in playlist})==len({r["source"] for r in playlist})==43,
            "曲库重复或缺少曲目")
    records=[]
    for i,row in enumerate(playlist,1):
        item = render(session,row,ids,audit)
        records.append(item)
        print(i, row["title"], "OK", flush=True)
    if audit:
        require(read(WORK/"实测.json")==records, "总表未同步")
    else:
        atomic(WORK/"实测.json",records)
    (WORK/"验收.md").write_text(report(records),"utf8")
    print(len(records),"首",4*len(records),"条",flush=True)


if __name__=="__main__":
    import msvcrt
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit",action="store_true")
    opts = parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(opts.audit)
