"""Render a matched 2x2 comparison on one verified continuous-pitch voice."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from assets import architecture_preset, digest, local_voice
from cover import audio, fullness, voice
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin as m, thermal
from training.body_inputs import BASE, WORK, SR, LENGTH, MARGIN, WINDOW, TITLES, pcm, read, record, source
from training.body_listen import FILES, LABELS, ROOM
from training.paired_check import praat
from training.sep_render import load_wav
from training.verify_ballads import require

PRESET, STEP, RATE = "archPitch", 5, .52
CORE = slice(MARGIN * SR, (MARGIN + LENGTH) * SR)
MATCHED = [k for k in FILES if not k.endswith("_room")]
PROFILE = dict(noise_scale=.66666, phrasing=False, synthesis_seed=2026)


def render(inputs, session, loaded):
    track = inputs["dry"]
    x, pitch, cuts, plan = session.analyze(track, STEP)
    stats = {}
    guide = enhance(track.copy(), pitch, report=stats)
    if not np.array_equal(guide, track):
        x, pitch, cuts, plan = session.analyze(guide, STEP)
    require(plan["rvc_semitones"] == plan["backing_semitones"] == STEP
            and not plan["vocal_post_semitones"], "音高计划不符")
    base = audio.shift_stereo(inputs["song"]-inputs["lead"], STEP)
    waves = dict(orig=inputs["song"][CORE].copy())
    factors, features = {}, {}
    for keys, convert in (("AB", voice.convert), ("CD", fullness.convert_source)):
        thermal.pause_if_hot(block=True)
        cfg = dict(plan, **PROFILE)
        out = convert(x, pitch, cuts, cfg, "cuda", RATE, len(track), lambda *_: None,
                      loaded=loaded, feature_cache=features)
        require(cfg.get("conditioning") == "pitch", "实际清浊模型不符")
        shaped = audio.ride_voice(guide, out)
        for k in keys:
            desc = cfg.copy()
            y = fullness.reshape_dynamics(shaped,pitch,desc) if k in "BD" else shaped.copy()
            dry = compress_vocal(lift_voice(y, pitch, enabled=True))
            wet = audio.room(dry, ROOM/100)
            waves[k+"_dry"] = np.column_stack((dry[CORE], dry[CORE]))
            waves[k+"_mix"] = (base + wet)[CORE].copy()
            waves[k+"_room"] = (wet - dry[:,None])[CORE].copy()
            factors[k] = {key:desc[key] for key in ("source_control","vowel_dynamics") if key in desc}
        print(keys, "已生成", flush=True)
    return waves, dict(plan=plan, guide_stats=stats, cuts=cuts, factors=factors)


def analyze(guide, waves):
    # Group all candidates by the same *input* levels, never by their own output.
    src = audio.resample(guide[CORE].mean(axis=1), SR, 16000)
    f0, rms = praat(src), audio.rms10(src,16000)
    active = (f0>75) & (rms>.05*np.percentile(rms,97))
    require(active.sum() >= 100, "清浊评测有效参考不足")
    low, high = np.percentile(rms[active],[25,75])
    quiet, strong = active & (rms<=low), active & (rms>=high)
    rows, db = {}, {}
    for key in LABELS:
        x = waves[key+"_dry"][:,0]
        hz = praat(audio.resample(x, SR, 16000))
        cents = 1200*np.log2(np.maximum(hz[active],1)/f0[active])-STEP*100
        db[key] = 20*np.log10(audio.rms10(x)+1e-8)
        rows[key] = dict(
            within_50_cents_pct=round(100*float(np.mean(np.abs(cents)<=50)),3),
            undetected_s=int(np.sum(hz[active] < 75))/100,
            quiet_median_db=float(np.median(db[key][quiet])),
            strong_median_db=float(np.median(db[key][strong])))
    # Flag 400 ms voiced windows with the largest absolute A-D level changes.
    size = 40
    count = np.convolve(active, np.ones(size), "valid")
    delta = np.convolve((db["D"]-db["A"])*active, np.ones(size), "valid")/np.maximum(count,1)
    score = np.where(count>=32,abs(delta),-1)
    spots = []
    for _ in range(3):
        i = int(np.argmax(score))
        if score[i]<0:
            break
        spots.append(dict(offset_s=i/100,duration_s=size/100,change_db=round(float(delta[i]),2)))
        score[max(0,i-150):i+151] = -1
    return dict(reference_voiced_s=int(active.sum())/100, analysis=rows, review=spots)


def match(waves):
    ramp = np.sin(np.linspace(0,np.pi/2,round(.075*SR)))[:,None]**2
    for x in waves.values():
        x[:len(ramp)] *= ramp
        x[-len(ramp):] *= ramp[::-1]
    gains = {k:-16-audio.loudness(waves[k]) for k in MATCHED}
    for k in LABELS:
        gains[k+"_room"] = gains[k+"_mix"]
    for k,x in waves.items():
        x *= np.float32(audio.gain(gains[k]))
    trim = min(0.,-1.2-max(float(audio.true_peak(x)) for x in waves.values()))
    for x in waves.values():
        x *= np.float32(audio.gain(trim))
    return -16+trim, {k:g+trim for k,g in gains.items()}


def verify(out,target,gains):
    files, waves = {}, {}
    for name in FILES:
        p = out/(name+".wav")
        x = waves[name] = load_wav(p,LENGTH*SR,"PCM_24")
        level, peak = audio.loudness(x), float(audio.true_peak(x))
        require(peak<=-1 and np.isfinite(level),f"{name} 电平异常")
        if name in MATCHED:
            require(abs(level-target)<.025,f"{name} 响度不匹配")
        files[name] = dict(sha256=digest(p),lufs=level,dbtp=peak)
    errors = []
    for k in LABELS:
        mix, wet, dry = (k+"_"+t for t in ("mix","room","dry"))
        require(gains[wet]==gains[mix], "混响增益不一致")
        band = (waves[mix].astype("d")-waves[wet])/audio.gain(gains[mix])-waves[dry]/audio.gain(gains[dry])
        if k=="A":
            ref = band
        errors.append(float(np.max(abs(band-ref))))
    levels = [files[name]["lufs"] for name in MATCHED]
    spread = max(levels)-min(levels)
    require(max(errors)<1e-5 and spread<.025, "伴奏重建差或响度极差超限")
    require(len(set(v["sha256"] for v in files.values()))==len(FILES), "音轨重复")
    return dict(files=files,spread_lu=spread,peak_dbtp=max(v["dbtp"] for v in files.values()),
                backing_max_abs_error=max(errors))


def run(songs,audit):
    model,index = local_voice(PRESET)
    settings = dict(preset=PRESET, architecture=architecture_preset(PRESET), profile=PROFILE,
                    step=STEP, rate=RATE, room=ROOM/100, model=digest(model), index=digest(index),
                    dynamics_profile=digest(fullness.PROFILE), auto_guide=True, lift=True, compress=True)
    if not audit:
        torch.set_num_threads(4)
        os.environ["RVC_THERMAL_GUARD"]="1"
        session = m.Session(bundle=({PRESET:(model,index)}, {PRESET:settings}))
        loaded = voice.load_voice(model,index,"cuda",RATE)
    for i in songs:
        work = WORK/str(i)
        out = BASE/"site"/"audio"/str(i)
        original,_ = source(i)
        meta = read(work/"input.json")
        require(meta["margin"]==MARGIN and all(meta[k]==original[k] for k in
                ("artist","title","start","duration","source")), "选段变更")
        row = dict(meta, settings=settings)
        inputs = {k:load_wav(work/(k+".wav"),WINDOW*SR,"FLOAT") for k in ("song","lead","dry")}
        require({k:pcm(x) for k,x in inputs.items()}==meta["stems"],"分离源文件变更")
        receipt = work/"metrics.json"
        print(TITLES[i], flush=True)
        if audit:
            saved = read(receipt)
            require(all(saved[k]==v for k,v in row.items()),"素材或参数变化")
            checks = verify(out,saved["target_lufs"],saved["gain_db"])
            require(checks==saved["checks"],"试听文件变化")
        else:
            waves,details = render(inputs,session,loaded)
            target,gains = match(waves)
            row.update(**details, **analyze(inputs["dry"],waves), target_lufs=target, gain_db=gains)
            out.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(dir=work) as tmp:
                stage = Path(tmp)
                for name,x in waves.items():
                    audio.save(stage/(name+".wav"),x,final=True)
                row["checks"] = checks = verify(stage,target,gains)
                for path in stage.glob("*.wav"):
                    path.replace(out/path.name)
            record(receipt,**row)
        print(f"13 轨通过，响度极差 {checks['spread_lu']:.6f} LU，真峰值 {checks['peak_dbtp']:.3f} dBTP")
    require(architecture_preset(PRESET)==settings["architecture"],"模型已变化")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--songs", type=int, choices=range(4), nargs="+", default=range(4))
    ap.add_argument("--audit",action="store_true")
    args = ap.parse_args()
    run(args.songs,args.audit)
