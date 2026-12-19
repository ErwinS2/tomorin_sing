"""Add E vocals to the immutable phase 4 trial. Match its stems, mix and levels."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from assets import ROOT, digest, local_voice, stage06_preset
from cover import audio, stage06_infer, onset_guard
from cover.guide_auto import enhance
from cover.mix_compressor import compress_vocal
from cover.voice_body import lift_voice
from training import mandarin, phase4_render as previous, thermal
from training.body_inputs import SR, LENGTH, read, record
from training.body_render import CORE, PROFILE, STEP, RATE
from training.sep_render import load_wav
from training.stage06_listen import BASE, SITE, SONGS
from training.verify_ballads import require

PARTS = ("E_dry", "E_mix", "E_room")
CODE = ["training/stage06_render.py", "cover/stage06_infer.py", "cover/articulated_infer.py"]


def dependencies():
    _, old_index, _, _, old_settings = previous.check_models()
    preset = stage06_preset()
    model, index = local_voice("stage06")
    require(old_index.samefile(index) and preset["index"] == old_settings["index"],
            "E 与 D 需要同一份索引")
    stamps = {k: digest(ROOT/k) for k in CODE}
    return model, index, old_settings, dict(stage=preset, code=stamps, baseline=old_settings)


def render(signals, session, loaded, archive):
    guide = signals["dry"]
    x, pitch, cuts, plan = session.analyze(guide, STEP)
    stats = {}
    reference = enhance(guide.copy(), pitch, report=stats)
    if not np.array_equal(reference, guide):
        x, pitch, cuts, plan = session.analyze(reference, STEP)
    require(plan["rvc_semitones"] == plan["backing_semitones"] == archive["pitch"] == STEP
            and not plan["vocal_post_semitones"] and list(cuts) == archive["cuts"],
            "移调或分块与历史归档不同")
    cfg = dict(plan, **PROFILE)
    y = stage06_infer.synthesize(x, pitch, cuts, cfg, "cuda", RATE, reference,
                                 lambda *_: thermal.pause_if_hot(), loaded=loaded)
    found = onset_guard.process(y, reference, pitch)[1]
    band = audio.shift_stereo(signals["song"] - signals["lead"], STEP)
    dry = compress_vocal(lift_voice(y, pitch, enabled=True))
    wet = audio.room(dry, previous.old.ROOM)
    waves = dict(E_dry=np.column_stack((dry[CORE], dry[CORE])),
                 E_mix=(band+wet)[CORE].copy(), E_room=(wet-dry[:, None])[CORE].copy())
    ramp = np.sin(np.linspace(0, np.pi/2, round(.075*SR)))[:, None]**2
    for wave in waves.values():
        wave[:len(ramp)] *= ramp
        wave[-len(ramp):] *= ramp[::-1]
    gains = {k: archive["target_lufs"] - audio.loudness(waves[k]) for k in PARTS[:2]}
    gains["E_room"] = gains["E_mix"]
    for name, wave in waves.items():
        wave *= np.float32(audio.gain(gains[name]))
        require(np.isfinite(wave).all() and audio.true_peak(wave) < -1., "E 峰值超限")
    review = previous.markers(archive["plans"], dict(E=found), reference)
    return waves, dict(plans=dict(E=cfg), cuts=cuts, gain_db=gains, detected=dict(E=found),
                       guide_stats=stats, review=review)


def verify(i, folder, gains, archive):
    files, waves = {}, {}
    for name in PARTS:
        path = folder / (name+".wav")
        x = waves[name] = load_wav(path, LENGTH*SR, "PCM_24")
        levels, peak = audio.loudness(x), float(audio.true_peak(x))
        require(peak <= -1. and np.isfinite(levels), "E 导出电平或峰值异常")
        files[name] = dict(sha256=digest(path), lufs=levels, dbtp=peak)
    for name in ("D_dry", "D_mix", "D_room"):
        path = previous.SITE / "audio" / str(i) / (name+".wav")
        require(digest(path) == archive["checks"]["files"][name]["sha256"], "旧 D 轨发生变化")
        waves[name] = load_wav(path, LENGTH*SR, "PCM_24")
    def accompaniment(k, g):
        require(g[k+"_mix"] == g[k+"_room"], "混响增益不匹配")
        return ((waves[k+"_mix"].astype("d")-waves[k+"_room"])/audio.gain(g[k+"_mix"])
                - waves[k+"_dry"]/audio.gain(g[k+"_dry"]))
    err = float(np.max(abs(accompaniment("D", archive["gain_db"]) - accompaniment("E", gains))))
    combined = {**archive["checks"]["files"], **files}
    loud = [v["lufs"] for k,v in combined.items() if not k.endswith("_room")]
    spread = max(loud) - min(loud)
    require(spread < .025 and max(abs(v-archive["target_lufs"]) for v in loud) < .025,
            "历史和 E 未等响")
    require(err < 1e-5 and len({v["sha256"] for v in combined.values()}) == 16,
            "伴奏不一致或出现重复音轨")
    return dict(files=files, spread_lu=spread, peak_dbtp=max(v["dbtp"] for v in files.values()),
                backing_max_abs_error=err)


def run(songs=SONGS, audit=False):
    model, index, baseline, settings = dependencies()
    os.environ["RVC_THERMAL_GUARD"] = "1"
    torch.set_num_threads(3)
    session, loaded = None, None
    for i in songs:
        archive = read(previous.BASE/"work"/str(i)/"metrics.json")
        meta, signals = previous.inputs.load(i)
        require(archive["settings"] == baseline and all(archive[k] == v for k,v in meta.items()),
                "旧版设置或分轨已变化")
        work = BASE / "work" / str(i)
        out = SITE / "audio" / str(i)
        path = work/"metrics.json"
        if audit or path.is_file():
            row = read(path)
            require(row["settings"] == settings and all(row[k] == v for k,v in meta.items())
                    and row["pitch"] == STEP and row["target_lufs"] == archive["target_lufs"]
                    and row["cuts"] == archive["cuts"], "E 对照输入、分块或设置变化")
            require(row["checks"] == verify(i, out, row["gain_db"], archive), "归档音轨变化")
        else:
            thermal.pause_if_hot(block=True)
            if loaded is None:
                session = mandarin.Session(bundle=({}, {}))
                loaded = stage06_infer.bundle(model, index, "cuda")
            waves, details = render(signals, session, loaded, archive)
            work.mkdir(parents=True, exist_ok=True)
            out.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=work) as tmp:
                stage = Path(tmp)
                for k,wave in waves.items():
                    audio.save(stage/(k+".wav"), wave, final=True)
                checks = verify(i, stage, details["gain_db"], archive)
                row = dict(meta, settings=settings, pitch=STEP, target_lufs=archive["target_lufs"],
                           **details, checks=checks)
                for p in stage.glob("*.wav"):
                    p.replace(out/p.name)
            record(path, **row)
        print(i, meta["title"], "复核通过", row["checks"]["spread_lu"],
              "音高跳点修复数", len(row["plans"]["E"]["f0_repair"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--songs", type=int, nargs="+", choices=SONGS, default=SONGS)
    args = parser.parse_args()
    run(args.songs, args.audit)
