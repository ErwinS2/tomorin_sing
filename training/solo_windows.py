"""Prepare selected solo windows using the shared stem library. No training writes."""
import json
import os
import soundfile as sf
import torch
from assets import ROOT, digest
from cover import audio, full_separation
from training.longrun import atomic
from training.mandarin import yield_to_studio
from training.thermal import pause_if_hot

HOME = ROOT / "训练素材" / "真人新候选"
DEST = HOME / "分轨"
# Seconds in public audio, exclusive end. An existing isolated track needs no separation.
WINDOWS = {
    "BV1BJ4m1b7XP": [(140, 164), (53, 70)],
    "BV1tM411z7d6": [(143, 163), (51, 65)],
    "BV1yT411w79A": [(106, 124), (140, 160)],
    "BV19M411s7F9": [(27, 43)],
    "BV11v4y1A7Fi": [(190, 207)],
    "BV1BX4y1n7CB": [(176, 195)],
    "BV15g411o7iK": [(180, 196)],
}
ACOUSTIC = "BV1nA4m1P7Hn-P2"


def progress(*_):
    pause_if_hot(block=True)


def extract(name, start, end, pool=None, *, isolated=False):
    meta = json.loads((HOME / (name + ".json")).read_text("utf8"))
    src = HOME / (name + ".m4a")
    if digest(src) != meta["sha256"]:
        raise ValueError("来源校验失败 " + name)
    if not isolated and (meta["uploader"] != "MyGO_AveMujica" or "燈" not in meta["title"]):
        raise ValueError("官方演唱署名需人工复核 " + name)
    dest = DEST / f"{name}_{start:03}_{end:03}.wav"
    log = dest.with_suffix(".json")
    if log.exists() and dest.exists():
        old = json.loads(log.read_text("utf8"))
        if old["source"] == meta["sha256"] and digest(dest) == old["sha256"]:
            return
        raise ValueError("已导出分轨校验失败 " + dest.name)
    print(name, start, end, flush=True)
    if isolated:
        y = audio.decode(src, start, end-start)
        stats = {"isolated": True, "computed": 0}
    else:
        yield_to_studio()
        progress()
        _, _, _, y, stats = full_separation.extract(src, start, end-start, True, "cuda", progress,
                                                    dereverb=True)
        if stats["source"] != meta["sha256"]:
            raise ValueError("分离期间来源已变更 " + name)
    if len(y) != (end-start)*audio.SR:
        raise ValueError("分轨时长不符 " + dest.name)
    tmp = dest.with_suffix(".part.wav")
    sf.write(tmp, y, audio.SR, subtype="FLOAT")
    tmp.replace(dest)
    atomic(log, dict(source=meta["sha256"], url=meta["url"], name=name, title=meta["title"],
                     start=start, end=end, sha256=digest(dest), separation=stats))
    print(dest.name, stats["computed"], "new stages", flush=True)


if __name__ == "__main__":
    import sys
    torch.set_num_threads(3)
    os.environ.setdefault("RVC_THERMAL_GUARD", "1")
    DEST.mkdir(parents=True, exist_ok=True)
    if "--acoustic" in sys.argv:
        extract(ACOUSTIC, 0, 248, isolated=True)
    else:
        for name, regions in WINDOWS.items():
            for a, b in regions:
                extract(name, a, b)
