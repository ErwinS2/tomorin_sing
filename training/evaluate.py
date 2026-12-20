"""Measure a held-out vocal against its converted version, independently of the mix."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from assets import ROOT, digest
from cover import audio, voice
from cover.pitch import note_metrics
from training import thermal
from training.gpu_slot import gpu_task
from training.tone import estimate


@gpu_task
def evaluate(source, model, index, device, rate):
    def check(*_):
        if str(device).startswith("cuda"):
            thermal.pause_if_hot(block=True)

    stem = audio.decode(source, 0, None)
    check()
    x, f0, bounds, plan = voice.analyze(stem, device, 0)
    voice.clean()
    result = voice.convert(x, f0, bounds, plan, device, rate, len(stem), check, model, index)
    voice.clean()
    dry = audio.ride_voice(stem, result)
    _, converted, _, _ = voice.analyze(np.column_stack([dry, dry]), device, 0)
    env = audio.rms10(x, 16000)
    return {
        "input": source.name, "source_sha256": digest(source), "model_sha256": digest(model),
        "index_sha256": digest(index), "index_rate": rate, "device": device,
        "duration": round(len(stem)/audio.SR, 3),
        "envelope": estimate(stem.mean(axis=1), dry, f0),
        "high_notes": note_metrics(f0, converted, env, 0),
        "all_notes": note_metrics(f0, converted, env, 0, threshold=55),
    }


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/".cache"/"numba"))
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="用未参与训练的独立人声做原调回唱测试")
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--rate", type=float, default=.52)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not 0 <= args.rate <= 1:
        parser.error("索引率应在 0 到 1 之间")
    record = evaluate(args.source, args.model, args.index or args.model.with_name("voice.index"),
                      args.device, args.rate)
    data = json.dumps(record, indent=2, ensure_ascii=False)
    if args.report:
        with args.report.open("x", encoding="utf8") as output:
            output.write(data + "\n")
    print(data)
