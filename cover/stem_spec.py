"""Lightweight identity for the studio and the inference process."""
from assets import BS, MEL, KARA, ASSETS
import json
import hashlib

# Pinned configs in assets.py. Verify against the actual model on first use.
SIZES = {BS: 352800, MEL: 485100, KARA: 352800}
OVERLAP = 4


def recipe(names=(BS, MEL)):
    ids = ["grid-v1", 44100, OVERLAP, "float32"]
    for name in names:
        config = name + ("_config.yaml" if name == KARA else ".yaml")
        ids.extend([SIZES[name], ASSETS[name+".ckpt"][1], ASSETS[config][1]])
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:20]
