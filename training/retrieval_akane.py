"""Frozen, original-key Japanese development excerpt for retrieval comparisons."""
from __future__ import annotations

from assets import ROOT, digest
from cover import audio
from training.choose_mandarin import LENGTH, WINDOW, read
from training.rounds import HOLDOUT_BV, HOLDOUT_SHA

# Selected using the original guide alone, before rendering any of the four arms.
START = 119
GUIDE_SHA = "2dfc50086bddea0ee368e556171ab928c52aa6cd63fe059b1623f749fbab74a0"


def inputs():
    """Return the previous validation stem and the exact mixture-minus-stem backing."""
    materials = ROOT / "训练素材"
    source = materials / "候选" / (HOLDOUT_BV + ".m4a")
    vocal = materials / "分离" / "茜-双模型.wav"
    if digest(source) != HOLDOUT_SHA or digest(vocal) != GUIDE_SHA:
        raise ValueError("《茜》的原曲或验证人声与历史版本不符")
    for run in ("精训", "纯净微调"):
        plan = read(ROOT / "训练记录" / run / "特征" / "plan.json")
        if any(row.get("bvid") == HOLDOUT_BV or row["sha256"] in (HOLDOUT_SHA, GUIDE_SHA)
               or "茜" in row["title"] for row in plan):
            raise ValueError(f"《茜》出现在{run}训练清单中")
    start = START - (WINDOW - LENGTH) // 2
    # Discard the first second after seeking AAC to avoid decoder overlap transients.
    mixture = audio.decode(source, start - 1, WINDOW + 1)[audio.SR:]
    guide = audio.decode(vocal, start, WINDOW)
    if mixture.shape != guide.shape or guide.shape != (WINDOW * audio.SR, 2):
        raise ValueError("《茜》的原曲与导唱窗口不完整")
    return "羊宫妃那", "茜", START, HOLDOUT_SHA, guide, mixture - guide
