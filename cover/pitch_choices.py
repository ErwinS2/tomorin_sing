"""Fixed identities shared by the studio, CLI and the instrumental audition."""
CHOICES = ("base", "e3", "r3f")
DEFAULT = "base"
LETTERS = dict(zip(CHOICES, "AEC", strict=True))
LABELS = {
    "base": "现版基准",
    "e3": "élastique e3",
    "r3f": "R3 保留包络",
}
NOTES = {
    "base": "Signalsmith 与 soxr 高精度重采样，沿用现版分声部移调。",
    "e3": "调用本机 FL Studio 的 e3 Generic 离线处理，适合比较琴槌和拨弦起音。",
    "r3f": "Rubber Band R3 保留频谱包络，适合比较琴体厚度和延音。",
}


def transpose(x, steps, key, report):
    """Shift only the instrument remainder. The caller owns drums, bass and post."""
    if key == "base":
        from cover.part_shift import warp
        report.update(engine="Signalsmith Stretch + soxr VHQ", window=8192, hop=1024)
        return warp(x, steps, 8192, 1024)
    if key == "e3":
        from cover.pitch_e3 import transpose as e3
        return e3(x, steps, report=report)
    if key == "r3f":
        from cover.pitch_r3 import transpose as r3
        return r3(x, steps, preserve=True, report=report)
    raise ValueError("未知的乐器移调版本")
