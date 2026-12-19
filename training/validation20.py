"""Frozen development excerpts. Do not select on the 20 new slow songs."""
from assets import ROOT, digest
from training.thermal import pause_if_hot

EXCERPTS = {"安静": 294, "搁浅": 202}


def inspect(model, index):
    from training.mandarin import Session, MARGIN, WINDOW
    from cover import audio, voice
    session = Session(bundle=({"candidate":(model,index)},{}))
    report = []
    for song, time in EXCERPTS.items():
        stem = ROOT/"输出"/f"{song} 精训20轮 升5"/"01_原人声.wav"
        guide = audio.decode(stem,time-MARGIN,WINDOW)
        for shift in (5,12):
            pause_if_hot()
            result = session.convert(guide,guide*0,shift,keys=["candidate"])
            if result is None:
                raise ValueError(f"验证曲 {song} 的导唱人声不足")
            _, scores, _ = result
            report.append(dict(song=song,start=time,shift=shift,sha256=digest(stem),
                               **scores["candidate"]))
    del session
    voice.clean()
    return report


def selection(report):
    """Equal votes for the reference and two songs in two keys. Coarse ties go earlier."""
    rows = report["development"]
    if [(x["song"],x["start"],x["shift"]) for x in rows] != [
            (s,t,k) for s,t in EXCERPTS.items() for k in (5,12)]:
        raise ValueError("固定开发集不完整")
    pitches = [report["high_notes"]["within_50_cents_pct"]]+[
        r["all"]["within_50_cents_pct"] for r in rows]
    # Avoid a tiny advantage on one song deciding the whole ranking.
    avg = sum(pitches)/len(pitches)
    return (round(avg,1), -report["epoch"])
