import json
import pytest
from assets import digest
from sing import args_for
from training.selected11 import resolve


def test_archived_voices_use_ensemble_and_share_compression_flags(tmp_path):
    song=tmp_path/"source.wav"
    song.touch()
    e=args_for([str(song),"--voice","stage06"])
    assert (e.voice,e.backing_mode,e.mix_mode)==("stage06","parts","ensemble")
    assert not (e.dual_compress or e.literal_backing)
    opts=[str(song),"--voice","stage11","--dual-compress","--pitch","7","--literal-backing"]
    g=args_for(opts)
    assert (g.pitch,g.index_rate,g.mix_mode,g.fullness)==(7,.52,"ensemble","natural")
    assert g.dual_compress and g.compress and g.literal_backing
    modern=args_for([str(song),"--voice","stage11","--compress","--pitch","7"])
    assert vars(modern)==vars(g)
    for flags in (["--mix-mode","auto"],["--pitch","octave"],["--index-rate",".4"],
                  ["--phrasing"],["--pitch-motion","voiced"],["--backing-mode","smart"]):
        with pytest.raises(SystemExit):
            args_for(opts+flags)


def test_candidate_receipt(tmp_path):
    def write(name, data):
        p=tmp_path/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_text(json.dumps(data),encoding="utf8")
        return p
    with pytest.raises(ValueError):
        resolve(tmp_path)
    code={k:digest(write(k,k)) for k in ("training/train11.py","cover/stage11.py","cover/infer11.py")}
    base="训练记录/架构11/"
    m=write(base+"mixed/模型/voice-15.pth","voice")
    idx=write("训练记录/数据集10/voice.index","index")
    note=write(base+"mixed/候选15.json",dict(weights=digest(m),steps=1275,epoch=15))
    candidate=dict(group="mixed",epoch=15,steps=1275,code=code,check=dict(passed=True),
                   receipt_sha256=digest(note),sha256=digest(m),index_sha256=digest(idx))
    write(base+"选轮.json",dict(mixed=candidate))
    got,bank,meta=resolve(tmp_path)
    assert got==m and bank==idx and meta["epoch"]==15
    for path in (idx,note,m,tmp_path/"cover/infer11.py"):
        original=path.read_bytes()
        path.write_bytes(b"x")
        with pytest.raises(ValueError):
            resolve(tmp_path)
        path.write_bytes(original)
    write(base+"选轮.json",dict(mixed=dict(candidate,group="real")))
    with pytest.raises(ValueError):
        resolve(tmp_path)
