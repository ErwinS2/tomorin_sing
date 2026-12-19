"""Print dry vocal, reverb return and backing at a common level for a DAW."""
from pathlib import Path
from contextlib import ExitStack
import json
import math
import os
import tempfile
import numpy as np
import soundfile as sf
from assets import digest

TRACKS = ("01 伴奏.wav","02 AI 主唱.wav","03 混响返回.wav")


def mix_notes(compressed: bool) -> str:
    hint=("本版的 02 主唱已经轻压缩。请先旁路额外的压缩器。若想从头调，在网页中关闭人声轻压缩后重新生成。"
          if compressed else
          "先只在 02 上试 Fruity Limiter 的 COMP 模式。起点可用 2∶1，起音 20 ms，释放 120 ms，逐步降低阈值，强字压低约 2 至 3 dB 即可。")
    return (
        "在 FL Studio 空白工程中，把三条 WAV 放在不同的播放列表轨道，全部从第一拍同时开始。"
        "保持原速度和原音高，分别路由到不同的 Mixer 插入轨。无需再次升调。\n\n"
        "关闭母线默认限幅，三轨推子均为 0 dB 时会还原比试听成品低约 5 dB 的混音。"
        "02 是独立主唱，03 只有原混响。若自建混响发送，请静音 03。\n\n"
        +hint+"旁路比较时补偿响度。齿音和换气变重就减小压缩量。另存工程和修改后的 WAV，保留原轨。")


def export_mix(folder: Path) -> Path:
    """Keep existing edited files intact and only reuse a verified export."""
    meta=folder/"处理记录.json"
    if folder.is_symlink() or folder.is_junction() or meta.is_symlink():
        raise ValueError("无效的翻唱目录")
    info=json.loads(meta.read_text("utf8"))
    inputs=[folder/x for x in (("07_混音用伴奏.wav" if info["lead_only"] or
        info["backing_semitones"] or info.get("mix_mode","classic") != "classic" else "02_原伴奏.wav"),"05_AI干声.wav","06_AI人声混音轨.wav")]
    if not all(p.is_file() and not p.is_symlink() for p in inputs):
        raise ValueError("需要完整的原始分轨，请先生成一次翻唱。")
    origin=[digest(p) for p in (meta,*inputs)]
    for i in range(1,101):
        dest=folder/("FL Studio" if i==1 else "FL Studio "+str(i))
        if not dest.exists() and not dest.is_symlink():break
        if dest.is_symlink() or dest.is_junction() or not dest.is_dir():continue
        try:
            manifest=dest/"分轨.json"
            if manifest.is_symlink():continue
            snap=json.loads(manifest.read_text("utf8"))
            if snap["source"]==origin and all((dest/key).is_file() and not (dest/key).is_symlink()
                    and digest(dest/key)==snap["tracks"][key] for key in TRACKS):
                return dest
        except (ValueError,OSError,TypeError,KeyError):
            pass
    else:raise ValueError("同名导出过多")
    trim=float(info["mix_gain_db"])-5.0
    gain=np.float32(10**(trim/20))
    vg=np.float32(10**(float(info["vocal_gain_db"])/20))
    if not all(math.isfinite(x) for x in (gain,vg)):raise ValueError("混音增益无效")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root=Path(tmp)/"mix"
        root.mkdir()
        with ExitStack() as stack:
            sources=[stack.enter_context(sf.SoundFile(p)) for p in inputs]
            n=info["samples_per_channel"]
            if n<1 or any(x.frames!=n or x.samplerate!=44100 for x in sources) or (
                sources[0].channels!=2 or sources[1].channels not in (1,2) or sources[2].channels!=2):
                raise ValueError("分轨格式、时间轴或声道不匹配")
            out=[stack.enter_context(sf.SoundFile(root/name,"w",44100,2,subtype="FLOAT")) for name in TRACKS]
            for offset in range(0,n,65536):
                back,dry,wet=[x.read(min(65536,n-offset),always_2d=True,dtype="float32") for x in sources]
                if dry.shape[1]==1:dry=np.repeat(dry,2,axis=1)
                direct=dry*vg
                for f,block in zip(out,(back,direct,wet-direct)):
                    block=block*gain
                    if not np.isfinite(block).all():raise ValueError("分轨数值异常")
                    f.write(block)
        data={"source":origin,"tracks":{key:digest(root/key) for key in TRACKS},
              "frames":n,"hz":44100,"relative_to_master_db":-5.0}
        (root/"分轨.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),"utf8")
        (root/"混音说明.txt").write_text(mix_notes(info.get("compress",False)), "utf-8-sig")
        if dest.exists():raise ValueError("导出目录已存在")
        os.rename(root,dest)
    return dest
