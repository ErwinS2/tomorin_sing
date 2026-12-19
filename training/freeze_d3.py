"""Freeze the accepted D + 3 listening reference once. Verification uses only stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve()
STANDALONE = HERE.name == "校验.py"
DEST = HERE.parent if STANDALONE else HERE.parents[1] / "训练记录/D3基准"
SUMS = "SHA256SUMS"
TITLES = ("可惜没如果", "说好的幸福呢", "安静", "搁浅")
CODE = """assets.py requirements.txt
cover/audio.py cover/voice.py cover/pitch.py cover/silk.py cover/harmonic.py cover/silk_ab.py
cover/conditioner.py cover/conditions.py cover/guide_auto.py cover/voice_body.py cover/mix_compressor.py
vendor/rvc/attentions.py vendor/rvc/commons.py vendor/rvc/models.py vendor/rvc/modules.py
vendor/rvc/rmvpe.py vendor/rvc/transforms.py vendor/rvc/LICENSE
training/silk_ab_render.py training/body_render.py training/body_inputs.py training/mandarin.py""".split()
# This is a fixed historical reference. A later accepted D or a new vote must
# never silently replace it, even when all live receipts have been regenerated.
CODE_SHA = "bbb5fb574d3b559a5bd2283382d1eb1ab722fb2025fce38c3b64ffc8df200e63"
AUDIT_SHA = "f44d89c7593ce0fc9f8d8ed5257594c77c813b55d3679a0e1764ad02f0a42ef6"
ACCEPT_SHA = "dafa854560bee68d50b78ad60a2eddb17e9efb8da9c26c879a823a7b6c548fa2"
BASE_MODELS = ("hubert_base/config.json", "hubert_base/pytorch_model.bin", "rmvpe.pt")
RECORDS = ("训练配置.json", "训练完成.json", "权重验收.json")
TRACKS = {"C_dry": "干声", "C_mix": "混音"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf8"))


def track(i, key):
    return f"试听/{i+1:02d}_{TITLES[i]}/{TRACKS[key]}.wav"


def identity(files):
    """Bind both source and copy to the acceptance chain and the original C receipts."""
    code = "".join(sha(files["推理/" + k]) for k in CODE)
    require(hashlib.sha256(code.encode()).hexdigest() == CODE_SHA, "推理实现或流程版本不符")
    accepted = files["记录/权重验收.json"]
    require(sha(accepted) == ACCEPT_SHA, "D 版权重验收记录有变")
    done = files["记录/训练完成.json"]
    require(sha(done) == read(accepted)["done_sha"], "D 版训练记录有变")
    model = read(done)
    require(sha(files["记录/训练配置.json"]) == model["config_sha"], "训练配置不符")
    require(sha(files["模型/voice.pth"]) == model["weights"], "D 版权重有变")
    require(sha(files["模型/voice.index"]) == model["index"], "检索索引有变")
    audit = files["记录/长音复核.json"]
    require(sha(audit) == AUDIT_SHA, "长音复核记录有变")
    songs = []
    for i, row in enumerate(read(audit)["songs"]):
        metrics = files[f"记录/{i}_metrics.json"]
        require(sha(metrics) == row["metrics_sha256"], "试听记录有变")
        data = read(metrics)
        cfg = data["settings"]
        require(data["title"] == row["title"] == TITLES[i] and data["start"] == row["start"]
                and data["duration"] == 16 and data["margin"] == 4, "试听选段不符")
        require(cfg["silk"]["weights"] == model["weights"] and cfg["silk"]["index"] == model["index"]
                and cfg["adapter"] == sha(files["推理/cover/silk_ab.py"])
                and cfg["modes"]["C"] == "gaps" and cfg["gap_db"] == 6
                and cfg["step"] == 5 and cfg["rate"] == .52 and cfg["room"] == .08, "D + 3 配置不符")
        for key in TRACKS:
            require(sha(files[track(i, key)]) == data["checks"]["files"][key]["sha256"],
                    f"{data['title']} {key} 与发布原件不符")
        songs.append(data)
    require(len(songs) == 4 and all(s["settings"] == songs[0]["settings"] for s in songs), "四曲设置不一致")
    return songs


def inventory(folder):
    files = {}
    for path in folder.rglob("*"):
        require(not path.is_symlink() and not path.is_junction(), f"基准中不允许链接 {path}")
        if path.is_file() and path != folder / SUMS:
            require(path.stat().st_nlink == 1, f"基准不是独立副本 {path}")
            files[path.relative_to(folder).as_posix()] = path
    return files


def manifest(files):
    return "".join(f"{sha(files[key])}  {key}\n" for key in sorted(files)).encode()


def check(folder):
    sums = folder / SUMS
    require(sums.is_file() and not sums.is_symlink(), "缺少完整清单，拒绝覆盖基准")
    files = inventory(folder)
    # Derive relative paths from the directory, never open paths supplied in a manifest.
    require(manifest(files) == sums.read_bytes(), "SHA256 清单不符，文件有增删或改动")
    require({"校验.py", "说明.md", "推理配置.json"} <= files.keys(), "独立校验或使用说明缺失")
    songs = identity(files)
    config = read(files["推理配置.json"])
    require(config["recipe"] == recipe(songs) and set(config["dependencies"]["models"]) == set(BASE_MODELS),
            "基准配置与四曲记录不符")
    print(f"D + 3 校验通过，{len(files)} 个文件，4 首歌共 8 轨\n{folder}\n清单 SHA256 {sha(sums)}")
    return sha(sums)


def recipe(songs):
    entries = []
    for i, song in enumerate(songs):
        item = {k: song[k] for k in ("title", "artist", "start", "duration", "margin", "source",
                                      "stems", "chain", "cuts", "plan", "guide_stats", "target_lufs")}
        item["tracks"] = {k: dict(path=track(i, k), gain_db=song["gain_db"][k],
                                  **song["checks"]["files"][k]) for k in TRACKS}
        entries.append(item)
    return dict(voice="silk", decoder="joint", arm="C", variant="gaps", latent_reduction=False,
                sample_rate=44100, channels=2, subtype="PCM_24", settings=songs[0]["settings"], songs=entries)


def dependencies():
    from importlib.metadata import version
    from assets import verified
    packages = "torch torchaudio numpy scipy librosa soundfile soxr faiss-cpu transformers pyloudnorm praat-parselmouth"
    ffmpeg = shutil.which("ffmpeg")
    require(ffmpeg, "未找到 FFmpeg")
    return dict(python=sys.version.split()[0], packages={k: version(k) for k in packages.split()},
                ffmpeg_sha256=sha(Path(ffmpeg)), models={k: sha(verified(k)) for k in BASE_MODELS})


def collect():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["RVC_THERMAL_GUARD"] = "0"
    from assets import ROOT, silk_preset
    from training import silk_ab_render as render
    model, index, settings = render.models()
    require(settings["silk"] == silk_preset(), "D 版模型验收不符")
    files = {"模型/voice.pth": model, "模型/voice.index": index, "校验.py": HERE,
             "记录/长音复核.json": render.BASE / "长音复核.json"}
    files.update({"记录/" + k: model.parent.parent / k for k in RECORDS})
    files.update({"推理/" + k: ROOT / k for k in CODE})
    published = read(render.SITE / "manifest.json")["songs"]
    require(len(published) == len(TITLES), "试听清单曲目数不符")
    for i, title in enumerate(TITLES):
        song = published[i]
        require(song["title"] == title and song["variants"][2]["id"] == "C"
                and song["variants"][2]["name"] == "谐波间降噪", "3 号与 C 的对应关系有变")
        files[f"记录/{i}_metrics.json"] = render.BASE / "work" / str(i) / "metrics.json"
        for key in TRACKS:
            name = f"audio/{i}/{key}.wav"
            require(song["variants"][2][key[2:]] == name, "C 试听路径不符")
            files[track(i, key)] = render.SITE / name
    songs = identity(files)
    require(songs[0]["settings"] == settings, "当前推理参数与发布记录不符")
    require(all(s[key] == entry[key] for s, entry in zip(songs, published)
                for key in ("artist", "start", "duration")), "试听页选段与发布记录不符")
    # Recompute original song hashes, float PCM stem hashes and all published
    # WAV statistics via the read-only branch. Never load a network or render.
    render.run(range(4), audit=True)
    return files, dict(recipe=recipe(songs), dependencies=dependencies())


README = """# D 版 + 3 号基准

基准音色为第 4 次架构实验的 D 五项联合重训模型，20 轮、1100 步。对照页的 **3 号** 对应内部键 **C**，名称为谐波间降噪。它在 D 版上只启用 `gaps`，最多衰减 6 dB。保留原随机扰动强度。仅选 D 音色会得到原版，毛刺对照的内部键 D 则会同时打开两项降噪。

## 直接听与核验

打开 `试听` 下的曲名目录即可播放干声和混音。每首 16 秒，双声道 44.1 kHz、24 位 PCM。四首都用发布时的原始 WAV，未重新合成。使用 Python 3.12 在本目录运行 `python -I -B 校验.py --check`，只读核验整个目录。无需项目、网络、GPU、训练工作目录或第三方库。请将命令打印的清单摘要与保存时的摘要比对，额外文件也会触发校验失败。

## 如何识别同一方案

`推理配置.json` 记录了每首歌的起点和增益、原曲文件 SHA256、分轨 PCM 摘要、模型版本、外部依赖摘要与包版本。分轨摘要按连续排列的 44.1 kHz 双声道 float32 样本字节计算。每段前后各带 4 秒上下文，转换后取中央 16 秒。伴奏和主唱均升 5 个半音，检索率 52%，随机种子 2026，乐句修饰关闭。导唱自动优化、弱唱补偿和压缩开启，混响量 8%。与原试听一致，首尾 75 毫秒淡化并按各轨记录匹配响度。

如需在其他实验中加载，先在独立工作副本中使用 `推理` 下的源码。将外部 HuBERT 配置与权重、RMVPE 按摘要配齐到该副本的 `推理/models`，安装记录中的依赖和支持 rubberband、acompressor 的 FFmpeg。以 `推理` 为导入根目录，下面的函数可提供给 `cover.voice.convert` 的 `loaded` 参数，root 为副本根目录的 Path 对象。

```python
from cover import silk
from cover.silk_ab import Variant

def load_d3(root, device):
    model = root / "模型"
    hubert, net, sr, index = silk.load_voice(
        model / "voice.pth", model / "voice.index", device, .52, "joint")
    return hubert, Variant(net, "gaps"), sr, index
```

`推理/training` 保存原流程源码供核对步骤。归档不包含完整训练工程、断点、外部基础模型、原曲或分离输入。重新生成音频还需相同输入和运行环境，评测时请直接采用已保存的八条参考音轨。
"""


def freeze(folder):
    if folder.exists():
        return check(folder)
    files, config = collect()
    folder.mkdir(exist_ok=False)
    for name, src in files.items():
        dst = folder / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as source, dst.open("xb") as target:
            shutil.copyfileobj(source, target)
        require(sha(dst) == sha(src), f"复制失败 {name}")
    (folder / "说明.md").write_bytes(README.encode())
    (folder / "推理配置.json").write_bytes(json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False).encode())
    copied = inventory(folder)
    identity(copied)
    (folder / SUMS).write_bytes(manifest(copied))
    return check(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="封存 D 版 + 3 号参考，已有基准只核验")
    parser.add_argument("--check", action="store_true", help="仅核验独立副本")
    args = parser.parse_args()
    try:
        (check if STANDALONE or args.check else freeze)(DEST)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"基准核验失败，未覆盖已有基准。{exc}\n")
