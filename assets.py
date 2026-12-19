"""Content-pinned model downloads. No network calls during inference."""
import argparse
import hashlib
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LOCAL_MODELS = {
    "local10": "首轮/模型/voice-10.pth",
    "local": "首轮/模型/voice.pth",
    "control": "扩充/对照/A.pth",
    "expanded": "扩充/对照/B.pth",
    "epoch30": "轮数对照/模型/voice-30.pth",
    "epoch40": "轮数对照/模型/voice.pth",
    "joint4": "联合/模型/voice-4.pth",
    "joint": "联合/模型/voice.pth",
    "advanced": "进阶/模型/voice.pth",
    "selected": "精训/模型/best.pth",
    "pure20": "纯净微调/模型/best.pth",
    "focus20": "纯净微调/高音取段/模型/best.pth",
    "epoch60": "精训/模型/voice.pth",
    "high": "高音增补/模型/best.pth",
    "trained163": "新训163/模型/best.pth",
    "raw163": "新训163/模型/best.pth",
    "tuned163": "新训163/模型/control.pth",
}
NEW_VOICES = ("trained163","raw163","tuned163")
ARCH_PRIORS = {"archBase":"A", "archPitch":"B", "archEnergy":"C", "archBoth":"D"}
ARCH_ADDONS = {"archLayers":"B", "archRetrieval":"C", "archSource":"D"}
ARCH_FIXED_RATE = ("archLayers", "archRetrieval")
ARCH_ONE = "架构01-音高与能量"
ARCH_TWO = "架构02-分层检索与声源"
ARCH_THREE = "架构03-多谐波与音区"
ARCH_FOUR = "架构04-去毛刺"
LOCAL_MODELS["stage06"] = "架构06-咬字与声源/独立重训/模型/voice.pth"
LOCAL_MODELS["silk"] = f"{ARCH_FOUR}/模型/voice.pth"
LOCAL_MODELS["harmonic"] = f"{ARCH_THREE}/模型/voice.pth"
LOCAL_MODELS.update({k: f"{ARCH_ONE}/{v}/voice.pth" for k,v in ARCH_PRIORS.items()})
LOCAL_MODELS.update({k: LOCAL_MODELS["tuned163"] for k in ARCH_ADDONS})
# Historical IDs above are retained for reading past manifests only.
ACTIVE_VOICES = ("harmonic", "stage06", "silk", "archPitch", "selected")
VOICE_LABELS = {
    "stage06": "E 咬字与共鸣 · 20 轮",
    "harmonic": "多谐波与音区",
    "silk": "D 五项联合重训",
    "archBase": "实验 1 · 等步数基线",
    "archPitch": "实验 1 · 连续音高与清浊",
    "archEnergy": "实验 1 · 相对能量",
    "archBoth": "实验 1 · 音高与能量",
    "archLayers": "实验 2 · HuBERT 三层融合",
    "archRetrieval": "实验 2 · 检索一致性校正",
    "archSource": "实验 2 · 周期与噪声门控",
    "trained163": "重训 163 · 增强推理",
    "raw163": "重训 163 · 标准推理",
    "tuned163": "同集微调 163",
    "classic": "经典", "e435": "E435", "local10": "自训10轮",
    "local": "自训最新", "control": "真人对照", "expanded": "扩充",
    "epoch30": "30轮", "epoch40": "40轮", "joint4": "联合4轮", "joint": "联合8轮",
    "advanced": "进阶5轮",
    "selected": "联合精训",
    "pure20": "纯净微调",
    "focus20": "高音取段实验",
    "epoch60": "联合精训 · 60轮",
    "high": "高音增补",
}
VOICE = "https://huggingface.co/TogetsuDo/tomori-rvc/resolve/38147a63386d278c60abf0e7f4c48559b1d2ec5d/"
RVC = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/"
TRAIN = {
    "pretrained_v2/f0G40k.pth": (RVC, "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb"),
    "pretrained_v2/f0D40k.pth": (RVC, "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09"),
}
UVR = "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
BS = "model_bs_roformer_ep_317_sdr_12.9755"
KARA = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956"
MEL = "vocals_mel_band_roformer"
E435_URL = ("https://huggingface.co/GanbareShamiko/Shamikos_RVC_Depot/resolve/"
            "000effcaf1e66a45afb16ba48b301a165f25f50a/TomoriTakamatsuV2E3435.zip")
E435_ZIP_SHA = "4c03c161b89625344e1b68d5e0eca0549a4215f1cde8e75b99b98fce88957000"
E435 = {
    "tomori_e435/e435.pth": ("TomoriTakamatsu_e435_s14790.pth",
        "7ae4ba307af4d11e661b83cd032cec2deed168f348cc12bbd38de9a0d7092f79"),
    "tomori_e435/e435.index": ("added_IVF2295_Flat_nprobe_1_TomoriTakamatsu_v2.index",
        "a67bc20162ef3f5f8637e59b6b3e6398b6f8bc7d8d701c2a79ea3c6b65a13cf5"),
}
ASSETS = {
    "tomori/tomori.pth": (VOICE, "7a19e21e455bc0ffc8af9219dd3aabc0cba9d4c6b9cde4e92a37b17b526ff57e"),
    "tomori/tomori.index": (VOICE, "89355ffbb3da0de5e8d236e3eba4b817efd3fc8e4880bc6c966f284ad9cdb6b7"),
    "hubert_base/config.json": (RVC, "0346950779dfb7f9316fa74ed846e2b8a22a08eedfdc5387b73f327cb1a4a7cf"),
    "hubert_base/preprocessor_config.json": (RVC, "7c1976a680fb7acc757cd36fb08eef878fa36c70b4c9d2d595df9c608bbbbf0e"),
    "hubert_base/pytorch_model.bin": (RVC, "cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5"),
    "rmvpe.pt": (RVC, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
    BS+".ckpt": (UVR, "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"),
    BS+".yaml": (UVR, "2bfdd16c656bd9519aba757cc4f8834b7ede675eb1e00ec4772d74ae1c41af7f"),
    MEL+".ckpt": (UVR, "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"),
    MEL+".yaml": (UVR, "b958b29c8f7195f0d86bee6759a33980db675c4ecaf2fcaa80fa125828e6cd38"),
    KARA+".ckpt": (UVR, "1de20d459332fe8869aeb01327a31df0032262706e1365114e852dc271779813"),
    KARA+"_config.yaml": (UVR, "b35077d94861f068097cce1a5e54633c055e7dcc2613eade4e4dc7c7c9c3f48b"),
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(name):
    path = MODELS / name
    group = TRAIN if name in TRAIN else ASSETS
    if not path.is_file() or digest(path) != group[name][1]:
        raise ValueError(f"缺少模型或校验失败 {name}，请运行 python assets.py")
    return path


def fetch(name):
    base, sha = (TRAIN if name in TRAIN else ASSETS)[name]
    if base in (UVR, VOICE):
        raise ValueError("旧音色和旧分离器已停用")
    path = MODELS / name
    download(path, base + (path.name if base == VOICE else name), sha)


def download(path, url, sha):
    import requests
    name = path.name
    if path.is_file() and digest(path) == sha:
        print("OK", name, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(6):
        try:
            offset = tmp.stat().st_size if tmp.is_file() else 0
            print("下载", name, f"({offset // 1048576} MiB)", flush=True)
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, stream=True, headers=headers, timeout=(25, 90)) as r:
                if r.status_code == 416:
                    tmp.unlink(missing_ok=True)
                r.raise_for_status()
                resume = r.status_code == 206
                if resume and not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("错误的断点续传位置")
                with tmp.open("ab" if resume else "wb") as out:
                    for buf in r.iter_content(256 * 1024):
                        out.write(buf)
            if digest(tmp) != sha:
                tmp.unlink()
                raise ValueError("SHA-256 校验失败")
            tmp.replace(path)
            print("OK", name, flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            print(name, str(exc)[:110], flush=True)
            if attempt == 5:
                raise RuntimeError(f"下载失败 {url}") from None
            time.sleep(2 + attempt)


def e435_paths(install=False):
    """The optional community singing checkpoint never downloads during rendering."""
    files = [MODELS / key for key in E435]
    missing = [path for path, (_, sha) in zip(files, E435.values())
               if not path.is_file() or digest(path) != sha]
    if not missing:
        return tuple(files)
    if not install:
        raise ValueError("E435 未安装或校验失败。请运行 python assets.py --only e435")
    archive = ROOT / ".cache" / "singing-check" / "TomoriV2.zip"
    download(archive, E435_URL, E435_ZIP_SHA)
    with zipfile.ZipFile(archive) as z:
        for path, (entry, sha) in zip(files, E435.values()):
            if path in missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                with z.open(entry) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if digest(tmp) != sha:
                    tmp.unlink()
                    raise ValueError(f"E435 文件校验失败 {path.name}")
                tmp.replace(path)
    archive.unlink()
    return tuple(files)


def local_voice(preset="local"):
    """Share the first run's index across controlled comparisons."""
    if preset not in LOCAL_MODELS:
        raise ValueError(f"未知自训音色 {preset}")
    folder = ROOT / "训练记录"
    model = folder / LOCAL_MODELS[preset]
    own_index = ("joint","advanced","selected","epoch60","high","pure20","focus20") + NEW_VOICES
    index = model.with_name("voice.index") if preset in own_index else folder / "首轮/模型/voice.index"
    if preset in ARCH_PRIORS or preset in ARCH_ADDONS or preset in ("harmonic","silk","stage06"):
        index = folder / "新训163/模型/voice.index"
    for path in (model, index):
        if not path.is_file():
            raise ValueError(f"自训音色「{VOICE_LABELS[preset]}」缺少文件 {path}")
    return model, index


def harmonic_preset():
    """Expose the new timbre only after an independent full training run and audit."""
    model,index = local_voice("harmonic")
    folder = model.parent.parent
    def read(name):
        return json.loads((folder/name).read_text("utf8"))
    try:
        done = read("训练完成.json")
        config = read("训练配置.json")
        passed = read("权重验收.json")
        if (config["parent"] is not None or config["version"] != 1 or config["clips"] != 163
                or config["generator"] != TRAIN["pretrained_v2/f0G40k.pth"][1]
                or config["discriminator"] != TRAIN["pretrained_v2/f0D40k.pth"][1]
                or done["epoch"] != config["epochs"] or done["epoch"] != 20
                or config["batch"] != 3 or done["steps"] != 1100 or done["coverage"]["draws"] != 3260
                or done["config_sha"] != digest(folder/"训练配置.json")
                or config["code"]["cover/harmonic.py"] != digest(ROOT/"cover/harmonic.py")
                or done["weights"] != digest(model) or config["index"] != done["index"]
                or done["index"] != digest(index) or passed["weights"] != done["weights"]
                or passed["done_sha"] != digest(folder/"训练完成.json") or passed["ok"] is not True):
            raise ValueError("多谐波权重、架构或索引未通过验收")
        return dict(experiment=3,conditioning="pitch",harmonic_version=1,epoch=done["epoch"],
                    steps=done["steps"],weights=done["weights"],index=done["index"])
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("多谐波重训或验收尚未完成") from exc


def silk_preset():
    """Expose the new timbre only after an independent full training run and audit."""
    model,index = local_voice("silk")
    folder = model.parent.parent
    def read(name):
        return json.loads((folder/name).read_text("utf8"))
    try:
        done = read("训练完成.json")
        config = read("训练配置.json")
        passed = read("权重验收.json")
        if (config["parent"] is not None or config["version"] != 1 or config["clips"] != 163
                or config["generator"] != TRAIN["pretrained_v2/f0G40k.pth"][1]
                or config["discriminator"] != TRAIN["pretrained_v2/f0D40k.pth"][1]
                or done["epoch"] != config["epochs"] or done["epoch"] != 20
                or config["batch"] != 3 or done["steps"] != 1100 or done["coverage"]["draws"] != 3260
                or done["config_sha"] != digest(folder/"训练配置.json")
                or config["factors"] != ["partial_deltas","periodic_noise","voicing_fades","register_smoothing","joint_dynamics"]
                or config["code"]["cover/silk.py"] != digest(ROOT/"cover/silk.py")
                or config["code"]["cover/harmonic.py"] != digest(ROOT/"cover/harmonic.py")
                or done["weights"] != digest(model) or config["index"] != done["index"]
                or done["index"] != digest(index) or passed["weights"] != done["weights"]
                or passed["done_sha"] != digest(folder/"训练完成.json") or passed["ok"] is not True):
            raise ValueError("去毛刺权重、架构或索引未通过验收")
        return dict(experiment=4,conditioning="pitch",silk_version=1,factors=config['factors'],epoch=done["epoch"],
                    steps=done["steps"],weights=done["weights"],index=done["index"])
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("去毛刺重训或验收尚未完成") from exc


def stage06_preset(checksum=digest):
    """Only audited independent E checkpoints are selectable in the studio."""
    model, index = local_voice("stage06")
    folder = model.parent.parent
    def read(name):
        return json.loads((folder/name).read_text("utf8"))
    try:
        done = read("训练完成.json")
        config = read("训练配置.json")
        passed = read("权重验收.json")
        config_sha = "450bf5e376ad84f85699cafaf91a956788f0b66f9c2867c08510f46bbe1ae368"
        if (config["parent"] is not None or config["stage06_version"] != 1 or config["clips"] != 163
                or config["generator"] != TRAIN["pretrained_v2/f0G40k.pth"][1]
                or config["discriminator"] != TRAIN["pretrained_v2/f0D40k.pth"][1]
                or done["epoch"] != config["epochs"] or done["epoch"] != 20
                or config["batch"] != 3 or done["steps"] != 1100 or done["coverage"]["draws"] != 3260
                or done["coverage"]["frames"] != done["coverage"]["covered"]
                or not (done["config_sha"] == checksum(folder/"训练配置.json") == config_sha == passed["config_sha"])
                or any(config["code"][k] != checksum(ROOT/k)
                       for k in ("cover/stage06.py","cover/articulated.py","cover/phase_source.py",
                                 "cover/performance.py","cover/silk.py","cover/harmonic.py"))
                or done["weights"] != checksum(model) or passed["weights"] != done["weights"]
                or not (done["index"] == config["index"] == passed["index"] == checksum(index))
                or passed["done_sha"] != checksum(folder/"训练完成.json")
                or passed["ok"] is not True or not passed["probe"]["repeat_exact"]):
            raise ValueError("E 版模型、架构或索引未通过验收")
        return dict(experiment=6, conditioning="pitch", stage06_version=1, factors=config["factors"],
                    epoch=done["epoch"], steps=done["steps"], weights=done["weights"], index=done["index"])
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as exc:
        raise ValueError("E 版重训或独立验收尚未完成") from exc


def architecture_preset(preset, checksum=digest):
    """Expose only completed experiments with matching baseline, index and add-ons."""
    if preset == "stage06":
        return stage06_preset(checksum)
    if preset == "harmonic":
        return harmonic_preset()
    if preset == "silk":
        return silk_preset()
    model, index = local_voice(preset)
    records = ROOT / "训练记录"
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))
    try:
        if preset in ARCH_PRIORS:
            root = records/ARCH_ONE
            cfg = read(root/"训练配置.json")
            arm = ARCH_PRIORS[preset]
            row = read(root/"训练完成.json")[arm]["result"]
            if (cfg["arms"][arm] != row["mode"] or checksum(model) != row["weights"]
                    or checksum(index) != cfg["index"] or row["steps"] != 164):
                raise ValueError("实验一权重与记录不一致")
            return {"experiment":1, "arm":arm, "conditioning":row["mode"]}
        if preset in ARCH_ADDONS:
            root = records/ARCH_TWO
            cfg = root/"轻量训练配置.json"
            refs = read(cfg)["inputs"]
            done = read(root/"轻量训练完成.json")
            if (checksum(model) != refs["source"] or checksum(index) != refs["index"]
                    or checksum(cfg) != done["config"] or checksum(root/"独立模块.pt") != done["weights"]):
                raise ValueError("实验二权重与记录不一致")
            return {"experiment":2, "arm":ARCH_ADDONS[preset], "addons_sha256":done["weights"]}
    except (OSError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("实验尚未完成或缺少配置") from exc
    raise ValueError("未知实验模型")


def published_voice(preset, checksum=digest):
    """Only expose checked, selected snapshots to the studio and command line."""
    model,index=local_voice(preset)
    if preset not in NEW_VOICES:
        raise ValueError("需要新训 163 段模型")
    try:
        cfg=json.loads((model.parent.parent/"选定.json").read_text("utf8"))
        entry=cfg["models"]["tune" if preset=="tuned163" else "fresh"]
        profile=cfg["profile"] if preset=="trained163" else cfg["base"]
        if (checksum(model)!=entry["sha256"] or checksum(index)!=cfg["index"]
                or profile["synthesis_seed"]!=2026
                or profile["phrasing"] is not (preset=="trained163")
                or profile["noise_scale"] not in ((.25,.45) if preset=="trained163" else (.66666,))):
            raise ValueError("模型、索引或推理配置与选轮记录不符")
        return int(entry["epoch"]),profile["noise_scale"]
    except (OSError,TypeError,KeyError,json.JSONDecodeError) as exc:
        raise ValueError("模型选轮尚未完成") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["voice", "train"])
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    files = [n for n,(url,_) in ASSETS.items() if url == RVC]
    if options.only == "train":
        files = list(TRAIN)
    elif options.check and not options.only and any((MODELS/n).exists() for n in TRAIN):
        files.extend(TRAIN)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(verified if options.check else fetch, files))
    if options.check and not options.only:
        if (ROOT / "训练记录/架构15/学习.json").exists():
            from voicepack import check
            check()
            print("X 与 W 音色校验通过")
        else:
            architecture_preset("archPitch")
            if (ROOT/"训练记录"/ARCH_THREE/"权重验收.json").exists():
                harmonic_preset()
                print("多谐波与音区模型校验通过")
            if (ROOT/"训练记录"/ARCH_FOUR/"权重验收.json").exists():
                silk_preset()
                print("去毛刺联合重训模型校验通过")
            model,index = local_voice("selected")
            row = json.loads((model.parent.parent/"评估-20.json").read_text("utf8"))
            if digest(model)!=row["model_sha256"] or digest(index)!=row["index_sha256"]:
                raise ValueError("联合精训第 20 轮或索引与验收记录不符")
        from cover.full_separation import available, CODE, fetch as sep
        from training.sep_post import _verified, LEAD, DRY
        if not available() or not all(sep.valid(sep.UPSTREAM/k,v) for k,v in CODE.items()):
            raise ValueError("完整分离依赖缺失，请参见 完整分离安装.md")
        if not all(sep.valid(p,sha) for _,p,sha in sep.files()):
            raise ValueError("七模型校验失败")
        for key in (LEAD, DRY):
            _verified(key)
        print("本机音色与完整分离校验通过")
    print("基础文件校验通过",len(files))
