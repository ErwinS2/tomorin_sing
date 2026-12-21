"""Install the independently versioned DDSP 2.0 singer, encoder and neural vocoder."""

import argparse
import os
import shutil
from pathlib import Path
import tempfile
import zipfile

from assets import ROOT, MODELS, digest, download

HOME = MODELS / "ddsp-v2"
CACHE = ROOT / ".cache" / "ddsp"
SINGER = "tomorin_sing-v2.0.0-weights.zip"
VOCODER = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02"
ENCODER = "pytorch_model.bin"
SOURCES = {
    SINGER: (
        f"https://github.com/ErwinS2/tomorin_sing/releases/download/v2.0.0/{SINGER}",
        "85937aa2acb2ed92ac9e94f9faf7bfdd9f4d086cf173c9799a7e9f526f386abc",
    ),
    ENCODER: (
        "https://huggingface.co/lengyue233/content-vec-best/resolve/main/pytorch_model.bin?download=true",
        "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e",
    ),
    VOCODER + ".zip": (
        "https://github.com/openvpi/vocoders/releases/download/"
        f"pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/{VOCODER}.zip",
        "9d98ba73727f2abb75172cf8249d75182237e8472fc3b6ed09c721ae8b0e83c6",
    ),
}
# path: source archive, member name, uncompressed bytes, SHA-256
FILES = {
    "singer.pt": (
        SINGER,
        "singer.pt",
        223069723,
        "32be4b10cd5a84e166516603db2867e2aa5bd5fde53db9a117e31c31b1c3f775",
    ),
    "manifest.json": (
        SINGER,
        "manifest.json",
        281,
        "9069a837d00bc26b64d35b32f6e70a687a44964d6a5ce5982748a60ff445c825",
    ),
    ENCODER: (ENCODER, None, 378342945, SOURCES[ENCODER][1]),
    "vocoder/model.ckpt": (
        VOCODER + ".zip",
        VOCODER + "/model.ckpt",
        56663267,
        "d6dd28909d2a1a2dcf74b3e3aa0b82b48695b87979fdf41561940aeecd85c67f",
    ),
    "vocoder/config.json": (
        VOCODER + ".zip",
        VOCODER + "/config.json",
        607,
        "983bb78f45f6790e573033bfab46163743e0182d564fc5eca6938743cca6a2ea",
    ),
    "vocoder/NOTICE.txt": (
        VOCODER + ".zip",
        VOCODER + "/NOTICE.txt",
        4103,
        "fcfca845812eb462e82f4c19985fce2abc772af979226b9297287c97e9a97f65",
    ),
    "vocoder/NOTICE.zh-CN.txt": (
        VOCODER + ".zip",
        VOCODER + "/NOTICE.zh-CN.txt",
        4031,
        "8983f1ac07a0b240b9d4c970c8081007b0f932e5e223d88f8f8aef0e6570ed81",
    ),
}


def valid(path, name, checksum=True):
    _, _, size, expected = FILES[name]
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == size
        and (not checksum or digest(path) == expected)
    )


def resolve(*, checksum=True):
    """Read only. Web discovery checks sizes, the render verifies hashes before loading."""
    for name in FILES:
        if not valid(HOME / name, name, checksum):
            raise ValueError(
                f"DDSP 2.0 资源缺失或校验失败 {name}，请运行 python ddsp_pack.py --download"
            )
    return {name: HOME / name for name in FILES}


def install(offline=None):
    missing = []
    for name in FILES:
        path = HOME / name
        if path.is_symlink() or not path.resolve().is_relative_to(HOME.resolve()):
            raise ValueError(f"模型路径无效 {name}")
        if not valid(path, name):
            if os.path.lexists(path):
                raise ValueError(f"拒绝覆盖不匹配的文件，请先移走 {path}")
            missing.append(name)
    if not missing:
        return
    HOME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as work:
        for src, (url, expected) in SOURCES.items():
            needs = [name for name in missing if FILES[name][0] == src]
            if not needs:
                continue
            local = (offline or CACHE) / src
            if offline is None:
                if src == ENCODER:
                    local = HOME / ENCODER
                download(local, url, expected)
            if not local.is_file() or digest(local) != expected:
                raise ValueError(f"资源文件缺失或 SHA-256 不匹配 {src}")
            for name in needs:
                staged = Path(work) / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                _, member, size, _ = FILES[name]
                if member is None:
                    if local == HOME / name:
                        continue
                    shutil.copyfile(local, staged)
                else:
                    with zipfile.ZipFile(local) as archive:
                        if archive.getinfo(member).file_size != size:
                            raise ValueError(f"文件大小不匹配 {name}")
                        with archive.open(member) as reader, staged.open("xb") as writer:
                            shutil.copyfileobj(reader, writer)
                if not valid(staged, name):
                    raise ValueError(f"文件校验失败 {name}")
        for name in missing:
            dest = HOME / name
            if valid(dest, name):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(work) / name
            if not valid(staged, name) or os.path.lexists(dest):
                raise ValueError(f"安装中检测到文件变化 {name}")
            staged.replace(dest)
    resolve()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="安装或校验 DDSP 2.0 主唱音色及其推理依赖")
    actions = cli.add_mutually_exclusive_group(required=True)
    actions.add_argument("--download", action="store_true", help="从原始发布页下载并校验")
    actions.add_argument("--offline", type=Path, metavar="DIR", help="从已下载的三个文件离线安装")
    actions.add_argument("--check", action="store_true", help="仅校验，不联网")
    args = cli.parse_args()
    try:
        if not args.check:
            install(args.offline)
        resolve()
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, KeyError) as error:
        cli.error(str(error))
    print("DDSP 2.0 · 22,000 步 · 音色、ContentVec、PC-NSF 校验通过")
