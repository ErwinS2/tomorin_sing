"""Export or restore the private inference files for 小灯爱唱歌v1. No network required."""
import argparse
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from assets import ROOT, digest
from cover.v1_infer import BUNDLE, W, X, resolve

# Frozen byte sizes and SHA-256 values, in BUNDLE order. Never trust a manifest in the ZIP.
FILES = dict(zip(BUNDLE, (
    (80062509, "15b1860b43d2aa11e8299b6f42b463f6d63b59f181dc8ae4459ea2b093cde33b"),
    (38894, "5022b9f0563f17522e3c78e7ab699120ecc827d5b18f0d08ba43c55b94733c4d"),
    (204, "7b44d8f3bd46859a69fb49546f843e8db0df74f19b435c17f8ace156aaba1cb1"),
    (55723521, "d065870a1223bd54393315a89a037730695da57ac148f1cb6a91d40c88c12a2e"),
    (10822, "4d43ac0bae8cab614a54c91d2617385d22a3d9c8fb35041ad33988d208ba7777"),
    (336143, "5ab80d0ee470b53a2a2ee646d07990e8926bebad6d5042063c314a7c611919e5"),
    (3568, "1cd8f0a5b76d2c89f18b376612dd8bdb13291eff9775306408397b8b1e921017"),
    (27258, "b80be10ee318272c8cbda83d3522800b4d904e966728b5852e3cdc58239e445b"),
    (136932, "d09b835a08e57b775617efa666dcbc0fbd251f2d8d0b9e0bc528adb7a781d4b1"),
), strict=True))


def local(name):
    path = ROOT / name
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"拒绝通过链接恢复 {name}")
    return path


def check():
    for name, (size, sha) in FILES.items():
        path = local(name)
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"缺少或不匹配的 v1 文件 {name}")
    resolve(W)
    resolve(X)


def export(path):
    check()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x", compression=ZIP_STORED) as bundle:
        for name in FILES:
            bundle.write(local(name), name)
    with ZipFile(path) as bundle:
        verify(bundle)


def verify(bundle):
    names = bundle.namelist()
    if len(names) != len(FILES) or set(names) != set(FILES):
        raise ValueError("音色包文件清单与 v1 不匹配")
    for name, (size, sha) in FILES.items():
        info = bundle.getinfo(name)
        if info.compress_type != ZIP_STORED or info.file_size != size or info.compress_size != size:
            raise ValueError(f"文件格式或大小异常 {name}")
        with bundle.open(info) as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != sha:
                raise ValueError(f"校验失败 {name}")


def restore(path):
    with ZipFile(path) as bundle:
        verify(bundle)
        missing = []
        for name, (_, sha) in FILES.items():
            dest = local(name)
            if not dest.exists():
                missing.append(name)
            elif not dest.is_file() or digest(dest) != sha:
                raise ValueError(f"已有不同文件，已停止恢复 {name}")
        for name in missing:
            dest = local(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, dest.open("xb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="小灯爱唱歌v1 · 私有音色包，仅本机操作")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="核验本机 X 与 W 音色")
    action.add_argument("--export", type=Path, metavar="ZIP", help="新建音色包，禁止覆盖")
    action.add_argument("--restore", type=Path, metavar="ZIP", help="从 v1 音色包恢复缺失文件")
    args = parser.parse_args()
    try:
        if args.export:
            export(args.export)
        elif args.restore:
            restore(args.restore)
        else:
            check()
    except (OSError, BadZipFile, ValueError, RuntimeError) as exc:
        parser.exit(1, f"操作失败。{exc}\n")
    print(f"小灯爱唱歌v1 · X 与 W 校验通过，共 {len(FILES)} 个文件")
