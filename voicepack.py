"""Install the published tomorin_sing weights or restore an original v1 backup."""
import argparse
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from assets import ROOT, digest, download
from cover.v1_infer import BUNDLE, AIRFLOW, ADAPTIVE, resolve

RELEASE = "tomorin_sing-v1.0.2-weights.zip"
URL = "https://github.com/ErwinS2/tomorin_sing/releases/download/v1.0.2/" + RELEASE
SHA256 = "f03128c6e97bf9444a1dd7d00b2ced89825271c21986eea7bf3baf06c67a692a"

# Release archives use feature names. Preserve the installed paths from earlier
# versions so existing projects and the model's signed-off checks still work.
ARCHIVE_NAMES = dict(zip(BUNDLE, (
    "weights/voice.index",
    "metadata/selection.json",
    "metadata/checkpoint.json",
    "weights/singer.pth",
    "metadata/airflow.json",
    "weights/airflow.pt",
    "metadata/airflow-reference.json",
    "metadata/balance.json",
    "weights/balance.pt",
), strict=True))

# Original v1 receipts are accepted for offline upgrades. Public releases use
# inference-only receipts, without source identifiers or per-recording metrics.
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
PUBLIC = {
    **FILES,
    BUNDLE[1]: (686, "190e584657e891cbd48a4a2cb17ccc4e2a08b2829a5007e537449cc13bf24df3"),
    BUNDLE[2]: (116, "595e9c55b21a396d70542103f7d2caf8a27fc61f6293d9729b080c0a8604b90b"),
    BUNDLE[4]: (576, "96cee5c44d8ec8c61efa7e197d1099aace7eca218f54f1550e6dca7f22f6fd1c"),
    BUNDLE[6]: (596, "1cf98439517a311910faa463dea1438b6d122cba5c3dc2daa81208006d3ea9f8"),
    BUNDLE[7]: (276, "2601c78cbd3d181c6167adf390696fe7a07566f0ef3ff3d9449644826e3cc647"),
}


def local(name):
    path = ROOT / name
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"拒绝通过链接恢复 {name}")
    return path


def profile(entries):
    for files in (PUBLIC, FILES):
        if entries == files:
            return files
    raise ValueError("音色包文件与发布记录不一致，请检查版本和 SHA-256")


def check():
    entries = {}
    for name in FILES:
        path = local(name)
        if not path.is_file():
            raise ValueError(f"缺少 {name}，请运行 python voicepack.py --download")
        entries[name] = (path.stat().st_size, digest(path))
    profile(entries)
    resolve(AIRFLOW)
    resolve(ADAPTIVE)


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
    if len(names) != len(FILES):
        raise ValueError("音色包文件清单不匹配")
    if set(names) == set(FILES):
        paths = {name: name for name in FILES}
    elif set(ARCHIVE_NAMES) == set(FILES) and set(names) == set(ARCHIVE_NAMES.values()):
        paths = ARCHIVE_NAMES
    else:
        raise ValueError("音色包文件清单不匹配")
    entries = {}
    for name in FILES:
        info = bundle.getinfo(paths[name])
        sizes = {m[name][0] for m in (PUBLIC, FILES) if name in m}
        if (info.compress_type != ZIP_STORED or info.file_size not in sizes
                or info.compress_size != info.file_size):
            raise ValueError(f"文件格式或大小异常 {name}")
        with bundle.open(info) as src:
            entries[name] = (info.file_size, hashlib.file_digest(src, "sha256").hexdigest())
    return profile(entries), paths


def restore(path):
    with ZipFile(path) as bundle:
        files, paths = verify(bundle)
        missing = []
        for name, (_, sha) in files.items():
            dest = local(name)
            if not dest.exists():
                missing.append(name)
            elif not dest.is_file() or digest(dest) != sha:
                raise ValueError(f"已有不同文件，已停止恢复 {name}")
        for name in missing:
            dest = local(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(paths[name]) as src, dest.open("xb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
    check()


def install():
    if all(local(name).is_file() for name in FILES):
        check()
        return
    archive = local(".cache/" + RELEASE)
    local(".cache/" + RELEASE + ".part")
    download(archive, URL, SHA256)
    restore(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="tomorin_sing · 自适应气声与基础气声的配套权重和索引")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true", help="从 GitHub 下载并校验两种气声模式的配套文件")
    action.add_argument("--check", action="store_true", help="核验本机歌声模型和检索索引")
    action.add_argument("--export", type=Path, metavar="ZIP", help="新建本机备份，禁止覆盖")
    action.add_argument("--restore", type=Path, metavar="ZIP", help="从音色包恢复缺失文件")
    args = parser.parse_args()
    try:
        if args.download:
            install()
        elif args.export:
            export(args.export)
        elif args.restore:
            restore(args.restore)
        else:
            check()
    except (OSError, BadZipFile, ValueError, RuntimeError) as exc:
        parser.exit(1, f"操作失败。{exc}\n")
    print(f"tomorin_sing · 自适应气声与基础气声校验通过，共 {len(FILES)} 个文件")
