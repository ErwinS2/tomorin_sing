"""Install full-range and regular voices, with offline support for previous v1 backups."""
import argparse
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from assets import ROOT, digest, download
from cover.v1_infer import BUNDLE, AIRFLOW, ADAPTIVE, RANGE, resolve

RELEASE = "tomorin_sing-v1.2.0-weights.zip"
URL = "https://github.com/ErwinS2/tomorin_sing/releases/download/v1.2.0/" + RELEASE
SHA256 = "721023e458c45c1196d3180120c349dcb33967242579148f39c45cc512066ca3"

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

EXTENSION = {
    "训练记录/高音20/模型/voice-15.pth": ("weights/high-register.pth", 55768441, "483c2bba78da1110b81a86d77616f95f5731351152fc9f015e8c169be5efc26b"),
    "训练记录/高音20/训练配置.json": ("metadata/high-register.json", 1760, "e05baa3146f5a1a72b782c7ce41824140564e30823747d2d91ff24a224ea2404"),
    "训练记录/高音20/候选15.json": ("metadata/high-checkpoint.json", 279, "edc7031463d1926ece6156bd16e4d39a43c12548dd05f97222bae6e585d2d1ca"),
    "训练记录/高音20/评测/选轮.json": ("metadata/high-selection.json", 68, "f6496d6c3f5c34681d09bcc687dc7292c00f72aacb694ff8da0e9b40c56ab063"),
    "训练记录/全音域21/发布/音域.pt": ("weights/full-range.pt", 353695, "6823f1bb4e1ff456e74f4654b70afe372d78819f692381186da935c02ef0e15d"),
    "训练记录/全音域21/发布/启用.json": ("metadata/full-range.json", 1095, "07dda136994b6ef6fb62bac72830e3be06ce999918ae7ab02e6886e4a460c9c4"),
    "训练记录/力度24/训练/正式校准.json": ("metadata/voice-dynamics.json", 71, "3a92d7825c0d30fc7e18a0445266cbc3b8a0647edbadd84fbc37ebdae8c40a96"),
}
LEGACY_FILES, LEGACY_PUBLIC = FILES, PUBLIC
EXTRA = {name: (size, sha) for name, (_, size, sha) in EXTENSION.items()}
ARCHIVE_NAMES.update({name: values[0] for name, values in EXTENSION.items()})
FILES = {**LEGACY_FILES, **EXTRA}
PUBLIC = {**LEGACY_PUBLIC, **EXTRA}


def local(name):
    path = ROOT / name
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"拒绝通过链接恢复 {name}")
    return path


def profile(entries):
    for files in (PUBLIC, FILES, LEGACY_PUBLIC, LEGACY_FILES):
        if entries == files:
            return files
    raise ValueError("音色包文件与发布记录不一致，请检查版本和 SHA-256")


def check(*, legacy_ok=False):
    entries = {}
    expected = FILES
    if legacy_ok and set(BUNDLE).issubset(FILES) and not any(local(p).exists() for p in EXTENSION):
        expected = LEGACY_PUBLIC
    for name in expected:
        path = local(name)
        if not path.is_file():
            raise ValueError(f"缺少 {name}，请运行 python voicepack.py --download")
        entries[name] = (path.stat().st_size, digest(path))
    profile(entries)
    resolve(AIRFLOW)
    resolve(ADAPTIVE)
    if set(EXTENSION).issubset(entries):
        resolve(RANGE)
    return entries


def export(path):
    files = check(legacy_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x", compression=ZIP_STORED) as bundle:
        for name in files:
            bundle.write(local(name), name)
    with ZipFile(path) as bundle:
        verify(bundle)


def verify(bundle):
    names = bundle.namelist()
    expected = FILES if len(names) == len(FILES) else LEGACY_FILES
    if len(names) != len(expected) or len(set(names)) != len(names):
        raise ValueError("音色包文件清单不匹配")
    if set(names) == set(expected):
        paths = {name: name for name in expected}
    elif set(expected).issubset(ARCHIVE_NAMES) and set(names) == {ARCHIVE_NAMES[k] for k in expected}:
        paths = {k: ARCHIVE_NAMES[k] for k in expected}
    else:
        raise ValueError("音色包文件清单不匹配")
    entries = {}
    for name in expected:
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
        # The complete original nine-file backup has equivalent private receipts.
        # Never overwrite those receipts with the compact public ones on upgrade.
        if files is PUBLIC and all(local(n).is_file() and digest(local(n)) == sha
                                   for n, (_, sha) in LEGACY_FILES.items()):
            files = FILES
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
    check(legacy_ok=files is LEGACY_FILES or files is LEGACY_PUBLIC)


def install():
    if all(local(name).is_file() for name in FILES):
        check()
        return
    archive = local(".cache/" + RELEASE)
    local(".cache/" + RELEASE + ".part")
    download(archive, URL, SHA256)
    restore(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="tomorin_sing · 全音域增强版与常规版配套文件")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download", action="store_true", help="从 GitHub 下载并校验配套权重、索引和力度参数")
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
    if all(local(name).is_file() for name in FILES):
        print(f"tomorin_sing · 全音域增强版与常规版校验通过，共 {len(FILES)} 个文件")
    else:
        print("旧音色包校验通过。运行 python voicepack.py --download 可补齐全音域增强版。")
