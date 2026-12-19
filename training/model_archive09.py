"""Index voice snapshots at their existing paths without copying or loading weights."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.parse import quote

from assets import ASSETS, E435, LOCAL_MODELS, ROOT, digest, local_voice, stage06_preset
from training.cleanup08 import checked

SHELF = ROOT / "模型归档"
CLASSIC = ("tomori/tomori.pth", "tomori/tomori.index")
ACTIVE = "训练记录/" + LOCAL_MODELS["stage06"]
SHARED = "训练记录/新训163/模型/voice.index"
KINDS = {".pth": "音色权重", ".index": "检索索引", ".pt": "训练状态或模块"}
CHOICES = {
    "stage06": "E 咬字与共鸣 · 20 轮",
    "classic": "TogetsuDo 网络原版",
    "harmonic": "多谐波与音区",
    "silk": "D 五项联合重训",
    "archPitch": "连续音高与清浊",
    "selected": "联合精训 · 20 轮",
}


def row(path):
    path = checked(ROOT, path)
    name = path.relative_to(ROOT).as_posix()
    if not path.is_file() or path.suffix not in KINDS:
        raise ValueError(name)
    stat = path.stat()
    sha = digest(path)
    after = path.stat()
    if (after.st_ino, after.st_size, after.st_mtime_ns) != (stat.st_ino, stat.st_size, stat.st_mtime_ns):
        raise ValueError("整理时文件发生变化 " + name)
    status = "归档"
    if path.parent == (ROOT / ACTIVE).parent:
        status = "E 在用"
    elif name == SHARED:
        status = "E 共用"
    return dict(path=name, kind=KINDS[path.suffix], status=status, bytes=stat.st_size, sha256=sha)


def inventory():
    paths = [ROOT / "models" / name for name in CLASSIC]
    paths.extend(ROOT / "models" / name for name in E435 if (ROOT / "models" / name).is_file())
    paths.extend(sorted(p for p in (ROOT / "训练记录").rglob("*") if p.suffix in KINDS))
    records = [row(p) for p in paths]
    hashes = {r["path"]: r["sha256"] for r in records}
    if any(hashes["models/"+k] != ASSETS[k][1] for k in CLASSIC):
        raise ValueError("网络原版文件不匹配")
    e435 = all(hashes.get("models/"+k) == entry[1] for k,entry in E435.items())
    model = stage06_preset()
    if (hashes[ACTIVE], hashes[SHARED]) != (model["weights"], model["index"]):
        raise ValueError("E 版文件不匹配")
    pairs = {}
    for key, title in CHOICES.items():
        files = [ROOT/"models"/k for k in CLASSIC] if key == "classic" else local_voice(key)
        weights, index = (p.relative_to(ROOT).as_posix() for p in files)
        pairs[key] = dict(title=title, weights=weights, index=index)
    return dict(version=1, primary="stage06", e435_verified=e435, presets=pairs, files=records)


def catalog(data):
    records = data["files"]
    counts = Counter(r["kind"] for r in records)
    def link(name, label):
        return f'[{label}](../{quote(name)})'
    lines = [
        "# tomorin_sing · 模型归档", "",
        "工作室默认仅显示 **E 咬字与共鸣 · 20 轮**。在「翻唱设置」里点「模型归档」可临时切换旧音色。"
        "点「回到 E 版」保留其他参数，点「重置」恢复整套默认设置。历史作品可通过「套用参数」自动选回可用的归档模型。", "",
        "## 可用于翻唱的模型", "",
        "| 状态 | 声音模型 | 原权重 | 配套索引 |", "|---|---|---|---|"
    ]
    for key, v in data["presets"].items():
        status = "当前" if key == data["primary"] else "归档"
        lines.append(f'| {status} | {v["title"]} | {link(v["weights"],"权重")} | {link(v["index"],"索引")} |')
    lines += [
        "", "网络原版是最初使用的 TogetsuDo 经典版，权重和索引均按项目固定摘要校验。"
        + ("E435 本机文件通过校验。" if data["e435_verified"] else "E435 是另一个网络模型，本机没有通过校验的完整文件对。"),
        "", "## 历史快照与训练状态", "",
        "F 保留在架构 07，架构 05 的八首对照 C 与 D 共用同一权重。两次早期浏览器自训、实验模块与断点保留在原训练目录。"
        "部分实验依赖专用推理代码，仅收录文件供复核。通用训练底模、内容编码器、音高、分离和评估模型仍作为依赖保留。", "",
        f'包含 E 在内，共记录 {counts["音色权重"]} 条权重路径、{counts["检索索引"]} 条索引路径、'
        f'{counts["训练状态或模块"]} 条训练状态或模块路径。同一权重可能对应多个快照名称。'
        "以下链接直接指向原文件，避免额外复制。E 复用「新训163」的索引，请保留原路径。", "",
        "完整校验值见[索引文件](索引.json)。从项目根目录执行 "
        "`.\\.venv\\Scripts\\python.exe -B -X utf8 -m training.model_archive09 --verify` 可逐一复核。", "",
        "| 状态 | 类型 | 原路径 | SHA-256 前 12 位 |", "|---|---|---|---|"
    ]
    for r in records:
        lines.append(f'| {r["status"]} | {r["kind"]} | {link(r["path"], r["path"])} | `{r["sha256"][:12]}` |')
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--build", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    index, page = SHELF / "索引.json", SHELF / "目录.md"
    if args.build:
        data = inventory()
        SHELF.mkdir(exist_ok=False)
        index.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", "utf8")
        page.write_text(catalog(data), "utf8")
    else:
        data = json.loads(index.read_text("utf8"))
        if data.get("version") != 1 or page.read_text("utf8") != catalog(data):
            raise ValueError("归档目录不符")
        for original in data["files"]:
            if row(ROOT / original["path"]) != original:
                raise ValueError("归档文件已变化 "+original["path"])
    print(len(data["files"]), "条路径，", len({r["sha256"] for r in data["files"]}), "份不同内容")


if __name__ == "__main__":
    main()
