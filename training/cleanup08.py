"""Reclaim duplicate historical feature blobs and disposable local compiler caches.

Only the fifteen closed datasets listed below are eligible. The training loader
treats these .npz files as immutable. Their writers use new, exclusive folders.
Model weights, inference and holdout data, and separation caches are out of scope.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "净选/特征", "扩充/特征", "新声增量/提取", "新声联合/特征", "新训163/增量特征",
    "新训163/特征", "独唱增补/特征", "独唱筛选/提取", "精训/特征", "纯净微调/特征",
    "联合/特征", "进阶/增补", "进阶/特征", "首轮/特征", "高音增补/特征",
)
# SHA-256 over dataset names + each dataset's sorted filename/content signature.
FROZEN = "519fa5281f385b5a0ac682fa8d1a0a194a919a4862fe6d4b9f5ef51f53319597"
CACHE_ROOTS = ("__pycache__", "cover", "training", "tests", "vendor", ".cache/sep3pkgs")
NUMBA = ".cache/numba/util_164092303e3ffdeb2ab36a98c2038de29f0078ae"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(root, path):
    """Require ordinary, direct paths, including the parents on Windows."""
    parts = path.relative_to(root).parts
    require(".." not in parts, f"非项目路径 {path}")
    current = root
    for part in parts:
        current /= part
        s = current.lstat()
        require(not stat.S_ISLNK(s.st_mode) and not (getattr(s, "st_file_attributes", 0)
                & stat.FILE_ATTRIBUTE_REPARSE_POINT), f"拒绝链接或重解析点 {current}")
    require(path.resolve(strict=True) == path, f"路径异常 {path}")
    return path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _snapshot(path):
    s = path.stat()
    require(stat.S_ISREG(s.st_mode) and s.st_ino, f"不是普通文件 {path}")
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def inventory(root):
    groups = defaultdict(list)
    datasets = {}
    total = hashlib.sha256()
    for name in DATASETS:
        folder = checked(root, root/"训练记录"/name)
        audit = checked(root, folder/"audit.json")
        marker = checked(root, folder/"READY")
        require(marker.read_text("ascii") == sha(audit), f"特征筛选记录已改变 {name}")
        expected = {r["clip"] for row in json.loads(audit.read_text("utf8"))
                    if row["split"] == "train" for r in row["fragments"] if "clip" in r}
        paths = sorted(checked(root, folder/"train").glob("*.npz"), key=lambda p: p.name)
        require(expected and {p.name for p in paths} == expected, f"特征清单不匹配 {name}")
        signature = hashlib.sha256()
        for p in paths:
            state = _snapshot(checked(root, p))
            key = sha(p)
            require(state == _snapshot(p), f"特征正在写入 {p}")
            signature.update(p.name.encode("utf8"))
            signature.update(bytes.fromhex(key))
            groups[key].append((p, state))
        datasets[name] = dict(count=len(paths), signature=signature.hexdigest())
        total.update(name.encode("utf8"))
        total.update(signature.digest())
    require(total.hexdigest() == FROZEN, "训练特征已变更，中止整理")
    return datasets, groups


def duplicate_groups(groups):
    for key, members in groups.items():
        files = defaultdict(list)
        for path, state in members:
            files[state[:2]].append((path, state))
        if len(files) < 2:
            continue
        require(len({s[0] for _, s in members}) == 1, "不能跨卷共享存储")
        for paths in files.values():
            require(paths[0][0].stat().st_nlink == len(paths), "存在范围外的硬链接，停止")
        # Keep the physical file with the most existing aliases.
        kept, *rest = sorted(files.values(), key=len, reverse=True)
        yield key, kept[0], rest


def link_one(root, keep, target, expected):
    source, source_state = keep
    destination, old = target
    require(source.suffix == destination.suffix == ".npz" and
            source.parent.name == destination.parent.name == "train", "仅合并训练特征")
    for p, s in (keep, target):
        require(_snapshot(checked(root, p)) == s and sha(p) == expected, f"文件已改变 {p}")
    require(source.read_bytes() == destination.read_bytes(), "内容不相同")
    tmp = destination.with_name(".feature-"+uuid4().hex+".link")
    os.link(source, tmp)
    try:
        require(tmp.samefile(source) and sha(tmp) == expected, "临时链接校验失败")
        require(_snapshot(checked(root, destination)) == old and _snapshot(source) == source_state,
                "文件正在使用，停止替换")
        # This swaps one entry atomically, never rewriting a file in-place.
        tmp.replace(destination)
    finally:
        if tmp.exists() and not tmp.is_symlink() and tmp.samefile(source):
            tmp.unlink()
    require(destination.samefile(source) and sha(destination) == expected, "合并后摘要不一致")


def caches(root):
    for base in CACHE_ROOTS:
        parent = root/base
        if not parent.exists():
            continue
        for path in checked(root, parent).rglob("*.pyc"):
            if path.parent.name != "__pycache__" or path.is_symlink():
                continue
            checked(root, path)
            try:
                source = Path(importlib.util.source_from_cache(str(path)))
            except ValueError:
                continue
            if source.is_file() and not source.is_symlink() and path.stat().st_nlink == 1:
                with path.open("rb") as f:
                    if f.read(4) == importlib.util.MAGIC_NUMBER:
                        yield path
    folder = root/NUMBA
    if folder.exists():
        for path in checked(root, folder).iterdir():
            if (re.fullmatch(r"[\w.-]+\.py312(?:\.\d+\.nbc|\.nbi)", path.name)
                    and checked(root, path).is_file() and path.stat().st_nlink == 1):
                yield path


def relative(root, path):
    return path.relative_to(root).as_posix()


def save(path, data):
    tmp = path.with_name("清理-"+uuid4().hex+".tmp")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def plan(root):
    datasets, groups = inventory(root)
    rows = []
    for key, (src, _), rest in duplicate_groups(groups):
        rows.append(dict(source=relative(root, src), sha256=key, copies=len(rest),
                         bytes=len(rest)*src.stat().st_size,
                         destinations=[relative(root, p) for links in rest for p, _ in links]))
    cache = [dict(path=relative(root, p), sha256=sha(p), bytes=p.stat().st_size)
             for p in sorted(caches(root))]
    totals = dict(features=sum(d["count"] for d in datasets.values()), groups=len(rows),
                  replaced_paths=sum(len(d["destinations"]) for d in rows),
                  copies=sum(d["copies"] for d in rows), feature_bytes=sum(d["bytes"] for d in rows),
                  cache_files=len(cache), cache_bytes=sum(d["bytes"] for d in cache))
    totals["reclaimed_bytes"] = totals["feature_bytes"] + totals["cache_bytes"]
    return dict(fingerprint=FROZEN, datasets=datasets, totals=totals, groups=rows, caches=cache), groups


def verify(root, record):
    datasets, groups = inventory(root)
    require(record["fingerprint"] == FROZEN and datasets == record["datasets"],
            "归档后训练目录校验失败")
    require(not list(duplicate_groups(groups)), "仍有物理副本")
    members = {relative(root, path): (key, state[:2]) for key, items in groups.items()
               for path, state in items}
    for row in record["groups"]:
        key, identity = members[row["source"]]
        require(key == row["sha256"] and all(members[p] == (key, identity)
                for p in row["destinations"]), "复核时检测到不同的训练文件")
    return dict(features=len(members), unique_features=len(groups), datasets=len(datasets))


def run(root, *, apply=False, audit=False):
    root = root.resolve(strict=True)
    folder = root/"训练记录"/"工作室08"
    final = folder/"清理记录.json"
    if audit or (apply and final.exists()):
        return verify(root, json.loads(checked(root, final).read_text("utf8")))
    record, groups = plan(root)
    if not apply:
        return record["totals"]
    folder.mkdir(exist_ok=True)
    checked(root, folder)
    pending = folder/"清理预检.json"
    require(not pending.exists(), "上次整理存在未完成记录，请先复核")
    save(pending, record)
    for key, keep, rest in duplicate_groups(groups):
        for links in rest:
            for target in links:
                link_one(root, keep, target, key)
    # Select again from the narrow whitelist, never follow a manifest for deletion.
    known = {d["path"]: d for d in record["caches"]}
    for path in list(caches(root)):
        key = relative(root, path)
        if key not in known:
            continue
        row = known.pop(key)
        require(path.stat().st_nlink == 1 and path.stat().st_size == row["bytes"]
                and sha(checked(root, path)) == row["sha256"], "缓存正在改变")
        path.unlink()
    require(not known, "已有缓存被其他任务移除")
    record["verified"] = verify(root, record)
    record["timestamp"] = datetime.now(timezone.utc).isoformat()
    record["note"] = ("按文件字节数统计，实际磁盘余量还会受簇分配及新缓存影响。训练特征同内容共用存储，"
                      "保留每条路径与全部字节。重新生成特征须另写新目录，不得就地改写硬链接。")
    save(pending, record)
    pending.replace(final)
    return {**record["totals"], "verified": record["verified"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    print(run(ROOT, apply=options.apply, audit=options.verify))
