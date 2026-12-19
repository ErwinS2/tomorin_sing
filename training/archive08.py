"""One-time, local archive of published listening audio preceding architecture 07.

The archive and original links share immutable WAV data. Only byte-identical
historical listening assets under 训练记录 may be consolidated. Active output,
models, training material, input caches and current blind tests are out of scope.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from urllib.parse import quote
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "音频归档"
INDEX = "索引.json"
VERSION = 1

# This is deliberately a closed list. Rerunning verification must never sweep in
# a new artist, a new job or a WAV kept for training by a different workflow.
COMPARISONS = ("重训对照升5", "模型对照升5", "检索优化对照", "慢情歌对照", "华语对照")
PREVIEWS = (
    "阶段版E与D八首速听", "八首字头速听", "伴奏升调与混音速听", "搁浅三个字头D与E",
    "搁浅三个字头速听", "安静 经典与精训对照", "搁浅 经典与精训对照", "新声联合 五曲试听",
)
SITES = (
    "制作03-伴奏升调", "制作02-人声融合", "制作01-伴奏与混音", "架构06-咬字与声源/八首对照",
    "架构05-声源与乐句/八首对照", "架构05-声源与乐句/推理预览", "D版毛刺对照",
    "架构04-去毛刺", "架构03-多谐波与音区", "饱满度实验", "分离三方案",
)
TYPES = dict(original="原唱选段", vocals="分离人声", back="原伴奏选段", harmony="和声",
             reverb="混响", vocal="人声", room="混响", dry="干声", mix="混音", band="伴奏")
AB = dict(C="C", D="D", no_index="关闭检索", no_latent="关闭隐变量噪声",
          no_exc_noise="关闭激励噪声", no_both_noise="关闭两类噪声", no_gaps="关闭谐波间降噪",
          no_partials="关闭多谐波", no_phrase="关闭乐句", no_source="关闭声源",
          original_key="原调", next="下一版预览", delay_period="延迟周期声源")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _id(name):
    return sha256(name.encode("utf8")).hexdigest()[:24]


def _safe(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name)
    return re.sub(" +", " ", name)[:76].strip(" .")


def _target(group, title, code):
    return f"曲目/{_safe(group)}/{_safe(title)} · {code}.wav"


def _plain(path, root):
    """Check before opening or replacing. Reject junctions even when in scope."""
    path.relative_to(root)
    current = path
    while current != root:
        _require(not current.is_symlink() and not current.is_junction(), "路径包含重定向")
        current = current.parent
    _require(path.resolve(strict=True).is_relative_to(root.resolve(strict=True)), "文件超出范围")
    _require(path.is_file(), "需要普通文件")
    return path


def _json(path):
    return json.loads(_plain(path, ROOT).read_text("utf8"))


def read_index():
    """Read only the manifest, without walking the project or loading an audio engine."""
    data = _json(ARCHIVE / INDEX)
    _require(data["version"] == VERSION and sum(g["count"] for g in data["groups"]) == data["total"],
             "归档索引版本或数量不符")
    return data


@lru_cache(maxsize=256)
def _verified(path, identity, size, mtime, digest):
    _require(_hash(path) == digest, "音频存档校验失败")
    return path


def resolve_track(track_id: str) -> Path:
    """A player may pass only a stable track ID. Never accept a pathname."""
    if not isinstance(track_id, str) or not re.fullmatch("[a-f0-9]{24}", track_id):
        raise FileNotFoundError("未找到历史音频")
    for group in read_index()["groups"]:
        for row in group["tracks"]:
            if row["id"] != track_id:
                continue
            path = _target(group["title"], row["title"], track_id)
            _require(row["path"] == path and _id(row["source"]) == track_id, "音频索引不符")
            wav = _plain(ARCHIVE / path, ROOT)
            _require(wav.resolve().is_relative_to(ARCHIVE.resolve()), "文件不在归档目录")
            st = wav.stat()
            _require(st.st_size == row["bytes"], "音频长度不符")
            return _verified(wav, (st.st_dev, st.st_ino), st.st_size, st.st_mtime_ns, row["sha256"])
    raise FileNotFoundError("未找到历史音频")


def _site(path):
    manifest = _json(path / "manifest.json")
    names = {}
    for song in manifest["songs"]:
        label = f'{song["artist"]} - {song["title"]}'
        for variant in [song, *song["variants"]]:
            name = "" if variant is song else f' · {variant["id"]} {variant["name"]}'
            for kind, suffix in TYPES.items():
                if kind in variant and isinstance(variant[kind], str):
                    names[variant[kind]] = f"{label}{name} · {suffix}"
    for file in sorted((path / "audio").glob("*/*.wav")):
        key = file.relative_to(path).as_posix()
        _require(key in names, "试听文件不在清单内 "+key)
        yield file, names[key]


def _discover():
    records = ROOT / "训练记录"
    out = ROOT / "输出"
    group = "制作04 · 浪漫血液"
    base = records / "制作04-整曲融合"
    for v in ("K", "H"):
        file = base / "试听" / (v+".wav")
        if file.is_file():
            yield group, file, f"林俊杰 - 浪漫血液 · {v} 整曲混音"
    for file in sorted((base / "H").glob("林俊杰 - 浪漫血液_full_*/*.wav")):
        yield group, file, "浪漫血液 · H · "+file.stem
    for name in SITES:
        directory = records / name / "site"
        if directory.is_dir():
            for file, label in _site(directory):
                yield name.replace("/", " · ").replace("-", " · "), file, label
    for file in sorted((records / "架构06-咬字与声源" / "搁浅消融").glob("*.wav")):
        if file.stem in AB:
            yield "架构06 · 搁浅字头消融", file, "周杰伦 - 搁浅 · "+AB[file.stem]
    for file in sorted((records / "D3基准" / "试听").glob("*/*.wav")):
        yield "D＋3 基准", file, file.parent.name.split("_", 1)[-1]+" · "+file.stem
    for name in ("架构02-分层检索与声源", "架构01-音高与能量"):
        root = records / name
        if not root.is_dir():
            continue
        names = {v["file"]:f'{song["artist"]} - {song["title"]} · {v["name"]}'
                 for song in _json(root / "rows.json") for v in song["versions"]}
        for file in sorted((root / "audio").glob("*/*.wav")):
            yield name.replace("-", " · "), file, names[file.relative_to(root).as_posix()]
    for name in COMPARISONS:
        for kind, directory in [("混音", out / name), ("干声", records / name / "干声")]:
            if kind == "干声" and name != "检索优化对照":
                continue
            for file in sorted(directory.glob("*/*.wav")):
                meta = _json(out / name / file.parent.name / "对照.json")
                if file.stem in meta["models"]:
                    label = meta["models"][file.stem]["label"]
                    yield name, file, f"{file.parent.name} · {label} · {kind}"
    for name in PREVIEWS:
        file = out / (name+".wav")
        if file.is_file():
            yield "速听合辑", file, name
    for song in ("安静", "搁浅"):
        for version in ("精训20轮", "精训60轮", "增补60+4轮", "经典"):
            for file in sorted((out/f"{song} {version} 升5").glob("*.wav")):
                yield f"早期作品 · {song}", file, f"{song} · {version} · {file.stem}"
    for file in sorted((out / "周杰伦-搁浅_ensemble_20261218_005449_099625").glob("*.wav")):
        yield "早期作品 · 搁浅", file, "搁浅 · 联合精训 · "+file.stem


def _key(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _tracks(data):
    return (row for group in data["groups"] for row in group["tracks"])


def scan():
    """Build a closed plan by path, inode and then exact file hash."""
    import soundfile as sf
    groups, sources, observed, unique = {}, set(), {}, {}
    for group, file, title in _discover():
        _plain(file, ROOT)
        source = file.relative_to(ROOT).as_posix()
        _require(source not in sources and file.suffix == ".wav", "重复或未知的音频来源")
        sources.add(source)
        identity = _key(file)
        if identity not in observed:
            info = sf.info(file)
            _require(info.format in ("WAV", "WAVEX") and info.frames > 0, "需要有效的 WAV")
            observed[identity] = _hash(file), file.stat().st_size, info.frames / info.samplerate
        sha, size, seconds = observed[identity]
        unique[sha] = size
        code = _id(source)
        row = dict(id=code, title=title, source=source, path=_target(group, title, code),
                   sha256=sha, bytes=size, seconds=round(seconds, 6))
        groups.setdefault(group, []).append(row)
    items = [dict(id=_id(group), title=group, count=len(rows), bytes=sum(r["bytes"] for r in rows),
                  tracks=rows) for group, rows in groups.items()]
    _require(items, "没有已发布的旧试听")
    return dict(version=VERSION, total=len(sources), unique=len(unique), groups=items,
                logical_bytes=sum(g["bytes"] for g in items), initial_bytes=sum(v[1] for v in observed.values()),
                initial_files=len(observed), physical_bytes=sum(unique.values()))

def _safe_dir(folder):
    current = ROOT
    for name in folder.relative_to(ROOT).parts:
        _require(name not in (".", ".."), "拒绝跨目录写入")
        current = current / name
        _require(not current.is_symlink() and not current.is_junction(), "目录包含重定向")
        current.mkdir(exist_ok=True)
        _require(current.resolve(strict=True) == current, "目录不符")


def _consolidate(data):
    # Preflight all duplicates before replacing any link. Keep the most-linked
    # existing inode, and never consolidate editable exports or external aliases.
    buckets = defaultdict(lambda: defaultdict(list))
    for row in _tracks(data):
        src = ROOT / row["source"]
        buckets[row["sha256"]][_key(src)].append(src)
    pairs = []
    for digest, identities in buckets.items():
        if len(identities) < 2:
            continue
        main = max(identities, key=lambda key: len(identities[key]))
        first = identities[main][0]
        for key, files in identities.items():
            for file in files:
                _require(file.is_relative_to(ROOT / "训练记录") and file.stat().st_nlink == len(files),
                         "重复文件含非归档链接或可编辑输出，保持原状")
                if key != main:
                    pairs.append((file, first, digest))
    for old, original, digest in pairs:
        _plain(old, ROOT / "训练记录")
        _plain(original, ROOT / "训练记录")
        _require(_hash(old) == _hash(original) == digest, "试听在归档期间发生变化")
        staged = old.with_name(uuid4().hex+".link")
        os.link(original, staged)
        try:
            _require(staged.samefile(original) and _hash(staged) == _hash(old) == digest,
                     "丢弃不匹配的合并请求")
            staged.replace(old)
        finally:
            if staged.exists() and staged.samefile(original):
                staged.unlink()
        _require(old.samefile(original), "合并后文件身份异常")
    return len(pairs)


def verify(data=None):
    """Re-hash the recorded bytes and check links, durations and storage totals."""
    import soundfile as sf
    if data is None:
        data = read_index()
    actual = {}
    seen = set()
    logical = 0
    for group in data["groups"]:
        _require(group["id"] == _id(group["title"]) and group["count"] == len(group["tracks"])
                 and group["bytes"] == sum(t["bytes"] for t in group["tracks"]), "分组不符")
        for row in group["tracks"]:
            code = row["id"]
            _require(code == _id(row["source"]) and code not in seen, "曲目编号不符")
            seen.add(code)
            _require(row["path"] == _target(group["title"], row["title"], code), "归档位置不符")
            target = _plain(ARCHIVE / row["path"], ROOT)
            source = _plain(ROOT / row["source"], ROOT)
            _require(target.samefile(source) and target.stat().st_size == row["bytes"],
                     "原试听或归档内容不符 "+code)
            key = _key(target)
            if key not in actual:
                info = sf.info(target)
                actual[key] = (_hash(target), target.stat().st_size, round(info.frames / info.samplerate, 6))
            _require(actual[key] == (row["sha256"], row["bytes"], row["seconds"]), "音频摘要不符 "+code)
            logical += row["bytes"]
    _require(len(seen) == data["total"] and logical == data["logical_bytes"]
             and len(actual) == len({a[0] for a in actual.values()}) == data["unique"]
             and sum(a[1] for a in actual.values()) == data["physical_bytes"], "容量或数量不符")
    return data


def _catalog(data):
    lines = ["# tomorin_sing · 历史音频归档", "",
             f'共 {len(data["groups"])} 组、{data["total"]:,} 个试听入口，按文件摘要计算有 '
             f'{data["unique"]:,} 份不同的声音文件。原始试听和归档以硬链接共享 '
             f'{data["physical_bytes"]/1e9:.2f} GB 存储空间，另节省 '
             f'{(data["initial_bytes"]-data["physical_bytes"])/1e6:.1f} MB 重复数据。', "",
             "目录收录架构 07 之前的试听及早期作品。当前 K 版输出、训练素材、实验输入、模型和原曲库保持独立。"
             "双击工作室启动器可切换到最新 E/F 对照。", "",
             "**编辑前请另存副本。** 归档与旧播放器共享同一份文件内容。原位修改会同时影响各入口。"
             "删除一个硬链接不会删除其他入口。归档用于整理和复听，独立备份仍需另存一份。", "",
             "[文件摘要与原始位置](索引.json)", "", "## 分组", ""]
    for group in data["groups"]:
        lines.append(f'- [{group["title"]}](#g{group["id"]}) · {group["count"]} 个入口')
    for group in data["groups"]:
        lines.extend(["", f'<a id="g{group["id"]}"></a>', "", "## "+group["title"], "",
                      "| 音频 | 时长 |", "| --- | ---: |"])
        for row in group["tracks"]:
            label = re.sub(r"([\\\[\]|])", r"\\\1", row["title"])
            minutes, seconds = divmod(round(row["seconds"]), 60)
            lines.append(f'| [{label}]({quote(row["path"])}) | {minutes}:{seconds:02} |')
    return "\n".join(lines)+"\n"


def _publish(name, contents):
    target = ARCHIVE / name
    _require(not target.exists() and not target.is_symlink(), "已有归档记录，拒绝覆盖")
    staged = ARCHIVE / (uuid4().hex+".tmp")
    with staged.open("x", encoding="utf8") as out:
        out.write(contents)
    staged.rename(target)


def build():
    if (ARCHIVE / INDEX).exists():
        return verify()
    data = scan()
    _safe_dir(ARCHIVE)
    # Link a source before consolidating duplicates to detect missing NTFS
    # hard-link support without changing any historical directory entry.
    sample = next(_tracks(data))
    src = ROOT / sample["source"]
    probe = ARCHIVE / (uuid4().hex+".test")
    os.link(src, probe)
    _require(probe.samefile(src), "无法建立归档链接")
    probe.unlink()
    data["consolidated_paths"] = _consolidate(data)
    print("已合并相同试听", data["consolidated_paths"], flush=True)
    for row in _tracks(data):
        src = _plain(ROOT / row["source"], ROOT)
        target = ARCHIVE / row["path"]
        _safe_dir(target.parent)
        if not target.exists():
            os.link(src, target)
        _require(_plain(target, ROOT).samefile(src), "归档路径已被占用")
    verify(data)
    if not (ARCHIVE / "目录.md").exists():
        _publish("目录.md", _catalog(data))
    _publish(INDEX, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--plan", action="store_true", help="仅核对来源与预估存储")
    command.add_argument("--build", action="store_true", help="归档已发布的历史试听")
    command.add_argument("--verify", action="store_true", help="按指纹复查所有归档")
    args = parser.parse_args()
    index = scan() if args.plan else build() if args.build else verify()
    print({k: v for k, v in index.items() if k != "groups"}, "分组", len(index["groups"]))
