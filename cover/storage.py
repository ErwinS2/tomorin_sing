"""Reuse identical exported source stems without depending on a cache path."""
import json
import os
from pathlib import Path
from uuid import uuid4


STEMS = ("01_原人声.wav", "02_原伴奏.wav")


def same_stem(a: Path, b: Path):
    """Compare complete libsndfile float WAVs except the PEAK creation time."""
    if a.stat().st_size != b.stat().st_size:
        return False
    with a.open("rb") as left, b.open("rb") as right:
        first, second = left.read(88), right.read(88)
        if (len(first) != 88 or first[:4] != b"RIFF" or first[8:16] != b"WAVEfmt "
                or first[48:60] != b"PEAK\x18\0\0\0\x01\0\0\0" or first[80:84] != b"data"
                or first[:60] != second[:60] or first[64:] != second[64:]):
            return False
        while chunk := left.read(1024*1024):
            if chunk != right.read(len(chunk)):
                return False
        return not right.read(1)


def share_stems(folder: Path, report: dict):
    """Only replace files in the newly written output. Always retain both paths."""
    shared = []
    if folder.is_symlink() or folder.is_junction():
        return shared
    for other in folder.parent.iterdir():
        if other == folder or not other.is_dir() or other.is_symlink() or other.is_junction():
            continue
        try:
            prior = json.loads((other/"处理记录.json").read_text("utf8"))
            if not isinstance(prior, dict) or prior.get("independent_stems") or any(prior.get(k) != report.get(k) for k in
                    ("input_sha256", "offset_seconds", "samples_per_channel", "backing_sha256")):
                continue
        except (ValueError, OSError):
            continue
        for name in STEMS:
            if name in shared:
                continue
            src, dest = other/name, folder/name
            try:
                if (src.is_symlink() or dest.is_symlink() or dest.stat().st_nlink > 1
                        or src.samefile(dest) or not same_stem(src, dest)):
                    continue
                temp = folder / f".{uuid4().hex}.tmp"
                os.link(src, temp)
                try:
                    temp.replace(dest)
                    shared.append(name)
                finally:
                    temp.unlink(missing_ok=True)
            except OSError:
                # Filesystems without hard links keep independent source tracks.
                continue
        if len(shared) == len(STEMS):
            break
    return shared
