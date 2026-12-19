"""Fetch the seven pinned Ugamii inputs without changing the RVC environment."""
import ast
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor" / "ugamii-vocal-ensemble"
CHECKPOINTS = ROOT / "models" / "sep3" / "seven"
COMMIT = "0d97044f42a43399af9ad942e614459dea04d317"


def specs():
    tree = ast.parse((UPSTREAM / "cli.py").read_text("utf-8"))
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.AnnAssign)
                                 and n.target.id == "MODELS"))


def files():
    for kind, field in (("yaml", "yaml"), ("ckpt", "filename")):
        for model in specs():
            yield model[kind + "_url"], CHECKPOINTS / model[field], model[kind + "_sha256"]


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def fetch(item):
    url, path, expected = item
    if valid(path, expected):
        return True
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            start = partial.stat().st_size if partial.exists() else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(url, headers=headers, stream=True, timeout=(16, 70)) as resp:
                if resp.status_code == 416:
                    if valid(partial, expected):
                        partial.replace(path)
                        return True
                    partial.write_bytes(b"")
                resp.raise_for_status()
                print("loading", path.name, resp.status_code, flush=True)
                with partial.open("ab" if resp.status_code == 206 else "wb") as f:
                    for block in resp.iter_content(1024 * 512):
                        f.write(block)
            if not valid(partial, expected):
                partial.write_bytes(b"")
                raise ValueError("sha256 mismatch")
            os.replace(partial, path)
            print("verified", path.name, flush=True)
            return True
        except (OSError, ValueError) as exc:
            print(path.name, type(exc).__name__, getattr(getattr(exc, "response", None), "status_code", ""), str(exc).split("?")[0][:130], flush=True)
            time.sleep(attempt + 1)
    return False


if __name__ == "__main__":
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        if not all(list(pool.map(fetch, files()))):
            raise SystemExit("Some files were unavailable or invalid")
