"""Write SHA-256 checksums for the raw dataset.

Usage:
    python -I scripts/build_checksums.py data/raw/dataset
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    out_path = Path(__file__).resolve().parents[1] / "data" / "metadata" / "checksums.sha256"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    total_bytes = 0
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for i, path in enumerate(files, start=1):
            total_bytes += path.stat().st_size
            digest = sha256(path)
            out.write(f"{digest}  {path.relative_to(root).as_posix()}\n")
            if i % 1000 == 0:
                print(f"  hashed {i}/{len(files)} files...", flush=True)
    print(f"files: {len(files)}  bytes: {total_bytes:,}  -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
