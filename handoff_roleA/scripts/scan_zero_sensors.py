"""Scan raw files for all-zero (disconnected / not-worn) sensor intervals.

Usage:
    python -I scripts/scan_zero_sensors.py data/raw/dataset
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")


def scan_raw(path: Path) -> dict:
    info = {
        "path": str(path),
        "rows": 0,
        "zero_rows": 0,
        "intervals": [],
    }
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        idx = [header.index(c) for c in
               ("Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z", "Mag_X", "Mag_Y", "Mag_Z")]
        start = None
        last = None
        for i, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t")
            is_zero = True
            try:
                for j in idx:
                    if float(parts[j]) != 0.0:
                        is_zero = False
                        break
            except (IndexError, ValueError):
                is_zero = False
            if is_zero:
                info["zero_rows"] += 1
                if start is None:
                    start = i
                last = i
            else:
                if start is not None:
                    info["intervals"].append([start, last])
                    start = None
                    last = None
            info["rows"] += 1
        if start is not None:
            info["intervals"].append([start, last])
    return info


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    data_root = root / "data"
    hits = []
    total_files = 0
    for group in GROUPS:
        for cohort_dir in sorted(p for p in (data_root / group).iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    trial_id = trial_dir.name
                    for s in SENSORS:
                        p = trial_dir / f"{trial_id}_raw_data_{s}.txt"
                        if not p.exists():
                            continue
                        total_files += 1
                        info = scan_raw(p)
                        if info["zero_rows"]:
                            info["trial_id"] = trial_id
                            info["sensor"] = s
                            hits.append(info)

    print("=" * 70)
    print("ALL-ZERO RAW SENSOR SCAN")
    print("=" * 70)
    print(f"raw files scanned: {total_files}")
    print(f"files with all-zero rows: {len(hits)}")
    by_trial = {}
    for h in hits:
        by_trial.setdefault(h["trial_id"], []).append(h)
    for tid in sorted(by_trial):
        print(f"\n{tid}")
        for h in by_trial[tid]:
            print(f"  {h['sensor']}: rows={h['rows']} zero_rows={h['zero_rows']} intervals={h['intervals'][:5]}{' ...' if len(h['intervals'])>5 else ''}")

    out = {"root": str(root), "files_scanned": total_files, "hits": hits}
    out_path = Path(__file__).resolve().parents[1] / "data" / "metadata" / "zero_sensor_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nreport written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
