"""Scan all processed/raw files for empty fields (a data-quality signal).

The official processed files appear to contain occasional rows with empty
columns, especially near the end of a file.  pandas would silently turn these
into NaN, but they matter for event/quality analysis, so we quantify them.

Usage:
    python -I scripts/scan_empty_fields.py data/raw/dataset
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

GROUPS = ("healthy", "ortho", "neuro")


def scan_file(path: Path, expected_cols: int) -> dict:
    info = {
        "path": str(path),
        "size": path.stat().st_size,
        "header_cols": None,
        "data_rows": 0,
        "bad_rows": 0,
        "bad_row_numbers": [],
        "first_bad": None,
        "last_bad": None,
        "bad_at_tail": False,
        "empty_col_counts": Counter(),
        "all_empty_rows": 0,
        "first_pc": None,
        "last_pc": None,
        "first_pc_valid": None,
        "last_pc_valid": None,
    }
    with open(path, "rb") as f:
        raw = f.readline()
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        header = raw.rstrip(b"\r\n").split(b"\t")
        info["header_cols"] = len(header)
        last_good_pc = None
        pc_pos = 0  # PacketCounter is column 0 in both raw and processed
        for line_no, line in enumerate(f, start=2):
            info["data_rows"] += 1
            fields = line.rstrip(b"\r\n").split(b"\t")
            empty_idx = [i for i, v in enumerate(fields) if v == b""]
            if len(fields) != expected_cols or empty_idx:
                info["bad_rows"] += 1
                if len(info["bad_row_numbers"]) < 20:
                    info["bad_row_numbers"].append(line_no)
                if info["first_bad"] is None:
                    info["first_bad"] = line_no
                info["last_bad"] = line_no
                for i in empty_idx:
                    info["empty_col_counts"][i] += 1
                if all(v == b"" for v in fields):
                    info["all_empty_rows"] += 1
            # PacketCounter: first non-empty numeric value
            if len(fields) > pc_pos and fields[pc_pos] not in (b"",):
                try:
                    pc = float(fields[pc_pos])
                except ValueError:
                    pc = None
                if pc is not None:
                    if info["first_pc"] is None:
                        info["first_pc"] = pc
                    info["last_pc"] = pc
                    last_good_pc = pc
    if info["data_rows"] and info["last_bad"] is not None:
        info["bad_at_tail"] = info["last_bad"] >= info["first_bad"] and info["last_bad"] > info["data_rows"] - 5
    info["empty_col_counts"] = {str(k): v for k, v in sorted(info["empty_col_counts"].items())}
    info["first_pc_valid"] = info["first_pc"]
    info["last_pc_valid"] = last_good_pc
    return info


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    data_root = root / "data"
    processed_files = []
    raw_files = []
    for group in GROUPS:
        for cohort_dir in sorted(p for p in (data_root / group).iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    processed_files.extend(sorted(trial_dir.glob("*processed*.txt")))
                    raw_files.extend(sorted(trial_dir.glob("*_raw_data_*.txt")))

    proc_reports = [scan_file(p, 37) for p in processed_files]
    raw_reports = [scan_file(p, 10) for p in raw_files]

    def summarize(reports, label):
        bad_files = [r for r in reports if r["bad_rows"]]
        total_bad = sum(r["bad_rows"] for r in reports)
        total_rows = sum(r["data_rows"] for r in reports)
        print(f"\n=== {label} ===")
        print(f"files: {len(reports)}  data rows: {total_rows:,}  files with empty fields: {len(bad_files)}  bad rows: {total_bad:,}")
        dist = Counter(r["bad_rows"] for r in bad_files)
        print("bad rows per affected file (top 20):", dist.most_common(20))
        tail_files = sum(1 for r in bad_files if r["bad_at_tail"])
        print(f"files whose bad rows are near the tail: {tail_files}")
        col_counts = Counter()
        for r in bad_files:
            for k, v in r["empty_col_counts"].items():
                col_counts[int(k)] += v
        print("empty column index counts:", dict(sorted(col_counts.items())))
        print("samples:")
        for r in bad_files[:10]:
            print(f"  {r['path']}: rows={r['data_rows']} bad={r['bad_rows']} first_bad={r['first_bad']} last_bad={r['last_bad']} all_empty={r['all_empty_rows']} cols={r['empty_col_counts']}")
        return {
            "files": len(reports),
            "data_rows": total_rows,
            "files_with_bad_rows": len(bad_files),
            "bad_rows": total_bad,
            "bad_rows_per_file": dict(dist),
            "files_bad_near_tail": tail_files,
            "empty_column_counts": {str(k): v for k, v in sorted(col_counts.items())},
            "bad_files": [r for r in bad_files],
        }

    proc_summary = summarize(proc_reports, "PROCESSED")
    raw_summary = summarize(raw_reports, "RAW")

    out = {
        "root": str(root),
        "processed_summary": proc_summary,
        "raw_summary": raw_summary,
    }
    out_path = Path(__file__).resolve().parents[1] / "data" / "metadata" / "empty_field_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\nreport written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
