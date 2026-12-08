"""Scan all raw files for abnormal still-phase acceleration magnitude.

Expected ~9.8 m/s² (paper: 9.95 ± 0.35).  Values far below/above suggest a
calibration problem, a loose sensor, or movement during the initial standing
phase.

Usage:
    python -I scripts/scan_unit_anomalies.py data/raw/dataset
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    data_root = root / "data"
    rows = []
    for group in GROUPS:
        for cohort_dir in sorted(p for p in (data_root / group).iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    trial_id = trial_dir.name
                    for sensor in SENSORS:
                        path = trial_dir / f"{trial_id}_raw_data_{sensor}.txt"
                        if not path.exists():
                            continue
                        df = pd.read_csv(path, sep="\t", encoding="utf-8-sig", nrows=200)
                        acc = df[["Acc_X", "Acc_Y", "Acc_Z"]].to_numpy(dtype=float)
                        norm = np.linalg.norm(acc, axis=1)
                        rows.append(
                            {
                                "trial_id": trial_id,
                                "cohort": cohort_dir.name,
                                "sensor": sensor,
                                "n": len(norm),
                                "acc_norm_mean": float(np.nanmean(norm)),
                                "acc_norm_std": float(np.nanstd(norm)),
                                "acc_norm_min": float(np.nanmin(norm)),
                                "acc_norm_max": float(np.nanmax(norm)),
                            }
                        )
    table = pd.DataFrame(rows)
    table["abnormal"] = (table["acc_norm_mean"] < 8.5) | (table["acc_norm_mean"] > 11.5)
    abnormal = table[table["abnormal"]].copy()
    abnormal = abnormal.sort_values(["acc_norm_mean"])
    print("=" * 70)
    print("STILL-PHASE ACC NORM SCAN (first 200 samples)")
    print("=" * 70)
    print(f"files scanned: {len(table)}")
    print(f"abnormal (<8.5 or >11.5 m/s2): {len(abnormal)}")
    print("by sensor:", dict(Counter(abnormal["sensor"])))
    print(abnormal.to_string(index=False))
    print("\nquantiles of acc_norm_mean by sensor:")
    print(table.groupby("sensor")["acc_norm_mean"].describe().to_string())

    out = {
        "root": str(root),
        "files_scanned": int(len(table)),
        "abnormal_count": int(len(abnormal)),
        "abnormal": abnormal.to_dict(orient="records"),
    }
    out_path = Path(__file__).resolve().parents[1] / "data" / "metadata" / "unit_anomaly_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nreport written: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
