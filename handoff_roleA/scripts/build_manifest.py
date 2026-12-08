"""Build data/metadata/manifest.csv and inventory.csv.

Usage:
    python -I scripts/build_manifest.py data/raw/dataset
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    data_root = root / "data"
    out_dir = Path(__file__).resolve().parents[1] / "data" / "metadata"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    inventory_rows = []

    for group in GROUPS:
        for cohort_dir in sorted(p for p in (data_root / group).iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    trial_id = trial_dir.name
                    meta_path = trial_dir / f"{trial_id}_meta.json"
                    if not meta_path.exists():
                        continue
                    with open(meta_path, encoding="utf-8-sig") as f:
                        meta = json.load(f)
                    subject_id = str(meta.get("subject", subject_dir.name))
                    cohort = str(meta.get("pathologyKey", cohort_dir.name))
                    group_name = str(meta.get("group", group))
                    device = str(meta.get("sensor", ""))
                    freq = meta.get("freq")
                    left = meta.get("leftGaitEvents") or []
                    right = meta.get("rightGaitEvents") or []
                    ub = meta.get("uturnBoundaries") or [None, None]

                    files = sorted(p for p in trial_dir.iterdir() if p.is_file())
                    trial_bytes = 0
                    for path in files:
                        name = path.name
                        if name.endswith(".txt") and "_raw_data_" in name:
                            kind = "raw"
                            sensor = name.rsplit("_", 1)[1].replace(".txt", "")
                        elif "processed" in name.lower() and name.endswith(".txt"):
                            kind = "processed"
                            sensor = ""
                        elif name.endswith(".json"):
                            kind = "meta"
                            sensor = ""
                        elif name.endswith(".png"):
                            kind = "plot"
                            sensor = ""
                        else:
                            kind = "other"
                            sensor = ""
                        size = path.stat().st_size
                        trial_bytes += size
                        manifest_rows.append(
                            {
                                "trial_id": trial_id,
                                "subject_id": subject_id,
                                "cohort": cohort,
                                "group": group_name,
                                "file_type": kind,
                                "sensor": sensor,
                                "file_name": name,
                                "size_bytes": size,
                                "relative_path": path.relative_to(root).as_posix(),
                            }
                        )

                    inventory_rows.append(
                        {
                            "trial_id": trial_id,
                            "subject_id": subject_id,
                            "cohort": cohort,
                            "group": group_name,
                            "device": device,
                            "freq": freq,
                            "session": meta.get("session"),
                            "trial": meta.get("trial"),
                            "pathology": meta.get("pathology"),
                            "clinical_score_name": meta.get("evaluationScoreName"),
                            "clinical_score_value": meta.get("evaluationScoreValue"),
                            "laterality": meta.get("laterality"),
                            "clinical_deficit_side": meta.get("clinicalDeficitSide"),
                            "n_left_event_pairs": len(left),
                            "n_right_event_pairs": len(right),
                            "uturn_start": ub[0] if isinstance(ub, list) and len(ub) == 2 else None,
                            "uturn_end": ub[1] if isinstance(ub, list) and len(ub) == 2 else None,
                            "n_files": len(files),
                            "total_bytes": trial_bytes,
                        }
                    )

    manifest_path = out_dir / "manifest.csv"
    inventory_path = out_dir / "inventory.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    with open(inventory_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inventory_rows[0].keys()))
        writer.writeheader()
        writer.writerows(inventory_rows)

    print(f"manifest rows: {len(manifest_rows)} -> {manifest_path}")
    print(f"inventory rows: {len(inventory_rows)} -> {inventory_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
