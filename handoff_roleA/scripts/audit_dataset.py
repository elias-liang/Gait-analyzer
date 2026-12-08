"""Structural + sampled content audit of the Clinical Gait Signals download.

Usage:
    python -I scripts/audit_dataset.py <dataset_root>

Expected layout:
    <dataset_root>/data/{healthy,ortho,neuro}/{cohort}/{subject}/{trial}/
    <dataset_root>/quick_start/
    <dataset_root>/README.md

Writes a JSON report to <dataset_root>/../audit_report.json if possible.
Only stdlib is used so the audit can run before the scientific stack is installed.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")

EXPECTED_SUBJECTS = {
    "HS": 73, "HOA": 15, "KOA": 18, "ACL": 11,
    "CVA": 49, "PD": 24, "CIPN": 19, "RIL": 51,
}
EXPECTED_TRIALS = {
    "HS": 360, "HOA": 74, "KOA": 78, "ACL": 60,
    "CVA": 128, "PD": 160, "CIPN": 98, "RIL": 398,
}

RAW_COLUMNS = ["PacketCounter", "Acc_X", "Acc_Y", "Acc_Z",
               "Gyr_X", "Gyr_Y", "Gyr_Z", "Mag_X", "Mag_Y", "Mag_Z"]
PROCESSED_COLUMNS = ["PacketCounter"] + [
    f"{s}_{sig}_{ax}"
    for s in SENSORS
    for sig in ("Acc", "FreeAcc", "Gyr")
    for ax in ("X", "Y", "Z")
]


class Audit:
    def __init__(self, root: Path):
        self.root = root
        self.data_root = root / "data"
        self.issues: list[str] = []
        self.warnings: list[str] = []
        self.stats = {
            "trial_count": 0,
            "subject_count": 0,
            "file_count": 0,
            "total_bytes": 0,
            "cohort_trials": Counter(),
            "cohort_subjects": Counter(),
            "sensor_counts": Counter(),
            "freq_counts": Counter(),
            "group_counts": Counter(),
            "pathology_counts": Counter(),
            "processed_name_variants": Counter(),
            "file_kind_counts": Counter(),
            "height_min": None,
            "height_max": None,
            "age_min": None,
            "age_max": None,
            "tug_values": Counter(),
            "event_pairs_total": 0,
            "event_pair_errors": 0,
            "max_event_sample": 0,
            "uturn_errors": 0,
            "subjects_per_cohort": defaultdict(set),
            "trials_per_subject": Counter(),
        }
        self.sample_reports: list[dict] = []

    def add_issue(self, msg: str) -> None:
        self.issues.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    # ------------------------------------------------------------------ walk
    def walk(self) -> list[Path]:
        trials: list[Path] = []
        for group in GROUPS:
            group_dir = self.data_root / group
            if not group_dir.is_dir():
                self.add_issue(f"missing group dir: {group_dir}")
                continue
            for cohort_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
                cohort = cohort_dir.name
                self.stats["cohort_subjects"][cohort] += 0  # ensure key exists
                for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                    subject = subject_dir.name
                    self.stats["subjects_per_cohort"][cohort].add(subject)
                    trial_dirs = sorted(p for p in subject_dir.iterdir() if p.is_dir())
                    if not trial_dirs:
                        self.add_issue(f"subject has no trial dirs: {subject_dir}")
                    for trial_dir in trial_dirs:
                        trials.append(trial_dir)
                        self.stats["cohort_trials"][cohort] += 1
                        self.stats["trials_per_subject"][subject] += 1
        self.stats["trial_count"] = len(trials)
        self.stats["subject_count"] = sum(len(v) for v in self.stats["subjects_per_cohort"].values())
        return trials

    # --------------------------------------------------------------- trial
    def audit_trial(self, trial_dir: Path) -> None:
        trial_id = trial_dir.name
        cohort = trial_dir.parents[1].name
        subject = trial_dir.parent.name
        files = sorted(p for p in trial_dir.iterdir() if p.is_file())

        if len(files) != 7:
            self.add_issue(f"{trial_id}: {len(files)} files (expected 7)")
        if not files:
            return

        names = {p.name for p in files}
        expected_raw = {f"{trial_id}_raw_data_{s}.txt" for s in SENSORS}
        missing_raw = expected_raw - names
        if missing_raw:
            self.add_issue(f"{trial_id}: missing raw files {sorted(missing_raw)}")
        for s in SENSORS:
            if not (trial_dir / f"{trial_id}_processed_data.txt").exists():
                pass

        processed_candidates = [p for p in files if "processed" in p.name.lower()]
        if len(processed_candidates) != 1:
            self.add_issue(f"{trial_id}: {len(processed_candidates)} processed files")
        else:
            self.stats["processed_name_variants"][processed_candidates[0].name.replace(trial_id, "")] += 1

        meta_path = trial_dir / f"{trial_id}_meta.json"
        plot_path = trial_dir / f"{trial_id}_plot.png"
        if not meta_path.exists():
            self.add_issue(f"{trial_id}: missing meta json")
        if not plot_path.exists():
            self.add_issue(f"{trial_id}: missing plot png")

        # file kinds + sizes
        for p in files:
            size = p.stat().st_size
            self.stats["total_bytes"] += size
            self.stats["file_count"] += 1
            if size == 0:
                self.add_issue(f"{trial_id}: zero-byte file {p.name}")
            elif size < 1024:
                self.add_warning(f"{trial_id}: tiny file {p.name} ({size} B)")
            n = p.name
            if n.endswith(".json"):
                kind = "meta"
            elif n.endswith(".png"):
                kind = "plot"
            elif "processed" in n.lower():
                kind = "processed"
            elif n.endswith(".txt"):
                kind = "raw"
            else:
                kind = "other"
            self.stats["file_kind_counts"][kind] += 1

        # meta
        if meta_path.exists():
            try:
                with open(meta_path, encoding="utf-8-sig") as f:
                    meta = json.load(f)
            except Exception as exc:  # noqa: BLE001
                self.add_issue(f"{trial_id}: meta json parse error: {exc}")
                return
            self.audit_meta(trial_id, subject, cohort, meta)

    # ---------------------------------------------------------------- meta
    def audit_meta(self, trial_id: str, subject: str, cohort: str, meta: dict) -> None:
        required = ["subject", "freq", "sensor", "group", "pathologyKey",
                    "uturnBoundaries", "leftGaitEvents", "rightGaitEvents"]
        for key in required:
            if key not in meta:
                self.add_issue(f"{trial_id}: meta missing key {key}")

        if meta.get("subject") != subject:
            self.add_issue(f"{trial_id}: meta subject {meta.get('subject')!r} != path {subject!r}")
        if meta.get("pathologyKey") != cohort:
            self.add_issue(f"{trial_id}: meta pathologyKey {meta.get('pathologyKey')!r} != path {cohort!r}")
        # trial number: official meta uses int
        try:
            expected_trial = int(trial_id.rsplit("_", 1)[1])
            if int(meta.get("trial", -1)) != expected_trial:
                self.add_issue(f"{trial_id}: meta trial {meta.get('trial')!r} != {expected_trial}")
        except (ValueError, TypeError):
            self.add_warning(f"{trial_id}: cannot compare meta trial value {meta.get('trial')!r}")

        freq = meta.get("freq")
        self.stats["freq_counts"][str(freq)] += 1
        if freq not in (100, 100.0):
            self.add_warning(f"{trial_id}: freq={freq!r} (expected 100)")

        self.stats["sensor_counts"][str(meta.get("sensor"))] += 1
        self.stats["group_counts"][str(meta.get("group"))] += 1
        self.stats["pathology_counts"][str(meta.get("pathologyKey"))] += 1

        for num_key, stat_min, stat_max in (("height", "height_min", "height_max"),
                                            ("age", "age_min", "age_max")):
            val = meta.get(num_key)
            if isinstance(val, (int, float)):
                cur_min = self.stats[stat_min]
                cur_max = self.stats[stat_max]
                self.stats[stat_min] = val if cur_min is None else min(cur_min, val)
                self.stats[stat_max] = val if cur_max is None else max(cur_max, val)

        self.stats["tug_values"][str(meta.get("TUG"))] += 1

        # U-turn boundaries
        ub = meta.get("uturnBoundaries")
        if not (isinstance(ub, (list, tuple)) and len(ub) == 2 and all(isinstance(v, (int, float)) for v in ub)):
            self.add_issue(f"{trial_id}: bad uturnBoundaries {ub!r}")
            self.stats["uturn_errors"] += 1
        else:
            if not (0 <= ub[0] < ub[1]):
                self.add_issue(f"{trial_id}: uturn boundaries not increasing {ub!r}")
                self.stats["uturn_errors"] += 1
            self.stats["max_event_sample"] = max(self.stats["max_event_sample"], int(ub[1]))

        # gait events
        for side in ("leftGaitEvents", "rightGaitEvents"):
            events = meta.get(side)
            if not isinstance(events, list):
                self.add_issue(f"{trial_id}: {side} not a list ({type(events).__name__})")
                continue
            last = -1
            for i, pair in enumerate(events):
                self.stats["event_pairs_total"] += 1
                ok = (isinstance(pair, (list, tuple)) and len(pair) == 2
                      and all(isinstance(v, (int, float)) for v in pair))
                if not ok:
                    self.stats["event_pair_errors"] += 1
                    self.add_issue(f"{trial_id}: {side}[{i}] bad pair {pair!r}")
                    continue
                to, hs = pair
                if not (0 <= to < hs):
                    self.stats["event_pair_errors"] += 1
                    self.add_issue(f"{trial_id}: {side}[{i}] expected toe_off < heel_strike, got {pair!r}")
                if to <= last:
                    self.stats["event_pair_errors"] += 1
                    self.add_issue(f"{trial_id}: {side}[{i}] non-increasing toe_off {to} <= {last}")
                last = to
                self.stats["max_event_sample"] = max(self.stats["max_event_sample"], int(hs))

    # -------------------------------------------------------------- samples
    def audit_sample_trial(self, trial_dir: Path) -> dict:
        trial_id = trial_dir.name
        out: dict = {"trial_id": trial_id, "files": {}}
        for s in SENSORS:
            p = trial_dir / f"{trial_id}_raw_data_{s}.txt"
            if p.exists():
                out["files"]["raw_" + s] = self.audit_raw_file(p)
        proc = next((p for p in trial_dir.iterdir() if "processed" in p.name.lower()), None)
        if proc:
            out["files"]["processed"] = self.audit_processed_file(proc)
        self.sample_reports.append(out)
        return out

    def _read_numeric(self, path: Path, max_rows: int | None = None):
        with open(path, encoding="utf-8-sig", newline="") as f:
            header = f.readline().rstrip("\n\r").split("\t")
            rows = []
            for i, line in enumerate(f):
                if max_rows is not None and i >= max_rows:
                    break
                parts = line.rstrip("\n\r").split("\t")
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    return header, rows, f"non-numeric row {i + 2}"
        return header, rows, None

    def audit_raw_file(self, path: Path) -> dict:
        info: dict = {"name": path.name, "size": path.stat().st_size}
        header, rows, err = self._read_numeric(path)
        info["n_columns"] = len(header)
        info["header_ok"] = header == RAW_COLUMNS
        if err:
            info["parse_error"] = err
            self.add_issue(f"{path.name}: {err}")
        if header != RAW_COLUMNS:
            self.add_warning(f"{path.name}: header differs: {header}")
        if rows:
            pc = [r[0] for r in rows]
            steps = [b - a for a, b in zip(pc, pc[1:])]
            info["packet_start"] = pc[0]
            info["packet_end"] = pc[-1]
            info["median_step"] = statistics.median(steps) if steps else None
            info["n_gaps"] = sum(1 for d in steps if d > 1)
            info["n_backwards"] = sum(1 for d in steps if d < 0)
            info["max_step"] = max(steps) if steps else None
            info["n_rows"] = len(rows)
            # still-phase acceleration norm: first 200 samples (2 s at 100 Hz)
            still = rows[:200]
            norms = [(r[1] ** 2 + r[2] ** 2 + r[3] ** 2) ** 0.5 for r in still]
            info["still_acc_norm_mean"] = sum(norms) / len(norms) if norms else None
            if norms:
                mean_norm = info["still_acc_norm_mean"]
                if not (8.5 <= mean_norm <= 11.5):
                    self.add_warning(f"{path.name}: still acc norm {mean_norm:.2f} m/s2 (expected ~9.8)")
            # gyro magnitude
            gyro = [(r[4] ** 2 + r[5] ** 2 + r[6] ** 2) ** 0.5 for r in rows]
            info["gyro_max"] = max(gyro) if gyro else None
            info["gyro_median"] = statistics.median(gyro) if gyro else None
            if info["gyro_max"] is not None and info["gyro_max"] > 50:
                self.add_warning(f"{path.name}: gyro max {info['gyro_max']:.1f} (check deg/s vs rad/s)")
        return info

    def audit_processed_file(self, path: Path) -> dict:
        info: dict = {"name": path.name, "size": path.stat().st_size}
        header, rows, err = self._read_numeric(path)
        info["n_columns"] = len(header)
        info["header_ok"] = header == PROCESSED_COLUMNS
        if err:
            info["parse_error"] = err
            self.add_issue(f"{path.name}: {err}")
        if header != PROCESSED_COLUMNS:
            self.add_warning(f"{path.name}: processed header differs (n={len(header)})")
            info["missing_columns"] = [c for c in PROCESSED_COLUMNS if c not in header]
            info["extra_columns"] = [c for c in header if c not in PROCESSED_COLUMNS]
        if rows:
            pc = [r[0] for r in rows]
            steps = [b - a for a, b in zip(pc, pc[1:])]
            info["packet_start"] = pc[0]
            info["packet_end"] = pc[-1]
            info["n_rows"] = len(rows)
            info["median_step"] = statistics.median(steps) if steps else None
            info["n_gaps"] = sum(1 for d in steps if d > 1)
            info["n_backwards"] = sum(1 for d in steps if d < 0)
            info["max_step"] = max(steps) if steps else None
        return info

    # --------------------------------------------------------------- report
    def summary(self) -> dict:
        s = dict(self.stats)
        s["subjects_per_cohort"] = {k: len(v) for k, v in self.stats["subjects_per_cohort"].items()}
        s["trials_per_subject_min"] = min(self.stats["trials_per_subject"].values()) if self.stats["trials_per_subject"] else None
        s["trials_per_subject_max"] = max(self.stats["trials_per_subject"].values()) if self.stats["trials_per_subject"] else None
        s["trials_per_subject_median"] = statistics.median(self.stats["trials_per_subject"].values()) if self.stats["trials_per_subject"] else None
        s["issues_count"] = len(self.issues)
        s["warnings_count"] = len(self.warnings)
        s["issues"] = self.issues[:200]
        s["warnings"] = self.warnings[:200]
        return s


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset").resolve()
    if not root.is_dir():
        print(f"ERROR: dataset root not found: {root}")
        return 2

    audit = Audit(root)
    trials = audit.walk()

    # structural + meta audit for every trial
    for trial_dir in trials:
        audit.audit_trial(trial_dir)

    # content audit: one sample trial per cohort (first trial of first subject)
    sample_trials = []
    seen = set()
    for trial_dir in trials:
        cohort = trial_dir.parents[1].name
        if cohort not in seen:
            seen.add(cohort)
            sample_trials.append(trial_dir)
    for trial_dir in sample_trials:
        audit.audit_sample_trial(trial_dir)

    summary = audit.summary()
    report = {"root": str(root), "summary": summary, "samples": audit.sample_reports}
    out_path = Path(__file__).resolve().parents[1] / "data" / "metadata" / "audit_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    # console summary
    print("=" * 70)
    print("DATASET AUDIT")
    print("=" * 70)
    print(f"root: {root}")
    print(f"trials: {summary['trial_count']}  subjects: {summary['subject_count']}  files: {summary['file_count']}  bytes: {summary['total_bytes']:,}")
    print("cohorts (subjects / trials):")
    for c in sorted(EXPECTED_SUBJECTS):
        n_sub = summary["subjects_per_cohort"].get(c, 0)
        n_tri = summary["cohort_trials"].get(c, 0)
        flag = "" if (n_sub == EXPECTED_SUBJECTS[c] and n_tri == EXPECTED_TRIALS[c]) else "  <-- MISMATCH"
        print(f"  {c:5s} {n_sub:3d} / {n_tri:4d}  (expected {EXPECTED_SUBJECTS[c]:3d} / {EXPECTED_TRIALS[c]:4d}){flag}")
    print(f"trials per subject: min={summary['trials_per_subject_min']} max={summary['trials_per_subject_max']} median={summary['trials_per_subject_median']}")
    print(f"file kinds: {dict(summary['file_kind_counts'])}")
    print(f"sensors: {dict(summary['sensor_counts'])}")
    print(f"freq: {dict(summary['freq_counts'])}")
    print(f"groups: {dict(summary['group_counts'])}")
    print(f"processed name variants: {dict(summary['processed_name_variants'])}")
    print(f"height range: {summary['height_min']} .. {summary['height_max']}")
    print(f"age range: {summary['age_min']} .. {summary['age_max']}")
    print(f"TUG values: {dict(summary['tug_values'])}")
    print(f"event pairs: {summary['event_pairs_total']}  bad pairs: {summary['event_pair_errors']}  max event sample: {summary['max_event_sample']}")
    print(f"U-turn errors: {summary['uturn_errors']}")
    print(f"ISSUES: {summary['issues_count']}   WARNINGS: {summary['warnings_count']}")
    for msg in summary["issues"][:30]:
        print("  ISSUE:", msg)
    for msg in summary["warnings"][:30]:
        print("  WARN :", msg)
    print("=" * 70)
    print(f"report written: {out_path}")

    # sample content summary
    print("\nSAMPLE CONTENT CHECKS")
    for sample in audit.sample_reports:
        print(f"\n{sample['trial_id']}")
        for key, info in sample["files"].items():
            print(f"  {key}: {info}")

    return 0 if summary["issues_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
