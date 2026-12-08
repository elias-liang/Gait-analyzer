"""Data-quality labelling for the Clinical Gait Signals dataset.

Produces two tables under ``data/processed/quality/``:

* ``quality_labels.csv``  — one row per quality event/interval
* ``quality_summary.csv`` — one row per trial (counts and durations)

Quality events
--------------
``packet_loss``
    Gap in the unwrapped raw ``PacketCounter`` of one sensor (missing packets).
``sensor_zero``
    All 9 raw signal columns are exactly zero (sensor disconnected / not worn).
``stationary``
    Processed ``FreeAcc`` and ``Gyr`` are near zero for all available sensors
    for at least ``min_stationary_s`` seconds.
``uturn``
    U-turn interval from ``meta.json`` (algorithm-generated reference).
``processed_partial``
    Processed file has rows with one or more sensor blocks missing (the
    official tail padding, or a mid-trial sensor drop).

Time bases
----------
Raw labels use ``time_base='raw:<sensor>'``; sample indices and seconds are
relative to the first packet of that sensor.  Processed labels use
``time_base='processed'``; sample indices and seconds are relative to the
processed 0-based 100 Hz grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import (
    SENSORS,
    Trial,
    iter_trials,
    load_trial,
    packet_gaps,
    zero_sensor_intervals,
)

QUALITY_COLUMNS = [
    "schema_version",
    "trial_id",
    "subject_id",
    "cohort",
    "group",
    "sensor",
    "event_type",
    "start_sample",
    "end_sample",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "time_base",
    "method",
    "severity",
    "note",
]

SCHEMA_VERSION = "v1"


def intervals_from_mask(mask: pd.Series | np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` runs of True with length >= min_len."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0:
        return []
    padded = np.concatenate(([False], arr, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_len]


def detect_stationary(
    processed: pd.DataFrame,
    freq: float = 100.0,
    acc_thresh: float = 1.0,
    gyro_thresh: float = 0.5,
    min_stationary_s: float = 0.5,
    smooth_window: int = 5,
    smooth_fraction: float = 0.8,
    sensors: tuple[str, ...] = ("LB", "LF", "RF"),
) -> pd.DataFrame:
    """Detect quiet-standing intervals from processed FreeAcc/Gyr.

    A sample is stationary when, for every *available* selected sensor, both
    the FreeAcc norm and the Gyr norm are below threshold.  A short rolling
    majority filter removes single-sample glitches.

    The head sensor is excluded by default: it can wobble while the subject
    is standing, which would otherwise suppress valid standing intervals.
    """
    n = len(processed)
    if n == 0:
        return pd.DataFrame(columns=["start_sample", "end_sample", "n_samples", "duration_s"])

    stationary_per_sensor = []
    valid_per_sensor = []
    for sensor in sensors:
        fa_cols = [f"{sensor}_FreeAcc_{axis}" for axis in "XYZ"]
        gy_cols = [f"{sensor}_Gyr_{axis}" for axis in "XYZ"]
        fa = processed[fa_cols].to_numpy(dtype=float)
        gy = processed[gy_cols].to_numpy(dtype=float)
        valid = ~(np.isnan(fa).any(axis=1) | np.isnan(gy).any(axis=1))
        fa_norm = np.linalg.norm(np.nan_to_num(fa, nan=np.inf), axis=1)
        gy_norm = np.linalg.norm(np.nan_to_num(gy, nan=np.inf), axis=1)
        stationary_per_sensor.append((fa_norm < acc_thresh) & (gy_norm < gyro_thresh) & valid)
        valid_per_sensor.append(valid)

    stationary = np.vstack(stationary_per_sensor)
    valid = np.vstack(valid_per_sensor)
    any_valid = valid.any(axis=0)
    # Missing sensors are ignored; all available sensors must be quiet.
    all_stationary = np.where(valid, stationary, True).all(axis=0) & any_valid
    mask = pd.Series(all_stationary, dtype="boolean").astype(float)
    if smooth_window > 1:
        mask = mask.rolling(window=smooth_window, center=True, min_periods=1).mean()
    quiet = (mask >= smooth_fraction).to_numpy()

    min_len = max(1, int(round(min_stationary_s * freq)))
    rows = []
    for start, end in intervals_from_mask(quiet, min_len=min_len):
        rows.append(
            {
                "start_sample": start,
                "end_sample": end,
                "n_samples": end - start + 1,
                "duration_s": (end - start + 1) / float(freq),
            }
        )
    return pd.DataFrame(rows, columns=["start_sample", "end_sample", "n_samples", "duration_s"])


def _missing_sensors_for_run(processed: pd.DataFrame, start: int, end: int) -> list[str]:
    missing = []
    for sensor in SENSORS:
        cols = [
            f"{sensor}_{signal}_{axis}"
            for signal in ("Acc", "FreeAcc", "Gyr")
            for axis in "XYZ"
        ]
        block = processed.iloc[start : end + 1][cols]
        if block.isna().any().any():
            missing.append(sensor)
    return missing


def detect_processed_partial(
    processed: pd.DataFrame,
    freq: float = 100.0,
) -> pd.DataFrame:
    """Contiguous runs of rows with one or more missing sensor blocks."""
    if "is_partial" not in processed:
        return pd.DataFrame(columns=["start_sample", "end_sample", "n_samples", "duration_s", "missing_sensors"])
    rows = []
    for start, end in intervals_from_mask(processed["is_partial"].to_numpy(), min_len=1):
        missing = _missing_sensors_for_run(processed, start, end)
        rows.append(
            {
                "start_sample": start,
                "end_sample": end,
                "n_samples": end - start + 1,
                "duration_s": (end - start + 1) / float(freq),
                "missing_sensors": ",".join(missing),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["start_sample", "end_sample", "n_samples", "duration_s", "missing_sensors"],
    )


def _make_label(
    trial: Trial,
    *,
    sensor: str,
    event_type: str,
    start_sample: int,
    end_sample: int,
    start_time_s: float,
    end_time_s: float,
    time_base: str,
    method: str,
    severity: str,
    note: str = "",
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "trial_id": trial.trial_id,
        "subject_id": trial.subject_id,
        "cohort": trial.cohort,
        "group": trial.group,
        "sensor": sensor,
        "event_type": event_type,
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "start_time_s": round(float(start_time_s), 6),
        "end_time_s": round(float(end_time_s), 6),
        "duration_s": round(float(end_time_s) - float(start_time_s), 6),
        "time_base": time_base,
        "method": method,
        "severity": severity,
        "note": note,
    }


def labels_for_trial(
    trial: Trial,
    min_stationary_s: float = 0.5,
    acc_thresh: float = 1.0,
    gyro_thresh: float = 0.5,
) -> list[dict]:
    """Build all quality labels for one loaded trial."""
    freq = trial.freq
    labels: list[dict] = []

    # raw: packet loss
    for sensor, df in trial.raw.items():
        gaps = packet_gaps(df, sensor)
        if len(gaps):
            t = df["t_sec"].to_numpy(dtype=float)
            for row in gaps.itertuples(index=False):
                labels.append(
                    _make_label(
                        trial,
                        sensor=sensor,
                        event_type="packet_loss",
                        start_sample=row.gap_start_sample,
                        end_sample=row.gap_end_sample,
                        start_time_s=float(t[row.gap_start_sample]),
                        end_time_s=float(t[row.gap_end_sample]),
                        time_base=f"raw:{sensor}",
                        method="packet_counter_gap",
                        severity="warning",
                        note=f"{int(row.missing_samples)} missing samples",
                    )
                )

    # raw: all-zero sensor
    for sensor, df in trial.raw.items():
        zeros = zero_sensor_intervals(df, sensor)
        if len(zeros):
            t = df["t_sec"].to_numpy(dtype=float)
            for row in zeros.itertuples(index=False):
                labels.append(
                    _make_label(
                        trial,
                        sensor=sensor,
                        event_type="sensor_zero",
                        start_sample=row.start_sample,
                        end_sample=row.end_sample,
                        start_time_s=float(t[row.start_sample]),
                        end_time_s=float(t[row.end_sample]),
                        time_base=f"raw:{sensor}",
                        method="all_zero",
                        severity="error",
                        note="all 9 raw signal columns are zero",
                    )
                )

    # processed: stationary
    stationary = detect_stationary(
        trial.processed,
        freq=freq,
        acc_thresh=acc_thresh,
        gyro_thresh=gyro_thresh,
        min_stationary_s=min_stationary_s,
    )
    t_proc = trial.processed["t_sec"].to_numpy(dtype=float)
    for row in stationary.itertuples(index=False):
        labels.append(
            _make_label(
                trial,
                sensor="multiple",
                event_type="stationary",
                start_sample=row.start_sample,
                end_sample=row.end_sample,
                start_time_s=float(t_proc[row.start_sample]),
                end_time_s=float(t_proc[row.end_sample]),
                time_base="processed",
                method="free_acc_gyro_threshold",
                severity="info",
                note=f"acc<{acc_thresh}, gyro<{gyro_thresh} (LB/LF/RF)",
            )
        )

    # processed: partial rows / official tail padding
    partial = detect_processed_partial(trial.processed, freq=freq)
    for row in partial.itertuples(index=False):
        labels.append(
            _make_label(
                trial,
                sensor=row.missing_sensors if row.missing_sensors else "multiple",
                event_type="processed_partial",
                start_sample=row.start_sample,
                end_sample=row.end_sample,
                start_time_s=float(t_proc[row.start_sample]),
                end_time_s=float(t_proc[row.end_sample]),
                time_base="processed",
                method="processed_nan",
                severity="warning",
                note=f"missing blocks: {row.missing_sensors or 'unknown'}",
            )
        )

    # meta: U-turn
    ub = trial.meta.get("uturnBoundaries")
    if isinstance(ub, (list, tuple)) and len(ub) == 2:
        start, end = int(ub[0]), int(ub[1])
        if 0 <= start < end < len(t_proc):
            labels.append(
                _make_label(
                    trial,
                    sensor="multiple",
                    event_type="uturn",
                    start_sample=start,
                    end_sample=end,
                    start_time_s=float(t_proc[start]),
                    end_time_s=float(t_proc[end]),
                    time_base="processed",
                    method="meta_uturn",
                    severity="info",
                    note="algorithm-generated U-turn boundaries from meta.json",
                )
            )

    return labels


def build_quality_labels(
    base_path: str | Path,
    output_dir: str | Path = "data/processed/quality",
    min_stationary_s: float = 0.5,
    acc_thresh: float = 1.0,
    gyro_thresh: float = 0.5,
    limit: int | None = None,
    progress_every: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Iterate all trials, write quality_labels.csv and quality_summary.csv."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_labels: list[dict] = []
    summary_rows: list[dict] = []
    failures: list[tuple[str, str]] = []

    for i, paths in enumerate(iter_trials(base_path), start=1):
        if limit is not None and i > limit:
            break
        try:
            trial = load_trial(base_path, paths.trial_id)
            labels = labels_for_trial(
                trial,
                min_stationary_s=min_stationary_s,
                acc_thresh=acc_thresh,
                gyro_thresh=gyro_thresh,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append((paths.trial_id, repr(exc)))
            print(f"  FAILED {paths.trial_id}: {exc}", flush=True)
            continue
        all_labels.extend(labels)

        df = pd.DataFrame(labels, columns=QUALITY_COLUMNS)
        packet = df[df["event_type"] == "packet_loss"]
        zero = df[df["event_type"] == "sensor_zero"]
        stationary = df[df["event_type"] == "stationary"]
        uturn = df[df["event_type"] == "uturn"]
        partial = df[df["event_type"] == "processed_partial"]
        summary_rows.append(
            {
                "trial_id": trial.trial_id,
                "subject_id": trial.subject_id,
                "cohort": trial.cohort,
                "group": trial.group,
                "device": trial.sensor,
                "freq": trial.freq,
                "n_packet_loss_intervals": int(len(packet)),
                "missing_samples_total": int(packet["note"].str.extract(r"(\d+)")[0].astype(float).sum())
                if len(packet) else 0,
                "n_zero_sensor_intervals": int(len(zero)),
                "zero_sensor_types": ",".join(sorted(set(zero["sensor"]))) if len(zero) else "",
                "n_stationary_intervals": int(len(stationary)),
                "stationary_duration_s": round(float(stationary["duration_s"].sum()), 6) if len(stationary) else 0.0,
                "uturn_start_s": round(float(uturn["start_time_s"].iloc[0]), 6) if len(uturn) else None,
                "uturn_duration_s": round(float(uturn["duration_s"].iloc[0]), 6) if len(uturn) else None,
                "n_processed_partial_intervals": int(len(partial)),
                "processed_partial_rows": int(trial.processed["is_partial"].sum()),
                "processed_rows": int(len(trial.processed)),
            }
        )
        if progress_every and i % progress_every == 0:
            print(f"  processed {i} trials...", flush=True)

    labels_df = pd.DataFrame(all_labels, columns=QUALITY_COLUMNS)
    summary_df = pd.DataFrame(summary_rows)
    labels_path = out_dir / "quality_labels.csv"
    summary_path = out_dir / "quality_summary.csv"
    labels_df.to_csv(labels_path, index=False, encoding="utf-8")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"labels: {len(labels_df)} rows -> {labels_path}")
    print(f"summary: {len(summary_df)} rows -> {summary_path}")
    print("event counts:")
    print(labels_df["event_type"].value_counts().to_string())
    if failures:
        fail_path = out_dir / "quality_failures.csv"
        pd.DataFrame(failures, columns=["trial_id", "error"]).to_csv(
            fail_path, index=False, encoding="utf-8"
        )
        print(f"FAILURES: {len(failures)} -> {fail_path}")
    return labels_df, summary_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Build quality labels for all trials.")
    parser.add_argument("--base", default="data/raw/dataset")
    parser.add_argument("--output-dir", default="data/processed/quality")
    parser.add_argument("--min-stationary-s", type=float, default=0.5)
    parser.add_argument("--acc-thresh", type=float, default=1.0)
    parser.add_argument("--gyro-thresh", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    build_quality_labels(
        base_path=args.base,
        output_dir=args.output_dir,
        min_stationary_s=args.min_stationary_s,
        acc_thresh=args.acc_thresh,
        gyro_thresh=args.gyro_thresh,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
