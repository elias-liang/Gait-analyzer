"""Uniform loader for the Clinical Gait Signals dataset.

The dataset has two layers with *different* sensor frames:

* ``raw`` files (one per sensor): manufacturer / wearing frame.
* ``processed`` file (one per trial): officially homogenised frame, already
  interpolated and filtered.

Do **not** assume ``raw Acc_X`` and ``processed {S}_Acc_X`` are the same
physical axis.  Use ``processed`` for axis-dependent analysis (gait events,
sagittal angular velocity, trunk yaw, symmetry) and ``raw`` for data-quality
checks (missing packets, stationary segments, all-zero sensors).

Expected layout::

    <base>/healthy|ortho|neuro/<cohort>/<subject>/<trial>/
        <trial>_raw_data_{HE,LB,LF,RF}.txt
        <trial>_processed_data.txt
        <trial>_meta.json
        <trial>_plot.png

``base`` may be either the dataset root (``data/raw/dataset``) or its ``data``
sub-directory (``data/raw/dataset/data``).

Typical use::

    from gait.data_loader import load_trial, iter_trials

    trial = load_trial("data/raw/dataset", "HS_1_1")
    trial.meta["sensor"]          # 'MTw Awinda XSens'
    trial.raw["LF"].head()        # raw left-foot DataFrame
    trial.processed.head()        # 37-channel processed DataFrame

    for paths in iter_trials("data/raw/dataset"):
        ...
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

GROUPS = ("healthy", "ortho", "neuro")
SENSORS = ("HE", "LB", "LF", "RF")
PROCESSED_SIGNALS = ("Acc", "FreeAcc", "Gyr")
XSENS_COUNTER_PERIOD = 65536.0

RAW_COLUMNS = ["PacketCounter", "Acc_X", "Acc_Y", "Acc_Z",
               "Gyr_X", "Gyr_Y", "Gyr_Z", "Mag_X", "Mag_Y", "Mag_Z"]

PROCESSED_COLUMNS = ["PacketCounter"] + [
    f"{sensor}_{signal}_{axis}"
    for sensor in SENSORS
    for signal in PROCESSED_SIGNALS
    for axis in ("X", "Y", "Z")
]

PROCESSED_SIGNAL_COLUMNS = PROCESSED_COLUMNS[1:]


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TrialPaths:
    """File paths belonging to one trial."""

    trial_id: str
    trial_dir: Path
    meta: Path
    raw: dict[str, Path]
    processed: Path
    plot: Path | None


def _normalise_base(base_path: str | Path) -> Path:
    """Accept either the dataset root or its ``data`` sub-directory."""
    path = Path(base_path)
    if (path / "data" / "healthy").is_dir():
        return path / "data"
    if (path / "healthy").is_dir():
        return path
    raise FileNotFoundError(
        f"{path} does not look like the dataset root or its 'data' directory"
    )


def _trial_id_parts(trial_id: str) -> tuple[str, str]:
    parts = trial_id.split("_")
    if len(parts) != 3:
        raise ValueError(f"trial_id must look like 'HS_1_3', got {trial_id!r}")
    return parts[0], f"{parts[0]}_{parts[1]}"


def find_trial(base_path: str | Path, trial_id: str) -> TrialPaths:
    """Locate one trial by its official ID (e.g. ``HS_1_3``)."""
    base = _normalise_base(base_path)
    cohort, subject = _trial_id_parts(trial_id)
    matches = sorted(base.glob(f"*/{cohort}/{subject}/{trial_id}"))
    matches = [p for p in matches if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"trial {trial_id!r} not found under {base}")
    if len(matches) > 1:
        raise RuntimeError(f"trial {trial_id!r} is ambiguous: {matches}")

    trial_dir = matches[0]
    raw = {
        sensor: trial_dir / f"{trial_id}_raw_data_{sensor}.txt"
        for sensor in SENSORS
    }
    missing = [s for s, p in raw.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{trial_id}: missing raw files for {missing}")

    processed = trial_dir / f"{trial_id}_processed_data.txt"
    if not processed.exists():
        # The paper has one textual variant; stay robust.
        candidates = sorted(trial_dir.glob("*processed*.txt"))
        if not candidates:
            raise FileNotFoundError(f"{trial_id}: no processed file")
        processed = candidates[0]

    return TrialPaths(
        trial_id=trial_id,
        trial_dir=trial_dir,
        meta=trial_dir / f"{trial_id}_meta.json",
        raw=raw,
        processed=processed,
        plot=trial_dir / f"{trial_id}_plot.png",
    )


def iter_trials(base_path: str | Path) -> Iterator[TrialPaths]:
    """Yield every trial in dataset order (group, cohort, subject, trial)."""
    base = _normalise_base(base_path)
    for group in GROUPS:
        group_dir = base / group
        if not group_dir.is_dir():
            continue
        for cohort_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            for subject_dir in sorted(p for p in cohort_dir.iterdir() if p.is_dir()):
                for trial_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                    trial_id = trial_dir.name
                    raw = {
                        sensor: trial_dir / f"{trial_id}_raw_data_{sensor}.txt"
                        for sensor in SENSORS
                    }
                    processed = trial_dir / f"{trial_id}_processed_data.txt"
                    if not processed.exists():
                        candidates = sorted(trial_dir.glob("*processed*.txt"))
                        if not candidates:
                            continue
                        processed = candidates[0]
                    yield TrialPaths(
                        trial_id=trial_id,
                        trial_dir=trial_dir,
                        meta=trial_dir / f"{trial_id}_meta.json",
                        raw=raw,
                        processed=processed,
                        plot=trial_dir / f"{trial_id}_plot.png",
                    )


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_meta(paths: TrialPaths) -> dict:
    with open(paths.meta, encoding="utf-8-sig") as handle:
        return json.load(handle)


def _validate_columns(df: pd.DataFrame, expected: list[str], source: Path) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")
    extra = [c for c in df.columns if c not in expected]
    if extra:
        raise ValueError(f"{source}: unexpected extra columns {extra}")


def _packet_counter(df: pd.DataFrame) -> pd.Series:
    """Prefer the unwrapped counter; fall back to the raw column."""
    if "packet_counter_unwrapped" in df.columns:
        return df["packet_counter_unwrapped"].astype(float)
    return df["PacketCounter"].astype(float)


def load_raw_sensor(path: Path, sensor: str, freq: float = 100.0) -> pd.DataFrame:
    """Load one raw sensor file and add derived time/counter columns.

    Added columns:

    * ``sensor``, ``sample_idx``
    * ``t_sec``: relative to the first **unwrapped** PacketCounter
    * ``packet_counter_unwrapped``: XSens 16-bit counter unwrapped by adding
      65536 at each negative jump.  ``PacketCounter`` itself is preserved as
      the original raw value.

    Gaps are intentionally preserved; never replace time by row index.
    """
    if sensor not in SENSORS:
        raise ValueError(f"unknown sensor {sensor!r}; expected one of {SENSORS}")
    df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    _validate_columns(df, RAW_COLUMNS, path)
    df = df.copy()
    df.insert(0, "sensor", sensor)
    df.insert(1, "sample_idx", np.arange(len(df), dtype=np.int64))
    packet_raw = df["PacketCounter"].astype(float)
    # XSens counters are 16-bit and wrap at 65535; TechnoConcept counters do
    # not wrap (they are floats starting at 0).
    # A 16-bit wrap is a jump of roughly -65535; ignore tiny float noise.
    negative = (packet_raw.diff() < -1.0).cumsum().astype(float)
    packet_unwrapped = packet_raw + negative * XSENS_COUNTER_PERIOD
    df.insert(
        df.columns.get_loc("PacketCounter") + 1,
        "packet_counter_unwrapped",
        packet_unwrapped,
    )
    df.insert(
        2,
        "t_sec",
        (packet_unwrapped - packet_unwrapped.iloc[0]) / float(freq)
        if len(df) else np.nan,
    )
    return df


def load_raw_trial(paths: TrialPaths, freq: float = 100.0) -> dict[str, pd.DataFrame]:
    return {
        sensor: load_raw_sensor(path, sensor, freq=freq)
        for sensor, path in paths.raw.items()
    }


def load_processed(path: Path, freq: float = 100.0) -> pd.DataFrame:
    """Load the processed file.

    Empty fields (the official tail padding) become ``NaN``.  The returned
    frame keeps the official 37 columns and adds:

    * ``sample_idx``: 0-based row index (regular 100 Hz grid)
    * ``t_sec``: ``sample_idx / freq``
    * ``is_partial``: at least one of the 36 signal columns is NaN
    * ``is_empty``: all 36 signal columns are NaN
    """
    df = pd.read_csv(path, sep="\t", encoding="utf-8-sig")
    _validate_columns(df, PROCESSED_COLUMNS, path)
    df = df.copy()
    df.insert(0, "sample_idx", np.arange(len(df), dtype=np.int64))
    df.insert(1, "t_sec", df["sample_idx"] / float(freq))
    valid = df[PROCESSED_SIGNAL_COLUMNS].notna().sum(axis=1)
    df["is_partial"] = valid < len(PROCESSED_SIGNAL_COLUMNS)
    df["is_empty"] = valid == 0
    return df


def align_raw_sensors(
    trial: Trial,
    freq: float | None = None,
    max_gap_s: float = 1.5,
) -> pd.DataFrame:
    """Merge the four raw sensors onto one common 100 Hz time axis.

    Time base: ``t_sec`` is relative to the **earliest first PacketCounter**
    across the four raw files.  This is intentionally different from
    ``trial.raw[s]["t_sec"]``, which is relative to each sensor's own first
    packet.  For the 23 XSens trials whose sensors start a few samples apart,
    the later sensors have ``{s}_is_outside=True`` before their first sample.

    Interpolation: linear between bracketing raw samples.  A gap longer than
    ``max_gap_s`` (default 1.5 s, matching the official preprocessing rule) is
    **not** interpolated; it is left as NaN and flagged
    ``{s}_is_long_gap=True``.  Shorter gaps are filled and flagged
    ``{s}_is_interpolated=True``.

    Returns a wide DataFrame with:
    ``sample_idx, t_sec``, 9 channels × 4 sensors, and three flags per sensor:
    ``{s}_is_interpolated``, ``{s}_is_long_gap``, ``{s}_is_outside``.
    """
    freq = float(freq or trial.freq)
    first_pc = {
        sensor: float(_packet_counter(df).iloc[0])
        for sensor, df in trial.raw.items()
    }
    last_pc = {
        sensor: float(_packet_counter(df).iloc[-1])
        for sensor, df in trial.raw.items()
    }
    global_start = min(first_pc.values())
    global_end = max(last_pc.values())
    # PacketCounter is a sample counter (100 counts per second), not seconds.
    n_samples = int(round(global_end - global_start)) + 1
    t_grid = np.arange(n_samples, dtype=float) / freq

    out = pd.DataFrame(
        {"sample_idx": np.arange(n_samples, dtype=np.int64), "t_sec": t_grid}
    )
    signal_cols = ["Acc_X", "Acc_Y", "Acc_Z",
                   "Gyr_X", "Gyr_Y", "Gyr_Z",
                   "Mag_X", "Mag_Y", "Mag_Z"]

    for sensor, df in trial.raw.items():
        t = ((_packet_counter(df) - global_start) / freq).to_numpy()
        values = df[signal_cols].to_numpy(dtype=float)

        idx = np.searchsorted(t, t_grid, side="left")
        inside = (t_grid >= t[0]) & (t_grid <= t[-1])
        idx_exact = np.clip(idx, 0, len(t) - 1)
        exact = inside & np.isclose(t_grid, t[idx_exact], rtol=0.0, atol=1e-6)

        idx_right = np.clip(idx, 1, len(t) - 1)
        idx_left = idx_right - 1
        left_t = t[idx_left]
        right_t = t[idx_right]
        gap = right_t - left_t

        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(gap > 0, (t_grid - left_t) / gap, 0.0)
        interpolated_values = (
            values[idx_left] * (1.0 - weight[:, None])
            + values[idx_right] * weight[:, None]
        )
        interpolated_values = np.where(exact[:, None], values[idx_exact], interpolated_values)

        long_gap = inside & (gap > float(max_gap_s) + 1e-9)
        interpolated_values[long_gap] = np.nan
        interpolated_values[~inside] = np.nan

        for j, col in enumerate(signal_cols):
            out[f"{sensor}_{col}"] = interpolated_values[:, j]
        out[f"{sensor}_is_interpolated"] = inside & (~exact) & (~long_gap)
        out[f"{sensor}_is_long_gap"] = long_gap
        out[f"{sensor}_is_outside"] = ~inside

    return out


@dataclass
class Trial:
    """One loaded trial."""

    paths: TrialPaths
    meta: dict
    raw: dict[str, pd.DataFrame]
    processed: pd.DataFrame

    @property
    def trial_id(self) -> str:
        return self.paths.trial_id

    @property
    def subject_id(self) -> str:
        return str(self.meta.get("subject", self.paths.trial_id.rsplit("_", 1)[0]))

    @property
    def cohort(self) -> str:
        return str(self.meta.get("pathologyKey", ""))

    @property
    def group(self) -> str:
        return str(self.meta.get("group", ""))

    @property
    def sensor(self) -> str:
        return str(self.meta.get("sensor", ""))

    @property
    def freq(self) -> float:
        return float(self.meta.get("freq", 100.0))


def load_trial(base_path: str | Path, trial_id: str) -> Trial:
    """Load meta, raw sensors and processed data for one trial."""
    paths = find_trial(base_path, trial_id)
    meta = load_meta(paths)
    freq = float(meta.get("freq", 100.0))
    if freq <= 0:
        raise ValueError(f"{trial_id}: invalid freq {freq!r}")
    raw = load_raw_trial(paths, freq=freq)
    processed = load_processed(paths.processed, freq=freq)
    return Trial(paths=paths, meta=meta, raw=raw, processed=processed)


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def unit_check_table(trial: Trial, still_seconds: float = 2.0) -> pd.DataFrame:
    """Per-sensor still-phase acceleration/gyro magnitudes.

    The paper reports a still-phase acceleration magnitude of 9.95 ± 0.35 m/s².
    A value near 1 means the file is in g; a gyro magnitude of 100+ suggests
    deg/s instead of rad/s.

    Note: raw values can show sensor bias/scale issues (e.g. some RF sensors
    read ~15 m/s² at rest).  The official preprocessing removes the static
    vector and gyro bias, so ``processed`` ``FreeAcc``/``Gyr`` are near zero
    during the same still phase.  Treat this table as a *raw-layer* quality
    check, not as a verdict on the processed data.
    """
    n = max(1, int(round(still_seconds * trial.freq)))
    rows = []
    for sensor, df in trial.raw.items():
        acc = df[["Acc_X", "Acc_Y", "Acc_Z"]].to_numpy(dtype=float)[:n]
        gyr = df[["Gyr_X", "Gyr_Y", "Gyr_Z"]].to_numpy(dtype=float)[:n]
        acc_norm = np.linalg.norm(acc, axis=1)
        gyr_norm = np.linalg.norm(gyr, axis=1)
        all_gyr = np.linalg.norm(
            df[["Gyr_X", "Gyr_Y", "Gyr_Z"]].to_numpy(dtype=float), axis=1
        )
        rows.append(
            {
                "sensor": sensor,
                "still_acc_norm_mean": float(np.nanmean(acc_norm)),
                "still_gyro_norm_mean": float(np.nanmean(gyr_norm)),
                "gyro_norm_max": float(np.nanmax(all_gyr)),
                "n_still_samples": int(len(acc)),
            }
        )
    return pd.DataFrame(rows).set_index("sensor")


def raw_alignment_table(trial: Trial) -> pd.DataFrame:
    """Start/end PacketCounter and start offsets across the four raw sensors."""
    rows = []
    for sensor, df in trial.raw.items():
        packet = _packet_counter(df)
        rows.append(
            {
                "sensor": sensor,
                "packet_start": float(packet.iloc[0]),
                "packet_end": float(packet.iloc[-1]),
                "n_rows": int(len(df)),
            }
        )
    table = pd.DataFrame(rows).set_index("sensor")
    table["start_offset_samples"] = table["packet_start"] - table["packet_start"].min()
    table["end_spread_samples"] = table["packet_end"].max() - table["packet_end"]
    return table


def event_bounds(trial: Trial) -> dict:
    """Check meta event/U-turn indices against the processed grid."""
    n_rows = len(trial.processed)
    last_event = 0
    event_count = 0
    bad_pairs = 0
    for side in ("leftGaitEvents", "rightGaitEvents"):
        for pair in trial.meta.get(side) or []:
            event_count += 1
            if len(pair) != 2 or pair[0] >= pair[1]:
                bad_pairs += 1
                continue
            last_event = max(last_event, int(pair[1]))
    uturn = trial.meta.get("uturnBoundaries") or [None, None]
    return {
        "processed_rows": n_rows,
        "last_event_sample": last_event,
        "event_pairs": event_count,
        "bad_event_pairs": bad_pairs,
        "uturn_boundaries": tuple(uturn),
        "events_within_processed": last_event <= n_rows - 1,
        "uturn_within_processed": all(
            v is not None and 0 <= int(v) <= n_rows - 1 for v in uturn
        ),
        "partial_rows": int(trial.processed["is_partial"].sum()),
        "empty_rows": int(trial.processed["is_empty"].sum()),
    }


def packet_gaps(df: pd.DataFrame, sensor: str | None = None) -> pd.DataFrame:
    """Return missing-packet intervals for one raw-sensor DataFrame.

    TechnoConcept counters are floats with tiny numerical noise, so the
    difference is rounded before thresholding.
    """
    packet = _packet_counter(df)
    steps = packet.diff().round(6)
    gap_idx = np.flatnonzero(steps.to_numpy() > 1.5)
    rows = []
    for idx in gap_idx:
        prev_pc = float(packet.iloc[idx - 1])
        cur_pc = float(packet.iloc[idx])
        missing = int(round(cur_pc - prev_pc - 1))
        rows.append(
            {
                "sensor": sensor if sensor is not None else df["sensor"].iloc[0],
                "gap_start_sample": int(idx - 1),
                "gap_end_sample": int(idx),
                "missing_samples": missing,
                "gap_duration_s": missing / 100.0,
            }
        )
    return pd.DataFrame(rows)


def zero_sensor_intervals(df: pd.DataFrame, sensor: str | None = None) -> pd.DataFrame:
    """Return runs where all 9 raw signal columns are exactly zero."""
    cols = ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z",
            "Mag_X", "Mag_Y", "Mag_Z"]
    is_zero = (df[cols].to_numpy(dtype=float) == 0.0).all(axis=1)
    rows = []
    start = None
    for i, flag in enumerate(is_zero):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            rows.append(_interval_row(start, i - 1, sensor, df))
            start = None
    if start is not None:
        rows.append(_interval_row(start, len(is_zero) - 1, sensor, df))
    return pd.DataFrame(rows)


def _interval_row(start: int, end: int, sensor: str | None, df: pd.DataFrame) -> dict:
    return {
        "sensor": sensor if sensor is not None else df["sensor"].iloc[0],
        "start_sample": int(start),
        "end_sample": int(end),
        "n_samples": int(end - start + 1),
        "duration_s": (end - start + 1) / 100.0,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_summary(trial: Trial) -> None:
    print("=" * 70)
    print(f"trial: {trial.trial_id}   cohort: {trial.cohort}   group: {trial.group}")
    print(f"subject: {trial.subject_id}   device: {trial.sensor}   freq: {trial.freq}")
    print(f"dir: {trial.paths.trial_dir}")
    print("-" * 70)
    print("raw shapes:", {s: df.shape for s, df in trial.raw.items()})
    print("processed shape:", trial.processed.shape)
    print("-" * 70)
    print("unit check (still phase):")
    print(unit_check_table(trial).to_string())
    print("-" * 70)
    print("raw alignment:")
    print(raw_alignment_table(trial).to_string())
    print("-" * 70)
    print("event bounds:")
    for key, value in event_bounds(trial).items():
        print(f"  {key}: {value}")
    print("-" * 70)
    for sensor, df in trial.raw.items():
        gaps = packet_gaps(df, sensor)
        zeros = zero_sensor_intervals(df, sensor)
        if len(gaps) or len(zeros):
            print(f"{sensor}: gaps={len(gaps)} zero_intervals={len(zeros)}")
    print("=" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="data/raw/dataset",
                        help="dataset root or its data/ sub-directory")
    parser.add_argument("--trial", required=True, help="official trial ID, e.g. HS_1_1")
    args = parser.parse_args()

    trial = load_trial(args.base, args.trial)
    _print_summary(trial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
