"""Run align_raw_sensors() on every trial and report anomalies."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.data_loader import (  # noqa: E402
    Trial,
    align_raw_sensors,
    iter_trials,
    load_meta,
    load_raw_trial,
    raw_alignment_table,
)

BASE = ROOT / "data" / "raw" / "dataset"


def main() -> int:
    failures = []
    n = 0
    total_outside = 0
    total_interp = 0
    total_long = 0
    max_t = 0.0
    wrapped_trials = set()
    total_wraps = 0
    start_mismatch = 0
    end_spread = 0
    for paths in iter_trials(BASE):
        n += 1
        try:
            meta = load_meta(paths)
            freq = float(meta.get("freq", 100.0))
            raw = load_raw_trial(paths, freq=freq)
            for sensor, df in raw.items():
                n_wrap = int((df["PacketCounter"].diff() < 0).sum())
                if n_wrap:
                    wrapped_trials.add(paths.trial_id)
                    total_wraps += n_wrap
                assert np.all(np.diff(df["packet_counter_unwrapped"]) >= 0)
                assert np.all(np.diff(df["t_sec"]) >= 0)
            trial = Trial(paths=paths, meta=meta, raw=raw, processed=pd.DataFrame())
            table = raw_alignment_table(trial)
            if float(table["start_offset_samples"].max()) > 0:
                start_mismatch += 1
            if float(table["end_spread_samples"].max()) > 10:
                end_spread += 1
            aligned = align_raw_sensors(trial)
            assert aligned.shape[1] == 50, aligned.shape
            assert len(aligned) > 0
            assert aligned["sample_idx"].iloc[0] == 0
            assert abs(float(aligned["t_sec"].iloc[0])) < 1e-9
            max_t = max(max_t, float(aligned["t_sec"].max()))
            for s in ("HE", "LB", "LF", "RF"):
                total_outside += int(aligned[f"{s}_is_outside"].sum())
                total_interp += int(aligned[f"{s}_is_interpolated"].sum())
                total_long += int(aligned[f"{s}_is_long_gap"].sum())
        except Exception as exc:  # noqa: BLE001
            failures.append((paths.trial_id, repr(exc)))
        if n % 200 == 0:
            print(f"  aligned {n} trials...", flush=True)
    print(f"trials: {n}")
    print(f"failures: {len(failures)}")
    if failures:
        for row in failures[:20]:
            print("  ", row)
    print(f"total outside samples: {total_outside}")
    print(f"total interpolated samples: {total_interp}")
    print(f"total long-gap samples: {total_long}")
    print(f"max t_sec: {max_t:.3f}")
    print(f"wrapped trials: {len(wrapped_trials)}  total wraps: {total_wraps}")
    print(f"trials with start offset > 0: {start_mismatch}")
    print(f"trials with end spread > 10 samples: {end_spread}")
    print("ALIGN-ALL OK" if not failures else "ALIGN-ALL FAILED")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
