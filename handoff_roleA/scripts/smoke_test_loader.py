"""Smoke-test the data loader on representative trials.

Run after installing the package:

    .venv/Scripts/python.exe scripts/smoke_test_loader.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.data_loader import (  # noqa: E402
    align_raw_sensors,
    event_bounds,
    find_trial,
    iter_trials,
    load_trial,
    packet_gaps,
    raw_alignment_table,
    unit_check_table,
    zero_sensor_intervals,
)

BASE = ROOT / "data" / "raw" / "dataset"
CASES = ["HS_1_1", "HS_28_2", "CIPN_1_1", "KOA_17_4", "RIL_12_1"]


def main() -> int:
    print(f"base: {BASE}")
    print(f"trial count: {sum(1 for _ in iter_trials(BASE))}")
    for trial_id in CASES:
        trial = load_trial(BASE, trial_id)
        print("\n" + "=" * 60)
        print(f"{trial_id}: {trial.meta['sensor']}  {trial.group}/{trial.cohort}")
        print("raw:", {s: df.shape for s, df in trial.raw.items()})
        print("processed:", trial.processed.shape)
        assert set(trial.raw) == {"HE", "LB", "LF", "RF"}
        for sensor, df in trial.raw.items():
            assert df["t_sec"].is_monotonic_increasing, (trial_id, sensor, "t_sec")
            assert df["packet_counter_unwrapped"].is_monotonic_increasing, (trial_id, sensor, "unwrapped")
        assert trial.processed.shape[1] == 37 + 4  # + sample_idx, t_sec, is_partial, is_empty

        aligned = align_raw_sensors(trial)
        print("aligned raw:", aligned.shape)
        assert aligned.shape[1] == 50  # 2 time cols + 4 * (9 signals + 3 flags)
        if trial_id == "HS_1_1":
            assert abs(float(aligned["t_sec"].max()) - 20.08) < 0.02
            assert not bool(aligned.loc[0, "HE_is_interpolated"])
        if trial_id == "PD_23_3":
            assert int(aligned["RF_is_outside"].sum()) > 0
        if trial_id == "KOA_17_4":
            assert int(aligned["HE_is_outside"].sum()) > 0
        if trial_id == "RIL_12_1":
            assert float(aligned["HE_Acc_X"].abs().max()) == 0.0
            assert int(aligned["HE_is_interpolated"].sum()) == 0
        if trial_id == "HS_28_2":
            assert float(aligned["t_sec"].max()) > 19.0
            assert trial.raw["HE"]["PacketCounter"].iloc[0] > trial.raw["HE"]["PacketCounter"].iloc[-1]
            assert trial.raw["HE"]["packet_counter_unwrapped"].iloc[-1] > trial.raw["HE"]["packet_counter_unwrapped"].iloc[0]

        units = unit_check_table(trial)
        print(units.to_string())
        for sensor, row in units.iterrows():
            if trial_id == "RIL_12_1" and sensor in ("HE", "RF"):
                # known data issue: HE all-zero; RF accelerometer scale low
                print(f"  known anomaly, skip strict unit assertion: {sensor}")
                continue
            assert 7.5 <= row["still_acc_norm_mean"] <= 12.0, (trial_id, sensor)

        alignment = raw_alignment_table(trial)
        print("\nalignment:")
        print(alignment.to_string())
        assert alignment["n_rows"].min() > 0

        bounds = event_bounds(trial)
        print("\nbounds:", bounds)
        assert bounds["events_within_processed"]
        assert bounds["uturn_within_processed"]
        assert bounds["bad_event_pairs"] == 0

        for sensor, df in trial.raw.items():
            gaps = packet_gaps(df, sensor)
            if len(gaps):
                print(f"{sensor}: {len(gaps)} packet gaps, "
                      f"max missing={gaps['missing_samples'].max()}")

        if trial_id == "RIL_12_1":
            zeros = zero_sensor_intervals(trial.raw["HE"], "HE")
            print("RIL_12_1 HE zero intervals:")
            print(zeros.to_string())
            assert len(zeros) == 1
            assert int(zeros.iloc[0]["n_samples"]) == len(trial.raw["HE"])

        if trial_id == "KOA_17_4":
            print("KOA_17_4 partial rows:", int(trial.processed["is_partial"].sum()))
            print("KOA_17_4 empty rows:", int(trial.processed["is_empty"].sum()))
            assert int(trial.processed["is_partial"].sum()) == 332
            assert int(trial.processed["is_empty"].sum()) == 0

    # find_trial should work with either the dataset root or its data/ directory
    a = find_trial(BASE, "HS_1_1")
    b = find_trial(BASE / "data", "HS_1_1")
    assert a.trial_dir == b.trial_dir

    print("\nALL SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
