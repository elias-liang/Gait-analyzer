"""Smoke-test quality labelling on representative trials."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gait.data_loader import load_trial  # noqa: E402
from gait.quality import labels_for_trial  # noqa: E402

BASE = ROOT / "data" / "raw" / "dataset"


def main() -> int:
    cases = {
        "HS_1_1": {"packet_loss": 37, "sensor_zero": 0, "uturn": 1, "processed_partial": 1},
        "CIPN_1_1": {"packet_loss": 0, "sensor_zero": 0, "uturn": 1, "processed_partial": 0},
        "KOA_17_4": {"packet_loss": None, "sensor_zero": 0, "uturn": 1, "processed_partial": 1},
        "RIL_12_1": {"packet_loss": 0, "sensor_zero": 1, "uturn": 1, "processed_partial": 0},
    }
    for trial_id, expected in cases.items():
        trial = load_trial(BASE, trial_id)
        labels = labels_for_trial(trial)
        counts = {}
        for row in labels:
            counts[row["event_type"]] = counts.get(row["event_type"], 0) + 1
        print("=" * 60)
        print(trial_id, "->", counts)
        for row in labels:
            if row["event_type"] in ("stationary", "sensor_zero", "processed_partial", "uturn"):
                print(
                    f"  {row['event_type']:18s} {row['sensor']:8s} "
                    f"{row['start_time_s']:7.2f}-{row['end_time_s']:7.2f}s "
                    f"({row['duration_s']:6.2f}s) {row['note']}"
                )
        for event_type, expected_count in expected.items():
            actual = counts.get(event_type, 0)
            if expected_count is not None:
                assert actual == expected_count, (trial_id, event_type, actual, expected_count)
            else:
                assert actual > 0, (trial_id, event_type, actual)
        assert counts.get("stationary", 0) >= 1, (trial_id, "stationary", counts)
    print("\nALL QUALITY SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
