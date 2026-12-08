"""Summarise quality_labels.csv / quality_summary.csv for the D hand-off."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QUALITY_DIR = ROOT / "data" / "processed" / "quality"


def main() -> int:
    labels = pd.read_csv(QUALITY_DIR / "quality_labels.csv")
    summary = pd.read_csv(QUALITY_DIR / "quality_summary.csv")

    lines: list[str] = []
    lines.append("Clinical Gait Signals - quality label summary")
    lines.append("=" * 50)
    lines.append(f"trials: {len(summary)}")
    lines.append(f"label rows: {len(labels)}")
    lines.append("")
    lines.append("event counts")
    lines.append(labels["event_type"].value_counts().to_string())
    lines.append("")
    lines.append("by cohort / device (trials, missing samples, stationary duration)")
    by_cohort = summary.groupby(["cohort", "device"]).agg(
        trials=("trial_id", "count"),
        packet_loss_intervals=("n_packet_loss_intervals", "sum"),
        missing_samples=("missing_samples_total", "sum"),
        zero_sensor_trials=("n_zero_sensor_intervals", lambda x: int((x > 0).sum())),
        stationary_trials=("n_stationary_intervals", lambda x: int((x > 0).sum())),
        stationary_duration_s=("stationary_duration_s", "sum"),
        partial_trials=("processed_partial_rows", lambda x: int((x > 0).sum())),
    ).reset_index()
    lines.append(by_cohort.to_string(index=False))
    lines.append("")
    lines.append("top 15 trials by missing samples")
    lines.append(
        summary.nlargest(15, "missing_samples_total")[
            ["trial_id", "cohort", "device", "missing_samples_total",
             "n_packet_loss_intervals", "processed_rows"]
        ].to_string(index=False)
    )
    lines.append("")
    lines.append("trials with zero stationary intervals")
    zero_stat = summary[summary["n_stationary_intervals"] == 0]
    lines.append(f"count: {len(zero_stat)}")
    lines.append(zero_stat[["trial_id", "cohort", "device", "processed_rows"]].to_string(index=False))
    lines.append("")
    lines.append("trials with all-zero sensors")
    zero_sensor = summary[summary["n_zero_sensor_intervals"] > 0]
    lines.append(zero_sensor[["trial_id", "cohort", "device", "zero_sensor_types"]].to_string(index=False))
    lines.append("")
    lines.append("stationary interval duration")
    st = labels[labels["event_type"] == "stationary"]
    lines.append(st["duration_s"].describe().to_string())
    lines.append(f"intervals < 1 s: {(st['duration_s'] < 1).sum()} / {len(st)}")

    text = "\n".join(lines)
    out_txt = QUALITY_DIR / "quality_report.txt"
    out_txt.write_text(text, encoding="utf-8")
    by_cohort.to_csv(QUALITY_DIR / "quality_by_cohort.csv", index=False, encoding="utf-8")
    print(text)
    print(f"\nwritten: {out_txt}")
    print(f"written: {QUALITY_DIR / 'quality_by_cohort.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
