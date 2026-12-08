#!/usr/bin/env python3
"""Extract compact, git-friendly supplementary artifacts from Clinical Gait Signals.

Run once against the local Clinical Gait Signals dataset directory (4.67 GiB):

    python scripts/extract_dataset_extras.py --data-root /path/to/dataset

Generates three lightweight outputs (total ~10-15 MB) that plug directly into `app.py`:
1. `data_extras/reference_events.csv`
   Exact algorithm-reference `[toe_off, heel_strike]` timestamps from `*_meta.json`
   (unlocks millisecond-level IC/TC MAE, RMSE, Bias, Precision, Recall, F1).
2. `data_extras/lb_trunk_features.csv`
   Real Lower Back (`LB`) & Head (`HE`) kinematic features for straight walking and U-turns
   (unlocks full LF vs RF vs LF+RF vs LF+RF+LB sensor ablation & Turn-Trunk-Rhythm correlation).
3. `sample_trials/`
   6 representative trials (`*_processed_data.txt`, `*_meta.json`, `*_raw_data_LF.txt`)
   for live interactive multi-channel IMU playback in Streamlit Cloud.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ZERO_HE_TRIALS = {"RIL_12_1", "RIL_12_2", "RIL_12_3", "RIL_12_4", "RIL_12_5"}
DEFAULT_SAMPLE_TRIALS = ["HS_1_1", "HS_28_2", "KOA_17_4", "PD_23_3", "CVA_1_1", "RIL_12_1"]


def _normalise_base(base_path: Path) -> Path:
    if (base_path / "data" / "healthy").is_dir():
        return base_path / "data"
    if (base_path / "healthy").is_dir():
        return base_path
    raise FileNotFoundError(f"Expected healthy/ortho/neuro folders under {base_path}")


def _rms(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.sqrt(np.mean(valid ** 2))) if valid.size else np.nan


def _norm_rms(mat: np.ndarray) -> float:
    norms = np.linalg.norm(mat, axis=1)
    return _rms(norms)


def extract_one_trial(meta_path: Path) -> tuple[list[dict], dict]:
    trial_id = meta_path.name.removesuffix("_meta.json")
    proc_path = meta_path.with_name(f"{trial_id}_processed_data.txt")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fs = float(meta.get("freq", 100.0))
    subject_id = str(meta.get("subject", "_".join(trial_id.split("_")[:2])))

    # 1. Extract reference events from meta.json: each pair is [toe_off, heel_strike]
    ref_rows: list[dict] = []
    for key, side in (("leftGaitEvents", "left"), ("rightGaitEvents", "right")):
        for pair in meta.get(key) or []:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                continue
            tc_idx, ic_idx = int(pair[0]), int(pair[1])
            ref_rows.append(
                {
                    "subject_id": subject_id,
                    "trial_id": trial_id,
                    "foot": side,
                    "event_type": "terminal_contact",
                    "sample_idx": tc_idx,
                    "timestamp_s": round(tc_idx / fs, 4),
                    "source": "meta_algorithm_reference",
                }
            )
            ref_rows.append(
                {
                    "subject_id": subject_id,
                    "trial_id": trial_id,
                    "foot": side,
                    "event_type": "initial_contact",
                    "sample_idx": ic_idx,
                    "timestamp_s": round(ic_idx / fs, 4),
                    "source": "meta_algorithm_reference",
                }
            )

    # 2. Extract real LB (and HE) kinematic features from processed_data.txt
    lb_row: dict = {"trial_id": trial_id, "subject_id": subject_id}
    if proc_path.exists():
        use_cols = [
            "LB_FreeAcc_X", "LB_FreeAcc_Y", "LB_FreeAcc_Z",
            "LB_Gyr_X", "LB_Gyr_Y", "LB_Gyr_Z",
            "HE_FreeAcc_X", "HE_FreeAcc_Y", "HE_FreeAcc_Z",
        ]
        df = pd.read_csv(proc_path, sep="\t", usecols=lambda c: c in use_cols)
        n = len(df)
        ub = meta.get("uturnBoundaries") or []
        u0, u1 = (int(ub[0]), int(ub[1])) if len(ub) == 2 else (-1, -1)

        # Walking span: from earliest foot event to latest foot event, excluding U-turn
        ev_samples = [
            int(idx)
            for key in ("leftGaitEvents", "rightGaitEvents")
            for pair in (meta.get(key) or [])
            if isinstance(pair, (list, tuple)) and len(pair) == 2
            for idx in pair
        ]
        w_start = max(0, min(ev_samples)) if ev_samples else 0
        w_end = min(n - 1, max(ev_samples)) if ev_samples else n - 1

        idx_arr = np.arange(n)
        walk_mask = (idx_arr >= w_start) & (idx_arr <= w_end)
        if 0 <= u0 < u1 < n:
            turn_mask = (idx_arr >= u0) & (idx_arr <= u1)
            straight_mask = walk_mask & ~turn_mask
        else:
            turn_mask = np.zeros(n, dtype=bool)
            straight_mask = walk_mask

        lb_fa = df[["LB_FreeAcc_X", "LB_FreeAcc_Y", "LB_FreeAcc_Z"]].to_numpy(dtype=float)
        lb_gy = df[["LB_Gyr_X", "LB_Gyr_Y", "LB_Gyr_Z"]].to_numpy(dtype=float)

        lb_row["lb_acc_rms_m_s2"] = round(_norm_rms(lb_fa[straight_mask]), 4)
        lb_row["lb_v_acc_rms_m_s2"] = round(_rms(lb_fa[straight_mask, 0]), 4)
        lb_row["lb_ml_acc_rms_m_s2"] = round(_rms(lb_fa[straight_mask, 1]), 4)
        lb_row["lb_ap_acc_rms_m_s2"] = round(_rms(lb_fa[straight_mask, 2]), 4)
        lb_row["lb_gyr_rms_rad_s"] = round(_norm_rms(lb_gy[straight_mask]), 4)

        if turn_mask.any():
            # Per Role A units_and_frames.md §6.3: LB_Acc_X ≈ +9.63 m/s² (vertical axis),
            # so LB_Gyr_X is the primary vertical yaw angular rate during U-turn.
            yaw_seg = lb_gy[turn_mask, 0]
            valid_yaw = yaw_seg[np.isfinite(yaw_seg)]
            lb_row["lb_uturn_yaw_peak_rad_s"] = round(float(np.max(np.abs(valid_yaw))), 4) if valid_yaw.size else np.nan
            lb_row["lb_uturn_yaw_mean_rad_s"] = round(float(np.mean(np.abs(valid_yaw))), 4) if valid_yaw.size else np.nan
            lb_row["lb_uturn_angle_deg"] = (
                round(float(abs(np.degrees(np.trapezoid(valid_yaw, dx=1.0 / fs)))), 2) if valid_yaw.size > 1 else np.nan
            )
            lb_row["lb_uturn_acc_rms_m_s2"] = round(_norm_rms(lb_fa[turn_mask]), 4)
            lb_row["lb_uturn_gyr_rms_rad_s"] = round(_norm_rms(lb_gy[turn_mask]), 4)
        else:
            for col in (
                "lb_uturn_yaw_peak_rad_s",
                "lb_uturn_yaw_mean_rad_s",
                "lb_uturn_angle_deg",
                "lb_uturn_acc_rms_m_s2",
                "lb_uturn_gyr_rms_rad_s",
            ):
                lb_row[col] = np.nan

        # Head attenuation (strictly exclude RIL_12_1..5 where HE is all zero)
        if trial_id not in ZERO_HE_TRIALS and {"HE_FreeAcc_X", "HE_FreeAcc_Y", "HE_FreeAcc_Z"}.issubset(df.columns):
            he_fa = df[["HE_FreeAcc_X", "HE_FreeAcc_Y", "HE_FreeAcc_Z"]].to_numpy(dtype=float)
            he_rms = _norm_rms(he_fa[straight_mask])
            lb_row["he_acc_rms_m_s2"] = round(he_rms, 4)
            lb_rms = lb_row["lb_acc_rms_m_s2"]
            lb_row["he_lb_acc_ratio"] = round(he_rms / lb_rms, 4) if (np.isfinite(he_rms) and np.isfinite(lb_rms) and lb_rms > 0) else np.nan
        else:
            lb_row["he_acc_rms_m_s2"] = np.nan
            lb_row["he_lb_acc_ratio"] = np.nan

    return ref_rows, lb_row


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract reference events, LB trunk features, and sample trials.")
    ap.add_argument("--data-root", type=Path, required=True, help="Path to Clinical Gait Signals root or its data/ subfolder")
    ap.add_argument("--out-extras", type=Path, default=Path("data_extras"), help="Output directory for CSV extras")
    ap.add_argument("--out-samples", type=Path, default=Path("sample_trials"), help="Output directory for sample trials")
    ap.add_argument("--sample-trials", nargs="*", default=DEFAULT_SAMPLE_TRIALS, help="Representative trial IDs to copy")
    ap.add_argument("--include-all-raw", action="store_true", help="Copy all 4 raw sensor files per sample trial (larger)")
    args = ap.parse_args()

    base = _normalise_base(args.data_root)
    metas = sorted(base.glob("*/*/*/*/*_meta.json"))
    if not metas:
        metas = sorted(base.rglob("*_meta.json"))
    if not metas:
        raise SystemExit(f"No *_meta.json found under {base}")

    all_ref: list[dict] = []
    all_lb: list[dict] = []
    sample_set = set(args.sample_trials)
    copied = 0

    for idx, mp in enumerate(metas, 1):
        ref_rows, lb_row = extract_one_trial(mp)
        all_ref.extend(ref_rows)
        all_lb.append(lb_row)

        tid = mp.name.removesuffix("_meta.json")
        if tid in sample_set:
            dst_dir = args.out_samples / tid
            dst_dir.mkdir(parents=True, exist_ok=True)
            for suffix in ("_meta.json", "_processed_data.txt", "_raw_data_LF.txt"):
                src = mp.with_name(f"{tid}{suffix}")
                if src.exists():
                    shutil.copy2(src, dst_dir / src.name)
            if args.include_all_raw:
                for s in ("HE", "LB", "RF"):
                    src = mp.with_name(f"{tid}_raw_data_{s}.txt")
                    if src.exists():
                        shutil.copy2(src, dst_dir / src.name)
            copied += 1

        if idx % 200 == 0 or idx == len(metas):
            print(f"Processed {idx}/{len(metas)} trials...")

    args.out_extras.mkdir(parents=True, exist_ok=True)
    ref_df = pd.DataFrame(all_ref)
    lb_df = pd.DataFrame(all_lb)
    ref_path = args.out_extras / "reference_events.csv"
    lb_path = args.out_extras / "lb_trunk_features.csv"
    ref_df.to_csv(ref_path, index=False)
    lb_df.to_csv(lb_path, index=False)

    print(f"Done! Wrote {len(ref_df)} reference events -> {ref_path}")
    print(f"Done! Wrote {len(lb_df)} LB trunk feature rows -> {lb_path}")
    print(f"Copied {copied} representative sample trials -> {args.out_samples}")


if __name__ == "__main__":
    main()
