#!/usr/bin/env python
"""Detect foot gait events with gaitmap and calculate temporal gait metrics.

Run from an environment with gaitmap installed:
  python gait_events.py --data-root PATH_TO_DATA --out-dir gait_outputs
The data root must contain healthy/, neuro/, and/or ortho/ folders.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def _detect_one(df: pd.DataFrame, foot: str, fs: float, algorithm: str):
    from gaitmap.utils.coordinate_conversion import convert_left_foot_to_fbf, convert_right_foot_to_fbf
    # Pass a single sensor in gaitmap sensor-frame naming.
    cols = [f"{foot}_{c}_{a}" for c in ("Acc", "Gyr") for a in "XYZ"]
    x = df[cols].copy()
    x.columns = [f"{c.lower()}_{a.lower()}" for c in ("acc", "gyr") for a in "xyz"]
    if x.isna().any().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError(f"{foot}: non-finite samples; refusing to silently compress time")
    # Dataset axes have undergone a trial-specific axis standardization. Treat them as SF input
    # only provisionally; coordinate agreement must be checked against plots/reference labels.
    body = (convert_left_foot_to_fbf if foot == "LF" else convert_right_foot_to_fbf)(x)
    return body

def _detect_periods(body: pd.DataFrame, hs_samples, fs: float, algorithm: str):
    import gaitmap_mad
    gaitmap_mad.__version__ = "2.6.0"
    from gaitmap.event_detection import RamppEventDetection, FilteredRamppEventDetection
    cls = RamppEventDetection if algorithm == "rampp" else FilteredRamppEventDetection
    hs = np.unique(np.asarray(hs_samples, dtype=int))
    hs = hs[(hs >= 0) & (hs < len(body))]
    if len(hs) < 2:
        return pd.DataFrame(columns=["ic", "tc"])
    sl = pd.DataFrame({"start": hs[:-1], "end": hs[1:]})
    sl.index.name = "s_id"
    detector = cls(input_stride_type="ic", enforce_consistency=False)
    detector.detect(data=body, stride_list=sl, sampling_rate_hz=fs)
    return detector.annotated_original_event_list_

def _event_arrays(body, hs_samples, fs, algorithm):
    result = _detect_periods(body, hs_samples, fs, algorithm)
    out = {}
    for key in ("ic", "tc"):
        vals = result[key].to_numpy(dtype=float)
        out[key] = np.unique(vals[np.isfinite(vals) & (vals >= 0) & (vals < len(body))].astype(int))
    return out

def _cv(x):
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1) / np.mean(x) * 100) if len(x) > 1 and np.mean(x) else np.nan

def process_trial(meta_path: Path, algorithm: str):
    trial_id = meta_path.name.removesuffix("_meta.json")
    data_path = meta_path.with_name(f"{trial_id}_processed_data.txt")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fs = float(meta.get("freq", 100.0))
    df = pd.read_csv(data_path, sep="\t")
    # processed sample grid is uniformly re-based to zero at 100 Hz.
    results, events = {}, []
    for foot, side in (("LF", "left"), ("RF", "right")):
        hs_pairs = meta.get("leftGaitEvents" if foot == "LF" else "rightGaitEvents") or []
        hs_samples = [pair[1] for pair in hs_pairs if len(pair) == 2]
        # Trim only trailing partial rows, which the handoff audit says occur after final gait events.
        last_event = max(hs_samples, default=-1)
        valid_end = last_event + 1
        while valid_end < len(df) and df.iloc[valid_end][[f"{foot}_{c}_{a}" for c in ("Acc", "Gyr") for a in "XYZ"]].isna().any():
            valid_end += 1
        trial_df = df.iloc[:valid_end].copy()
        body = _detect_one(trial_df, foot, fs, algorithm)
        det = _event_arrays(body, hs_samples, fs, algorithm)
        results[foot] = det
        for event_code, event_type in (("ic", "initial_contact"), ("tc", "terminal_contact")):
            for idx in det[event_code]:
                events.append(dict(subject_id=str(meta["subject"]), trial_id=trial_id, foot=side,
                    event_type=event_type, sample_idx=int(idx), timestamp_s=float(idx / fs),
                    source="gaitmap_reference_hs_seeded", algorithm=algorithm))
    # Split valid walking bouts at the meta-defined U-turn. Never compute a time interval
    # across the excluded turn; the annotations remain in the event table for traceability.
    uturn = meta.get("uturnBoundaries") or []
    u0, u1 = (int(uturn[0]), int(uturn[1])) if len(uturn) == 2 else (-1, -1)
    bouts = [(0, u0)] if u0 > 0 else []
    if u0 >= 0 and u1 + 1 < len(df):
        bouts.append((u1 + 1, len(df) - 1))
    elif u0 < 0:
        bouts = [(0, len(df) - 1)]
    step_times = []
    stride_by_foot = {}
    ic_by_foot = {}
    for foot in results:
        kept = np.concatenate([results[foot]["ic"][(results[foot]["ic"] >= lo) & (results[foot]["ic"] <= hi)] for lo, hi in bouts]) if bouts else np.array([], dtype=int)
        ic_by_foot[foot] = np.unique(kept)
        stride_by_foot[foot] = []
    for lo, hi in bouts:
        ordered = sorted([(int(i), foot) for foot in results for i in results[foot]["ic"] if lo <= i <= hi])
        step_times.extend(np.diff([i / fs for i, _ in ordered]).tolist())
        for foot in results:
            x = results[foot]["ic"]
            x = x[(x >= lo) & (x <= hi)] / fs
            stride_by_foot[foot].extend(np.diff(x).tolist())
    step_times = np.asarray(step_times, dtype=float)
    rows=[]
    for foot, side in (("LF", "left"), ("RF", "right")):
        ic_samples = ic_by_foot[foot]
        stride = np.asarray(stride_by_foot[foot], dtype=float)
        rows.append(dict(subject_id=str(meta["subject"]), trial_id=trial_id, foot=side,
            n_initial_contacts=int(len(ic_samples)), cadence_spm=float(60/np.mean(step_times)) if len(step_times) else np.nan,
            step_time_mean_s=float(np.mean(step_times)) if len(step_times) else np.nan,
            step_time_cv_pct=_cv(step_times), stride_time_mean_s=float(np.mean(stride)) if len(stride) else np.nan,
            stride_time_cv_pct=_cv(stride), event_source="gaitmap"))
    return events, rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="folder containing cohort folders")
    ap.add_argument("--out-dir", type=Path, default=Path("gait_outputs"))
    ap.add_argument("--algorithm", choices=("rampp","filtered_rampp"), default="filtered_rampp")
    ap.add_argument("--limit", type=int, default=0, help="debug limit; 0 means all trials")
    args=ap.parse_args()
    metas=sorted(args.data_root.glob("**/*_meta.json"))
    if args.limit: metas=metas[:args.limit]
    if not metas: raise SystemExit(f"No *_meta.json found under {args.data_root}")
    all_events=[]; all_metrics=[]; errors=[]
    for j,p in enumerate(metas,1):
        try:
            ev, met=process_trial(p,args.algorithm); all_events.extend(ev); all_metrics.extend(met)
        except Exception as e:
            errors.append(dict(trial_id=p.name.removesuffix("_meta.json"), error=repr(e)))
        if j%100==0: print(f"{j}/{len(metas)} trials processed")
    args.out_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(all_events).to_csv(args.out_dir/"gait_events.csv",index=False)
    trial=pd.DataFrame(all_metrics)
    trial.to_csv(args.out_dir/"trial_metrics.csv",index=False)
    if len(trial):
        subj=trial.groupby(["subject_id","foot"],as_index=False).agg(
            n_trials=("trial_id","nunique"), cadence_spm_mean=("cadence_spm","mean"),
            step_time_mean_s=("step_time_mean_s","mean"), step_time_cv_pct_mean=("step_time_cv_pct","mean"),
            stride_time_mean_s=("stride_time_mean_s","mean"), stride_time_cv_pct_mean=("stride_time_cv_pct","mean"))
        subj.to_csv(args.out_dir/"subject_metrics.csv",index=False)
    pd.DataFrame(errors).to_csv(args.out_dir/"errors.csv",index=False)
    print(f"trials={len(metas)} successful={len(metas)-len(errors)} failed={len(errors)} events={len(all_events)}")

if __name__=="__main__": main()
