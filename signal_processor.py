"""Multi-IMU signal inspection, alignment, event detection, and 3-IMU prototype analysis.

Supports:
1. Official Clinical Gait Signals processed files (`*_processed_data.txt`, 37 tab-separated columns).
2. Official Clinical Gait Signals raw files (`*_raw_data_{HE,LB,LF,RF}.txt`, 10 tab-separated columns,
   with automatic 16-bit XSens PacketCounter unwrap).
3. Generic uploaded multi-IMU CSV/TXT files (including self-collected 3-IMU LF+RF+LB prototype data).
"""

from __future__ import annotations

import io
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

XSENS_COUNTER_PERIOD = 65536.0
KNOWN_SENSORS = ("HE", "LB", "LF", "RF")


def read_tabular_flexible(source: Any) -> pd.DataFrame:
    """Read CSV or tab-delimited TXT from a local path or Streamlit UploadedFile."""
    if source is None:
        return pd.DataFrame()

    raw_bytes: bytes | None = None
    filename = ""
    if isinstance(source, (str, os.PathLike)):
        if not os.path.exists(source):
            return pd.DataFrame()
        filename = str(source)
        with open(source, "rb") as fh:
            raw_bytes = fh.read()
    else:
        filename = str(getattr(source, "name", "uploaded.csv"))
        raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()

    if not raw_bytes:
        return pd.DataFrame()

    # Detect delimiter from the first non-empty header line
    first_line = raw_bytes.splitlines()[0].decode("latin1", errors="ignore")
    sep = "\t" if first_line.count("\t") > first_line.count(",") else ","

    for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, encoding=enc)
            df.columns = df.columns.astype(str).str.strip()
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别文件编码：{filename}")


def unwrap_packet_counter(counter: pd.Series) -> tuple[np.ndarray, int]:
    """Unwrap 16-bit XSens PacketCounter wraparounds (65535 -> 0/1)."""
    vals = pd.to_numeric(counter, errors="coerce").to_numpy(dtype=float)
    if vals.size == 0:
        return vals, 0
    out = vals.copy()
    wraps = 0
    offset = 0.0
    for i in range(1, len(out)):
        if np.isnan(out[i]) or np.isnan(vals[i - 1]):
            continue
        if vals[i] - vals[i - 1] < -XSENS_COUNTER_PERIOD / 2.0:
            offset += XSENS_COUNTER_PERIOD
            wraps += 1
        out[i] = vals[i] + offset
    return out, wraps


def _extract_runs(
    time_vals: np.ndarray,
    mask: np.ndarray,
    min_duration: float,
    dt_est: float,
    seg_type: str,
    sensor: str,
    note: str,
) -> list[dict[str, Any]]:
    """Convert contiguous True runs in a boolean mask into interval records."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0:
        return []
    padded = np.concatenate(([False], arr, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    results: list[dict[str, Any]] = []
    for s, e in zip(starts, ends):
        t0 = float(time_vals[s]) if np.isfinite(time_vals[s]) else float(s * dt_est)
        t1 = float(time_vals[e]) if np.isfinite(time_vals[e]) else float(e * dt_est)
        dur = max(t1 - t0, (e - s + 1) * dt_est)
        if dur >= min_duration:
            results.append(
                {
                    "片段类型": seg_type,
                    "传感器": sensor,
                    "起始样本": int(s),
                    "结束样本": int(e),
                    "起始时间(s)": round(t0, 3),
                    "结束时间(s)": round(t1, 3),
                    "持续时长(s)": round(dur, 3),
                    "说明": note,
                }
            )
    return results


def _detect_sensor_groups(columns: list[str]) -> dict[str, dict[str, list[str]]]:
    """Group IMU columns by sensor prefix (HE, LB, LF, RF, or generic names)."""
    groups: dict[str, dict[str, list[str]]] = {}
    prefix_aliases = {
        "left": "LF",
        "lf": "LF",
        "lfoot": "LF",
        "left_foot": "LF",
        "right": "RF",
        "rf": "RF",
        "rfoot": "RF",
        "right_foot": "RF",
        "lb": "LB",
        "waist": "LB",
        "lumbar": "LB",
        "pelvis": "LB",
        "trunk": "LB",
        "back": "LB",
        "l5": "LB",
        "he": "HE",
        "head": "HE",
    }

    for col in columns:
        low = col.lower().strip()
        if any(k in low for k in ("time", "packet", "sample", "index", "trial", "subject")):
            continue

        sig_type = None
        if "freeacc" in low or "free_acc" in low:
            sig_type = "FreeAcc"
        elif re.search(r"(^|_)acc|accel|(^|_)a[xyz]$", low):
            sig_type = "Acc"
        elif re.search(r"(^|_)gyr|gyro|(^|_)g[xyz]$", low):
            sig_type = "Gyr"
        elif re.search(r"(^|_)mag", low):
            sig_type = "Mag"
        if not sig_type:
            continue

        sensor = "IMU"
        for alias, canonical in prefix_aliases.items():
            if low.startswith(alias + "_") or low.startswith(alias + "-") or f"_{alias}_" in low:
                sensor = canonical
                break

        groups.setdefault(sensor, {"Acc": [], "FreeAcc": [], "Gyr": [], "Mag": []})
        groups[sensor][sig_type].append(col)

    for s in groups:
        for sig in groups[s]:
            groups[s][sig] = sorted(groups[s][sig])
    return groups


def _safe_butter_lowpass(x: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter with NaN interpolation guard."""
    arr = np.asarray(x, dtype=float)
    if arr.size < max(15, 3 * order + 2) or fs <= 2.0 * cutoff_hz:
        return np.nan_to_num(arr, nan=0.0)
    if np.isnan(arr).any():
        idx = np.arange(len(arr))
        valid = np.isfinite(arr)
        if valid.sum() < 2:
            return np.zeros_like(arr)
        arr = np.interp(idx, idx[valid], arr[valid])
    b, a = butter(order, cutoff_hz / (0.5 * fs), btype="low")
    return filtfilt(b, a, arr)


def detect_uturn_from_lumbar(
    t_sec: np.ndarray,
    df: pd.DataFrame,
    sensor_groups: dict[str, dict[str, list[str]]],
    fs: float = 100.0,
) -> dict[str, Any]:
    """Detect U-turn intervals and compute trunk kinematics from lumbar (LB) IMU."""
    lb = sensor_groups.get("LB")
    if not lb or not lb["Gyr"]:
        return {"available": False, "turns": pd.DataFrame(), "summary": {}}

    gyr_cols = lb["Gyr"]
    gyr_mat = df[gyr_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    gyr_p95 = float(np.nanpercentile(np.abs(gyr_mat), 95)) if np.isfinite(gyr_mat).any() else 0.0
    is_deg = gyr_p95 > 35.0
    gyr_rad = np.deg2rad(gyr_mat) if is_deg else gyr_mat

    # Identify vertical (yaw) axis:
    # In Clinical Gait Signals standardized processed frame, LB_Acc_X ≈ +9.6 m/s² (vertical),
    # so LB_Gyr_X is the yaw axis. More generally, pick the axis aligned with initial gravity
    # when Acc is available; fallback to axis with largest integrated low-frequency turn angle.
    yaw_idx = 0
    yaw_col = gyr_cols[0]
    acc_cols = lb["Acc"]
    if len(acc_cols) == len(gyr_cols) and len(acc_cols) >= 3:
        init_n = min(len(df), max(20, int(2.0 * fs)))
        acc_init = df[acc_cols].iloc[:init_n].apply(pd.to_numeric, errors="coerce").mean().to_numpy(dtype=float)
        if np.isfinite(acc_init).any() and float(np.nanmax(np.abs(acc_init))) > 0.5:
            yaw_idx = int(np.nanargmax(np.abs(acc_init)))
            yaw_col = gyr_cols[yaw_idx]
    else:
        # Pick gyro axis with max smoothed integral excursion
        best_exc = -1.0
        for idx in range(gyr_rad.shape[1]):
            filt = _safe_butter_lowpass(gyr_rad[:, idx], fs, cutoff_hz=1.2)
            ang = np.cumsum(filt) / fs
            exc = float(np.nanmax(ang) - np.nanmin(ang))
            if exc > best_exc:
                best_exc = exc
                yaw_idx = idx
                yaw_col = gyr_cols[idx]

    yaw_raw = gyr_rad[:, yaw_idx]
    yaw_lp = _safe_butter_lowpass(yaw_raw, fs, cutoff_hz=1.5)

    # Detect sustained yaw angular velocity above 0.35 rad/s (~20 deg/s)
    turn_mask = np.abs(yaw_lp) > 0.35
    padded = np.concatenate(([False], turn_mask, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1

    # Merge nearby turn fragments separated by < 0.4 s
    merged: list[tuple[int, int]] = []
    gap_samples = int(0.4 * fs)
    for s, e in zip(starts, ends):
        if merged and (s - merged[-1][1]) <= gap_samples:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((int(s), int(e)))

    turns: list[dict[str, Any]] = []
    for s, e in merged:
        dur = float(t_sec[e] - t_sec[s]) if (e > s and np.isfinite(t_sec[e]) and np.isfinite(t_sec[s])) else (e - s + 1) / fs
        if dur < 0.4:
            continue
        seg_yaw = yaw_lp[s : e + 1]
        angle_deg = float(np.degrees(np.trapezoid(seg_yaw, dx=1.0 / fs)))
        if abs(angle_deg) < 60.0:
            continue
        peak_yaw = float(np.nanmax(np.abs(seg_yaw)))
        turns.append(
            {
                "起始样本": s,
                "结束样本": e,
                "起始时间(s)": round(float(t_sec[s]), 3),
                "结束时间(s)": round(float(t_sec[e]), 3),
                "转身用时(s)": round(dur, 3),
                "偏航转角(deg)": round(abs(angle_deg), 1),
                "峰值偏航角速度(rad/s)": round(peak_yaw, 3),
                "方向": "逆时针/左转" if angle_deg > 0 else "顺时针/右转",
                "检测通道": yaw_col,
            }
        )

    # Trunk motion amplitude (prefer FreeAcc if available, else high-pass / demeaned Acc)
    acc_ref_cols = lb["FreeAcc"] if lb["FreeAcc"] else lb["Acc"]
    lb_acc_rms = np.nan
    lb_ml_rms = np.nan
    if acc_ref_cols:
        acc_mat = df[acc_ref_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if not lb["FreeAcc"]:
            acc_mat = acc_mat - np.nanmean(acc_mat, axis=0, keepdims=True)
        norms = np.linalg.norm(acc_mat, axis=1)
        valid = np.isfinite(norms)
        if valid.any():
            lb_acc_rms = float(np.sqrt(np.mean(norms[valid] ** 2)))
        if acc_mat.shape[1] >= 2:
            ml = acc_mat[:, 1]
            vml = np.isfinite(ml)
            if vml.any():
                lb_ml_rms = float(np.sqrt(np.mean(ml[vml] ** 2)))

    gyr_norms = np.linalg.norm(gyr_rad, axis=1)
    vgyr = np.isfinite(gyr_norms)
    lb_gyr_rms = float(np.sqrt(np.mean(gyr_norms[vgyr] ** 2))) if vgyr.any() else np.nan

    turns_df = pd.DataFrame(turns)
    primary_turn = turns_df.sort_values("偏航转角(deg)", ascending=False).iloc[0].to_dict() if not turns_df.empty else {}
    return {
        "available": True,
        "yaw_col": yaw_col,
        "yaw_lp_rad_s": yaw_lp,
        "turns": turns_df,
        "summary": {
            "n_turns": len(turns_df),
            "primary_turn_duration_s": primary_turn.get("转身用时(s)", np.nan),
            "primary_turn_angle_deg": primary_turn.get("偏航转角(deg)", np.nan),
            "primary_turn_peak_yaw_rad_s": primary_turn.get("峰值偏航角速度(rad/s)", np.nan),
            "primary_turn_start_s": primary_turn.get("起始时间(s)", np.nan),
            "primary_turn_end_s": primary_turn.get("结束时间(s)", np.nan),
            "lb_acc_rms_m_s2": round(lb_acc_rms, 4) if np.isfinite(lb_acc_rms) else np.nan,
            "lb_ml_acc_rms_m_s2": round(lb_ml_rms, 4) if np.isfinite(lb_ml_rms) else np.nan,
            "lb_gyr_rms_rad_s": round(lb_gyr_rms, 4) if np.isfinite(lb_gyr_rms) else np.nan,
        },
    }


def detect_foot_events_gyro(
    t_sec: np.ndarray,
    gyr_sagittal: np.ndarray,
    fs: float = 100.0,
    force_positive_swing: bool = False,
) -> dict[str, np.ndarray]:
    """Transparent rule-based sagittal-plane foot gyro gait event detector (IC & TC).

    Works on either rad/s or deg/s. Uses a 2 Hz low-pass swing-dome polarity check
    (or fixed positive swing when `force_positive_swing=True` for standardized frames)
    so sharp negative IC/TC troughs never invert the signal.
    """
    arr = np.asarray(gyr_sagittal, dtype=float)
    if arr.size < int(1.5 * fs) or not np.isfinite(arr).any():
        empty = np.array([], dtype=float)
        return {"ic_s": empty, "tc_s": empty, "midswing_s": empty}

    p95 = float(np.nanpercentile(np.abs(arr), 95))
    arr_rad = np.deg2rad(arr) if p95 > 35.0 else arr
    filt = _safe_butter_lowpass(arr_rad, fs, cutoff_hz=10.0, order=4)

    if force_positive_swing:
        sig = filt
    else:
        # 2 Hz low-pass isolates the broad mid-swing dome while attenuating sharp IC/TC troughs
        lp2 = _safe_butter_lowpass(arr_rad, fs, cutoff_hz=2.0, order=3)
        pos_dome = float(np.nanpercentile(lp2, 97))
        neg_dome = float(abs(np.nanpercentile(lp2, 3)))
        sig = filt if pos_dome >= neg_dome else -filt

    active = np.abs(sig) > 0.4
    ref_scale = float(np.nanpercentile(sig[active], 95)) if active.any() else float(np.nanpercentile(sig, 99))
    peak_height = max(0.8, 0.25 * ref_scale)
    peaks, _ = find_peaks(
        sig,
        height=peak_height,
        prominence=max(0.6, 0.20 * peak_height),
        distance=max(1, int(0.50 * fs)),
    )

    ic_idx: list[int] = []
    tc_idx: list[int] = []
    w_min = max(2, int(0.05 * fs))
    w_max = max(w_min + 2, int(0.45 * fs))

    for p in peaks:
        # Initial contact (heel-strike): first prominent local minimum after mid-swing peak
        r_lo = min(len(sig) - 1, p + w_min)
        r_hi = min(len(sig), p + w_max)
        if r_hi > r_lo + 2:
            sub = sig[r_lo:r_hi]
            r_mins, _ = find_peaks(-sub, prominence=0.2)
            ic_idx.append(int(r_lo + (r_mins[0] if len(r_mins) else np.argmin(sub))))

        # Terminal contact (toe-off): last prominent local minimum before mid-swing peak
        l_lo = max(0, p - w_max)
        l_hi = max(0, p - w_min)
        if l_hi > l_lo + 2:
            sub = sig[l_lo:l_hi]
            l_mins, _ = find_peaks(-sub, prominence=0.2)
            tc_idx.append(int(l_lo + (l_mins[-1] if len(l_mins) else np.argmin(sub))))

    ic_arr = np.unique(np.asarray(ic_idx, dtype=int))
    tc_arr = np.unique(np.asarray(tc_idx, dtype=int))
    return {
        "ic_s": t_sec[ic_arr] if ic_arr.size else np.array([], dtype=float),
        "tc_s": t_sec[tc_arr] if tc_arr.size else np.array([], dtype=float),
        "midswing_s": t_sec[peaks] if peaks.size else np.array([], dtype=float),
    }


def evaluate_event_timestamps(
    pred_s: np.ndarray,
    ref_s: np.ndarray,
    tol_s: float = 0.10,
) -> dict[str, Any]:
    """Match detected event timestamps against reference timestamps within tolerance."""
    p = np.sort(np.asarray(pred_s, dtype=float))
    r = np.sort(np.asarray(ref_s, dtype=float))
    p = p[np.isfinite(p)]
    r = r[np.isfinite(r)]

    if r.size == 0 or p.size == 0:
        return {
            "n_ref": int(r.size),
            "n_pred": int(p.size),
            "n_matched": 0,
            "n_missed": int(r.size),
            "n_extra": int(p.size),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "mae_ms": np.nan,
            "rmse_ms": np.nan,
            "bias_ms": np.nan,
            "errors_ms": np.array([], dtype=float),
        }

    # Greedy nearest-pair matching within tol_s
    used_p = np.zeros(len(p), dtype=bool)
    errs: list[float] = []
    for rv in r:
        diffs = np.abs(p - rv)
        diffs[used_p] = np.inf
        best = int(np.argmin(diffs))
        if diffs[best] <= tol_s:
            used_p[best] = True
            errs.append(float((p[best] - rv) * 1000.0))

    errs_arr = np.asarray(errs, dtype=float)
    tp = int(errs_arr.size)
    fp = int(len(p) - tp)
    fn = int(len(r) - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "n_ref": int(len(r)),
        "n_pred": int(len(p)),
        "n_matched": tp,
        "n_missed": fn,
        "n_extra": fp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mae_ms": round(float(np.mean(np.abs(errs_arr))), 2) if tp else np.nan,
        "rmse_ms": round(float(np.sqrt(np.mean(errs_arr ** 2))), 2) if tp else np.nan,
        "bias_ms": round(float(np.mean(errs_arr)), 2) if tp else np.nan,
        "errors_ms": errs_arr,
    }


def inspect_imu_signal(
    df: pd.DataFrame,
    default_fs: float = 100.0,
    filename: str = "",
) -> dict[str, Any]:
    """Run unit checks, time alignment diagnostics, and special segment extraction on an IMU table."""
    if df is None or df.empty:
        return {"available": False}

    cols = list(df.columns)
    sensor_groups = _detect_sensor_groups(cols)
    is_official_processed = (
        "PacketCounter" in cols
        and any(c.startswith("LF_FreeAcc_") for c in cols)
        and any(c.startswith("RF_Gyr_") for c in cols)
    )
    is_official_raw = (
        "PacketCounter" in cols
        and "Acc_X" in cols
        and "Gyr_X" in cols
        and not is_official_processed
    )

    # --- 1. Time Axis, Sampling Rate, Wraparound & Packet Loss ---
    time_col = next(
        (c for c in cols if c.lower() in ("t_sec", "time_s", "time", "timestamp_s", "timestamp", "sec")),
        None,
    )
    fs = float(default_fs)
    wrap_count = 0
    packet_loss_rows: list[dict[str, Any]] = []
    time_note = ""

    if is_official_processed:
        # Per Role A dataset_audit.md §6: use 0-based grid sample_idx / 100 because trailing PacketCounter may be NaN
        t_sec = np.arange(len(df), dtype=float) / fs
        time_note = (
            f"识别为 Clinical Gait Signals 官方 processed 37列对齐网格（采样率 {fs:.1f} Hz，"
            f"共 {len(df)} 采样点，时长 {t_sec[-1]:.2f} s；按行号 0..N-1 建立规则时间轴以规避尾部空值）。"
        )
    elif "PacketCounter" in cols:
        unwrapped, wrap_count = unwrap_packet_counter(df["PacketCounter"])
        valid_u = unwrapped[np.isfinite(unwrapped)]
        if valid_u.size >= 2:
            diffs = np.round(np.diff(valid_u), 6)
            pos_diffs = diffs[diffs > 0]
            med_step = float(np.median(pos_diffs)) if pos_diffs.size else 1.0
            t_sec = (unwrapped - valid_u[0]) / fs
            gap_indices = np.flatnonzero(diffs > max(1.5, 1.8 * med_step))
            total_missing_pkts = 0
            for gi in gap_indices:
                missing_n = int(round(diffs[gi] - 1.0))
                total_missing_pkts += missing_n
                t0 = float(t_sec[gi])
                t1 = float(t_sec[gi + 1])
                packet_loss_rows.append(
                    {
                        "片段类型": "丢包 (packet_loss)",
                        "传感器": "RAW" if is_official_raw else "IMU",
                        "起始样本": int(gi),
                        "结束样本": int(gi + 1),
                        "起始时间(s)": round(t0, 3),
                        "结束时间(s)": round(t1, 3),
                        "持续时长(s)": round(t1 - t0, 3),
                        "说明": f"PacketCounter 跳号缺失 {missing_n} 帧",
                    }
                )
            time_note = (
                f"基于 `PacketCounter`（已检测并去回绕 {wrap_count} 次 16位回绕）建立真实时间轴，"
                f"名义采样率 {fs:.1f} Hz，检测到 **{len(packet_loss_rows)}** 处丢包（共缺失 {total_missing_pkts} 帧）。"
            )
        else:
            t_sec = np.arange(len(df), dtype=float) / fs
            time_note = f"PacketCounter 无效，退回按默认 {fs:.1f} Hz 序号建轴。"
    elif time_col is not None:
        t_raw = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
        t_sec = t_raw - np.nanmin(t_raw) if np.isfinite(t_raw).any() else np.arange(len(df), dtype=float) / fs
        dt = np.diff(t_sec)
        pos_dt = dt[np.isfinite(dt) & (dt > 0)]
        if pos_dt.size > 0:
            med_dt = float(np.median(pos_dt))
            fs = round(1.0 / med_dt, 2) if med_dt > 0 else default_fs
            jitter = float(np.std(pos_dt))
            gap_indices = np.flatnonzero(dt > 1.8 * med_dt)
            for gi in gap_indices:
                packet_loss_rows.append(
                    {
                        "片段类型": "丢包 (packet_loss)",
                        "传感器": "IMU",
                        "起始样本": int(gi),
                        "结束样本": int(gi + 1),
                        "起始时间(s)": round(float(t_sec[gi]), 3),
                        "结束时间(s)": round(float(t_sec[gi + 1]), 3),
                        "持续时长(s)": round(float(dt[gi]), 3),
                        "说明": f"时间步长 {dt[gi]:.3f}s > 1.8×中位间隔({med_dt:.4f}s)",
                    }
                )
            time_note = (
                f"时间列 `{time_col}`：实测采样率 **{fs} Hz**（Δt 标准差 {jitter:.4f} s），"
                f"检测到 **{len(packet_loss_rows)}** 处疑似丢包间隔。"
            )
    else:
        t_sec = np.arange(len(df), dtype=float) / fs
        time_note = f"未检测到时间列或 PacketCounter，默认按 {fs:.1f} Hz 采样序号展示。"

    # --- 2. Unit & Static Calibration Check ---
    unit_rows: list[dict[str, Any]] = []
    init_n = min(len(df), max(20, int(2.0 * fs)))
    zero_sensors: list[str] = []

    for sensor, sigs in sensor_groups.items():
        # Check all-zero sensor
        all_s_cols = sigs["Acc"] + sigs["FreeAcc"] + sigs["Gyr"] + sigs["Mag"]
        if all_s_cols:
            mat_all = df[all_s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if np.isfinite(mat_all).any() and np.nanmax(np.abs(mat_all)) == 0.0:
                zero_sensors.append(sensor)

        if sigs["Acc"]:
            acc_init = df[sigs["Acc"]].iloc[:init_n].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            norms = np.linalg.norm(acc_init, axis=1)
            valid = norms[np.isfinite(norms)]
            if valid.size:
                m_norm = float(np.mean(valid))
                if m_norm == 0.0:
                    unit, status = "全零信号（传感器断连/未佩戴）", "异常"
                elif 8.5 <= m_norm <= 11.5:
                    unit, status = "m/s²（含重力 ~9.81，正常）", "正常"
                elif 0.8 <= m_norm <= 1.25:
                    unit, status = "g（重力倍数，建议 ×9.80665 转 m/s²）", "需注意"
                else:
                    unit, status = f"静立模长 {m_norm:.2f} 偏离 9.81（raw偏置/刻度异常）", "需注意"
                unit_rows.append(
                    {
                        "传感器": sensor,
                        "通道类型": "加速度 (Acc)",
                        "通道数": len(sigs["Acc"]),
                        "前2s模长/P95": round(m_norm, 3),
                        "推断单位与结论": unit,
                        "状态": status,
                    }
                )

        if sigs["FreeAcc"]:
            fa_init = df[sigs["FreeAcc"]].iloc[:init_n].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            norms = np.linalg.norm(fa_init, axis=1)
            valid = norms[np.isfinite(norms)]
            if valid.size:
                m_norm = float(np.mean(valid))
                status = "正常" if m_norm < 1.0 else "需注意"
                unit_rows.append(
                    {
                        "传感器": sensor,
                        "通道类型": "去重力加速度 (FreeAcc)",
                        "通道数": len(sigs["FreeAcc"]),
                        "前2s模长/P95": round(m_norm, 3),
                        "推断单位与结论": "m/s²（已去重力静态校正）" if m_norm < 1.0 else "m/s²（起始段存在运动或偏置）",
                        "状态": status,
                    }
                )

        if sigs["Gyr"]:
            gyr_all = df[sigs["Gyr"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            valid = np.abs(gyr_all[np.isfinite(gyr_all)])
            if valid.size:
                p95 = float(np.percentile(valid, 95))
                if p95 == 0.0:
                    unit, status = "全零信号（传感器断连）", "异常"
                elif p95 > 35.0:
                    unit, status = "deg/s（度/秒；若与 rad/s 阈值混用需转换）", "正常"
                else:
                    unit, status = "rad/s（弧度/秒；接入 gaitmap 前需注意单位）", "正常"
                unit_rows.append(
                    {
                        "传感器": sensor,
                        "通道类型": "角速度 (Gyr)",
                        "通道数": len(sigs["Gyr"]),
                        "前2s模长/P95": round(p95, 3),
                        "推断单位与结论": unit,
                        "状态": status,
                    }
                )

    # --- 3. Special Segments (Missing / Zero / Stationary / U-turn) ---
    segments: list[dict[str, Any]] = list(packet_loss_rows)
    dt_est = 1.0 / fs if fs > 0 else 0.01

    for zs in zero_sensors:
        segments.append(
            {
                "片段类型": "全零传感器 (sensor_zero)",
                "传感器": zs,
                "起始样本": 0,
                "结束样本": len(df) - 1,
                "起始时间(s)": round(float(t_sec[0]), 3),
                "结束时间(s)": round(float(t_sec[-1]), 3),
                "持续时长(s)": round(float(t_sec[-1] - t_sec[0]), 3),
                "说明": f"{zs} 传感器整段通道全为 0",
            }
        )

    # Missing/NaN rows
    sig_cols = [c for s in sensor_groups.values() for lst in s.values() for c in lst]
    missing_rows = 0
    missing_cells = 0
    if sig_cols:
        na_mat = df[sig_cols].isna()
        missing_cells = int(na_mat.sum().sum())
        na_any = na_mat.any(axis=1).to_numpy(dtype=bool)
        missing_rows = int(na_any.sum())
        if missing_rows > 0:
            segments.extend(
                _extract_runs(
                    t_sec,
                    na_any,
                    min_duration=0.0,
                    dt_est=dt_est,
                    seg_type="部分缺失 (missing/partial)",
                    sensor="multi",
                    note="存在 NaN 空值（可能为尾部补齐或中途通道缺失）",
                )
            )

    # Stationary detection (matching Role A quality.py rule on LB/LF/RF when available)
    stat_sensors = [s for s in ("LB", "LF", "RF") if s in sensor_groups and sensor_groups[s]["Gyr"]]
    if not stat_sensors:
        stat_sensors = [s for s in sensor_groups if sensor_groups[s]["Gyr"]]

    if stat_sensors:
        per_s_stat = []
        per_s_valid = []
        for s in stat_sensors:
            gcols = sensor_groups[s]["Gyr"]
            gmat = df[gcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            gp95 = float(np.nanpercentile(np.abs(gmat), 95)) if np.isfinite(gmat).any() else 0.0
            grad = np.deg2rad(gmat) if gp95 > 35.0 else gmat
            gnorm = np.linalg.norm(grad, axis=1)

            fcols = sensor_groups[s]["FreeAcc"]
            if fcols:
                fmat = df[fcols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                fnorm = np.linalg.norm(fmat, axis=1)
                valid = np.isfinite(fnorm) & np.isfinite(gnorm)
                st = (fnorm < 1.0) & (gnorm < 0.5) & valid
            else:
                valid = np.isfinite(gnorm)
                st = (gnorm < 0.45) & valid
            per_s_stat.append(st)
            per_s_valid.append(valid)

        stat_stack = np.vstack(per_s_stat)
        valid_stack = np.vstack(per_s_valid)
        any_valid = valid_stack.any(axis=0)
        all_stat = any_valid & np.all(stat_stack | ~valid_stack, axis=0)
        # 5-sample rolling >= 80% smoothing
        roll = pd.Series(all_stat.astype(float)).rolling(5, center=True, min_periods=1).mean().to_numpy()
        stat_mask = roll >= 0.8
        segments.extend(
            _extract_runs(
                t_sec,
                stat_mask,
                min_duration=0.5,
                dt_est=dt_est,
                seg_type="静止 (stationary)",
                sensor=",".join(stat_sensors),
                note="FreeAcc < 1.0 m/s² 且 Gyr < 0.5 rad/s (持续 ≥ 0.5s)",
            )
        )

    # Lumbar U-turn detection
    turn_res = detect_uturn_from_lumbar(t_sec, df, sensor_groups, fs=fs)
    if turn_res["available"] and not turn_res["turns"].empty:
        for _, trow in turn_res["turns"].iterrows():
            segments.append(
                {
                    "片段类型": "转身 (uturn_lumbar)",
                    "传感器": "LB",
                    "起始样本": int(trow["起始样本"]),
                    "结束样本": int(trow["结束样本"]),
                    "起始时间(s)": float(trow["起始时间(s)"]),
                    "结束时间(s)": float(trow["结束时间(s)"]),
                    "持续时长(s)": float(trow["转身用时(s)"]),
                    "说明": f"腰背偏航转角 {trow['偏航转角(deg)']}° ({trow['方向']}, 峰值 {trow['峰值偏航角速度(rad/s)']} rad/s)",
                }
            )

    return {
        "available": True,
        "filename": filename,
        "n_rows": len(df),
        "duration_s": round(float(t_sec[-1] - t_sec[0]), 2) if len(t_sec) > 1 else 0.0,
        "fs": fs,
        "wrap_count": wrap_count,
        "missing_rows": missing_rows,
        "missing_cells": missing_cells,
        "zero_sensors": zero_sensors,
        "is_official_processed": is_official_processed,
        "is_official_raw": is_official_raw,
        "sensor_groups": sensor_groups,
        "t_sec": t_sec,
        "time_note": time_note,
        "unit_checks": pd.DataFrame(unit_rows),
        "segments": pd.DataFrame(segments),
        "turn_analysis": turn_res,
    }


def analyze_prototype_trial(
    df: pd.DataFrame,
    trial_name: str,
    default_fs: float = 100.0,
) -> dict[str, Any]:
    """End-to-end 3-IMU (LF + RF + LB) prototype trial analyzer for Advanced Req 2."""
    insp = inspect_imu_signal(df, default_fs=default_fs, filename=trial_name)
    if not insp["available"]:
        return {"status": "error", "message": "空数据文件"}

    t_sec = insp["t_sec"]
    fs = insp["fs"]
    sg = insp["sensor_groups"]

    # Detect gait events on LF and RF (prefer Gyr_Y sagittal axis, fallback to highest-energy gyro axis)
    foot_events: dict[str, dict[str, np.ndarray]] = {}
    for foot in ("LF", "RF"):
        gcols = sg.get(foot, {}).get("Gyr", [])
        if not gcols:
            continue
        sag_col = next((c for c in gcols if c.lower().endswith("_y") or c.lower().endswith("gy")), None)
        if sag_col is None:
            stds = [float(np.nanstd(pd.to_numeric(df[c], errors="coerce"))) for c in gcols]
            sag_col = gcols[int(np.argmax(stds))]
        sig = pd.to_numeric(df[sag_col], errors="coerce").to_numpy(dtype=float)
        ev = detect_foot_events_gyro(t_sec, sig, fs=fs, force_positive_swing=insp["is_official_processed"])
        ev["channel"] = sag_col
        foot_events[foot] = ev

    # Merge bilateral ICs into step sequence, separating pre-turn / turn / post-turn
    turn_sum = insp["turn_analysis"].get("summary", {})
    u0 = turn_sum.get("primary_turn_start_s", np.nan)
    u1 = turn_sum.get("primary_turn_end_s", np.nan)

    all_ic = []
    for foot, ev in foot_events.items():
        for ts in ev["ic_s"]:
            all_ic.append((float(ts), "left" if foot == "LF" else "right"))
    all_ic.sort(key=lambda x: x[0])

    step_rows: list[dict[str, Any]] = []
    for i in range(len(all_ic) - 1):
        t0, f0 = all_ic[i]
        t1, f1 = all_ic[i + 1]
        dt = t1 - t0
        if dt <= 0.18 or dt >= 2.2 or f0 == f1:
            continue
        mid = 0.5 * (t0 + t1)
        if np.isfinite(u0) and np.isfinite(u1):
            if mid < u0:
                phase = "直行去程"
            elif mid > u1:
                phase = "直行返程"
            else:
                phase = "转身段"
        else:
            phase = "直行"
        step_rows.append(
            {
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "mid_s": round(mid, 3),
                "step_time_s": round(dt, 4),
                "cadence_spm": round(60.0 / dt, 2),
                "pair": "L→R" if f0 == "left" else "R→L",
                "phase": phase,
            }
        )
    step_df = pd.DataFrame(step_rows)

    straight_df = step_df[step_df["phase"] != "转身段"] if not step_df.empty else step_df
    turn_step_df = step_df[step_df["phase"] == "转身段"] if not step_df.empty else step_df

    step_mean = float(straight_df["step_time_s"].mean()) if not straight_df.empty else np.nan
    step_cv = (
        float(straight_df["step_time_s"].std(ddof=1) / step_mean * 100.0)
        if len(straight_df) > 1 and step_mean > 0
        else np.nan
    )
    cadence_spm = 60.0 / step_mean if np.isfinite(step_mean) and step_mean > 0 else np.nan

    lr = straight_df[straight_df["pair"] == "L→R"]["step_time_s"] if not straight_df.empty else pd.Series(dtype=float)
    rl = straight_df[straight_df["pair"] == "R→L"]["step_time_s"] if not straight_df.empty else pd.Series(dtype=float)
    step_si = (
        abs(float(lr.mean()) - float(rl.mean())) / (0.5 * (float(lr.mean()) + float(rl.mean()))) * 100.0
        if not lr.empty and not rl.empty and (lr.mean() + rl.mean()) > 0
        else np.nan
    )

    pre_m = float(step_df[step_df["phase"] == "直行去程"]["step_time_s"].mean()) if not step_df.empty else np.nan
    post_m = float(step_df[step_df["phase"] == "直行返程"]["step_time_s"].mean()) if not step_df.empty else np.nan
    turn_step_m = float(turn_step_df["step_time_s"].mean()) if not turn_step_df.empty else np.nan
    turn_rhythm_delta_pct = (
        (turn_step_m - step_mean) / step_mean * 100.0
        if np.isfinite(turn_step_m) and np.isfinite(step_mean) and step_mean > 0
        else (
            abs(post_m - pre_m) / pre_m * 100.0
            if np.isfinite(pre_m) and np.isfinite(post_m) and pre_m > 0
            else np.nan
        )
    )

    summary = {
        "trial_name": trial_name,
        "采样率(Hz)": fs,
        "时长(s)": insp["duration_s"],
        "检出步数": len(straight_df),
        "平均步频(步/分)": round(cadence_spm, 2) if np.isfinite(cadence_spm) else np.nan,
        "直行步时均值(s)": round(step_mean, 4) if np.isfinite(step_mean) else np.nan,
        "步时变异CV(%)": round(step_cv, 2) if np.isfinite(step_cv) else np.nan,
        "左右步时对称SI(%)": round(step_si, 2) if np.isfinite(step_si) else np.nan,
        "转身用时(s)": turn_sum.get("primary_turn_duration_s", np.nan),
        "偏航转角(deg)": turn_sum.get("primary_turn_angle_deg", np.nan),
        "躯干Acc_RMS(m/s²)": turn_sum.get("lb_acc_rms_m_s2", np.nan),
        "躯干Gyr_RMS(rad/s)": turn_sum.get("lb_gyr_rms_rad_s", np.nan),
        "转身节律变化(%)": round(turn_rhythm_delta_pct, 2) if np.isfinite(turn_rhythm_delta_pct) else np.nan,
    }

    return {
        "status": "success",
        "inspection": insp,
        "foot_events": foot_events,
        "steps": step_df,
        "summary": summary,
    }


def make_prototype_template_csv() -> str:
    """Return a clean header + example rows template CSV for 3-IMU prototype uploads."""
    return (
        "t_sec,LF_Acc_X,LF_Acc_Y,LF_Acc_Z,LF_Gyr_X,LF_Gyr_Y,LF_Gyr_Z,"
        "RF_Acc_X,RF_Acc_Y,RF_Acc_Z,RF_Gyr_X,RF_Gyr_Y,RF_Gyr_Z,"
        "LB_Acc_X,LB_Acc_Y,LB_Acc_Z,LB_Gyr_X,LB_Gyr_Y,LB_Gyr_Z\n"
        "0.00,0.12,-0.05,9.81,0.01,-0.02,0.00,0.08,0.04,9.80,-0.01,0.01,0.01,9.79,0.03,-0.10,0.00,0.01,-0.01\n"
        "0.01,0.11,-0.04,9.82,0.02,-0.01,0.00,0.09,0.03,9.79,0.00,0.01,0.00,9.80,0.02,-0.09,0.01,0.00,-0.01\n"
    )
