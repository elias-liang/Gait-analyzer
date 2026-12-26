"""Core analytics engine for the Multi-IMU Clinical Gait Analysis System.

Integrates:
- Role A deliverables under `handoff_roleA/` (inventory, quality labels & summary,
  dataset audit/unit/zero/empty JSON reports, and example multi-channel figures).
- Role B deliverables (`gait_events.csv`, `trial_metrics.csv`, `subject_metrics.csv`).
- Optional drop-in extras under `data_extras/` (`reference_events.csv`, `lb_trunk_features.csv`)
  and `sample_trials/` (representative processed/raw IMU files for live waveform playback).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from signal_processor import evaluate_event_timestamps, read_tabular_flexible

REPO_ROOT = Path(__file__).resolve().parent
ROLE_A_DIR = REPO_ROOT / "handoff_roleA"
ROLE_B_DIR = REPO_ROOT / "gait_outputs_final"
EXTRAS_DIR = REPO_ROOT / "data_extras"
SAMPLE_TRIALS_DIR = REPO_ROOT / "sample_trials"

COHORT_LABELS = {
    "HS": "健康对照 (HS)",
    "HOA": "髋骨关节炎 (HOA)",
    "KOA": "膝骨关节炎 (KOA)",
    "ACL": "前交叉韧带损伤 (ACL)",
    "CVA": "脑卒中 (CVA)",
    "PD": "帕金森病 (PD)",
    "CIPN": "化疗致周围神经病 (CIPN)",
    "RIL": "放射性脑白质病 (RIL)",
}

GROUP_LABELS = {
    "healthy": "健康 (healthy)",
    "ortho": "骨科 (ortho)",
    "neuro": "神经科 (neuro)",
}


def _first_existing(*candidates: Path) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _read_json_safe(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _discover_sample_trials() -> dict[str, dict[str, Path]]:
    """Discover any local sample IMU signal files under `sample_trials/` or repo root."""
    found: dict[str, dict[str, Path]] = {}
    search_dirs = [SAMPLE_TRIALS_DIR, REPO_ROOT / "data" / "sample_trials"]
    for base in search_dirs:
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.txt")) + sorted(base.rglob("*.csv")):
            name = p.name
            if name.endswith("_processed_data.txt"):
                tid = name.removesuffix("_processed_data.txt")
                found.setdefault(tid, {})["processed"] = p
            elif "_raw_data_" in name and name.endswith(".txt"):
                tid, rest = name.split("_raw_data_", 1)
                sensor = rest.removesuffix(".txt")
                found.setdefault(tid, {})[f"raw_{sensor}"] = p
            elif name.endswith(".csv"):
                tid = p.stem
                found.setdefault(tid, {})["csv"] = p
        for mp in sorted(base.rglob("*_meta.json")):
            tid = mp.name.removesuffix("_meta.json")
            found.setdefault(tid, {})["meta"] = mp
    return found


def _discover_example_figures() -> list[dict[str, str]]:
    """Return Role A's verified example multi-channel waveform figures with annotations."""
    fig_dir = ROLE_A_DIR / "examples" / "figures"
    if not fig_dir.is_dir():
        return []
    descriptions = {
        "HS_1_1_overview.png": (
            "HS_1_1 全 4 传感器总览（processed）",
            "健康对照基准：展示 HE/LB/LF/RF 四传感器三轴加速度与角速度；灰区为 U-turn（10.60–12.22 s），可见腰背 LB_Gyr_X 出现明显偏航转角峰，足部 Gyr_Y 叠加红(TO)/绿(HS)步态事件。",
        ),
        "HS_1_1_foot_gyro.png": (
            "HS_1_1 双足矢状面角速度与步态事件",
            "左右足 LF/RF 矢状面角速度（rad/s）周期性波形，清楚呈现摆动中峰与 TO/HS 交替节律。",
        ),
        "HS_1_1_aligned.png": (
            "HS_1_1 原始多传感器时间对齐结果",
            "基于去回绕 PacketCounter（100 Hz 公共网格）对齐 4 路 raw 传感器并标记短缺口插值位置。",
        ),
        "HS_1_1_LF_raw.png": (
            "HS_1_1 左足原始信号（raw）",
            "原始设备坐标系下的三轴 Acc/Gyr；静立段加速度模长约 9.8 m/s²，用于单位检查与丢包审计。",
        ),
        "HS_28_2_HE_raw.png": (
            "HS_28_2 XSens 16位计数器回绕样例（raw HE）",
            "XSens 起始 PacketCounter=64658，约 8.8 s 处跨过 65535 回绕，验证 loader 自动 unwrap 的必要性。",
        ),
        "HS_28_2_LF_aligned.png": (
            "HS_28_2 去回绕对齐后的左足波形",
            "unwrap + 对齐后时间轴恢复连续，无时间折返或步态周期错位。",
        ),
        "KOA_17_4_LF.png": (
            "KOA_17_4 重度丢包试次（936 缺失样本）",
            "全数据集丢包第 2 高试次（233 段缺口），展示重度丢包对 raw 连续性的影响及插值边界。",
        ),
        "PD_23_3_RF_aligned.png": (
            "PD_23_3 帕金森受试者高丢包对齐波形（536 缺失样本）",
            "帕金森病理步态叠加 177 段丢包缺口，直观体现真实临床穿戴数据中“病理变异 + 传输缺口”的耦合挑战。",
        ),
    }
    items = []
    for fname, (title, desc) in descriptions.items():
        fpath = fig_dir / fname
        if fpath.exists():
            items.append({"filename": fname, "path": str(fpath), "title": title, "description": desc})
    return items


def _extract_step_and_coordination_tables(
    df_events: pd.DataFrame,
    df_quality_summary: pd.DataFrame,
    df_quality_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-step rhythm series (`df_steps`) and per-trial bilateral coordination metrics (`df_coord`).

    Strictly follows Role B & Role A rules:
    - Never computes step intervals across the excluded U-turn boundary.
    - Computes L->R and R->L step times separately to capture unilateral asymmetry (Step SI%).
    - Computes per-foot IC/TC counts and valid physiological stance/swing durations where TC exists.
    - Cross-references steps against packet_loss intervals from `quality_labels.csv`.
    """
    if df_events is None or df_events.empty:
        return pd.DataFrame(), pd.DataFrame()

    req_cols = {"trial_id", "foot", "event_type", "timestamp_s"}
    if not req_cols.issubset(df_events.columns):
        return pd.DataFrame(), pd.DataFrame()

    ev = df_events.copy()
    ev["timestamp_s"] = pd.to_numeric(ev["timestamp_s"], errors="coerce")
    ev = ev.dropna(subset=["timestamp_s"]).sort_values(["trial_id", "timestamp_s"])

    # U-turn bounds per trial
    uturn_map: dict[str, tuple[float, float]] = {}
    if df_quality_summary is not None and not df_quality_summary.empty and "uturn_start_s" in df_quality_summary.columns:
        for row in df_quality_summary[["trial_id", "uturn_start_s", "uturn_duration_s"]].itertuples(index=False):
            u0 = float(row.uturn_start_s) if pd.notna(row.uturn_start_s) else -1.0
            ud = float(row.uturn_duration_s) if pd.notna(row.uturn_duration_s) else 0.0
            if u0 >= 0 and ud > 0:
                uturn_map[str(row.trial_id)] = (u0, u0 + ud)

    # Packet-loss intervals per trial (approximate time overlay for context tagging)
    pl_map: dict[str, list[tuple[float, float]]] = {}
    if df_quality_labels is not None and not df_quality_labels.empty and "event_type" in df_quality_labels.columns:
        pl_sub = df_quality_labels[df_quality_labels["event_type"] == "packet_loss"]
        for tid, grp in pl_sub.groupby("trial_id", sort=False):
            starts = pd.to_numeric(grp["start_time_s"], errors="coerce").to_numpy(dtype=float)
            ends = pd.to_numeric(grp["end_time_s"], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(starts) & np.isfinite(ends)
            if valid.any():
                pl_map[str(tid)] = list(zip(starts[valid], ends[valid]))

    # IC & TC counts per (trial_id, foot)
    counts = ev.groupby(["trial_id", "foot", "event_type"]).size().unstack(fill_value=0)
    ic_ev = ev[ev["event_type"] == "initial_contact"]

    step_records: list[dict[str, Any]] = []
    coord_records: list[dict[str, Any]] = []

    for tid, grp in ic_ev.groupby("trial_id", sort=False):
        tid_str = str(tid)
        sub_id = str(grp["subject_id"].iloc[0]) if "subject_id" in grp.columns else ""
        t = grp["timestamp_s"].to_numpy(dtype=float)
        f = grp["foot"].astype(str).str.lower().to_numpy()

        u0, u1 = uturn_map.get(tid_str, (-1.0, -1.0))
        pl_intervals = pl_map.get(tid_str, [])
        pl_starts = np.array([x[0] for x in pl_intervals], dtype=float) if pl_intervals else np.array([], dtype=float)
        pl_ends = np.array([x[1] for x in pl_intervals], dtype=float) if pl_intervals else np.array([], dtype=float)

        lr_steps: list[float] = []
        rl_steps: list[float] = []
        pre_steps: list[float] = []
        post_steps: list[float] = []
        straight_steps: list[float] = []
        alt_ok = 0
        alt_tot = 0

        if u0 >= 0 and u1 > u0:
            bout_specs = [
                ("直行去程", t < u0),
                ("转身段", (t >= u0) & (t <= u1)),
                ("直行返程", t > u1),
            ]
        else:
            bout_specs = [("直行", np.ones(len(t), dtype=bool))]

        step_idx = 0
        for bout_name, mask in bout_specs:
            tb = t[mask]
            fb = f[mask]
            if len(tb) < 2:
                continue
            dts = np.diff(tb)
            n_dts = len(dts)
            for k in range(n_dts):
                dt = float(dts[k])
                if dt <= 0.15 or dt >= 2.8:
                    continue
                t0_s = float(tb[k])
                t1_s = float(tb[k + 1])
                f0, f1 = fb[k], fb[k + 1]
                is_alt = f0 != f1

                if bout_name != "转身段":
                    alt_tot += 1
                    if is_alt:
                        alt_ok += 1

                if not is_alt:
                    continue

                step_idx += 1
                mid_s = 0.5 * (t0_s + t1_s)
                near_turn = bool(u0 >= 0 and (abs(t1_s - u0) <= 0.8 or abs(t0_s - u1) <= 0.8))
                is_edge = bool(bout_name != "转身段" and (k == 0 or k == n_dts - 1))
                has_pl = bool(pl_starts.size and np.any((pl_starts <= t1_s) & (pl_ends >= t0_s)))

                step_records.append(
                    {
                        "trial_id": tid_str,
                        "subject_id": sub_id,
                        "step_idx": step_idx,
                        "start_s": round(t0_s, 3),
                        "end_s": round(t1_s, 3),
                        "mid_s": round(mid_s, 3),
                        "step_time_s": round(dt, 4),
                        "inst_cadence_spm": round(60.0 / dt, 2),
                        "pair": "L→R" if f0 == "left" else "R→L",
                        "bout": bout_name,
                        "near_uturn": near_turn,
                        "is_bout_edge": is_edge,
                        "overlap_packet_loss": has_pl,
                    }
                )

                if bout_name != "转身段":
                    straight_steps.append(dt)
                    if f0 == "left":
                        lr_steps.append(dt)
                    else:
                        rl_steps.append(dt)
                    if bout_name == "直行去程":
                        pre_steps.append(dt)
                    elif bout_name == "直行返程":
                        post_steps.append(dt)

        lr_mean = float(np.mean(lr_steps)) if lr_steps else np.nan
        rl_mean = float(np.mean(rl_steps)) if rl_steps else np.nan
        step_si = (
            abs(lr_mean - rl_mean) / (0.5 * (lr_mean + rl_mean)) * 100.0
            if np.isfinite(lr_mean) and np.isfinite(rl_mean) and (lr_mean + rl_mean) > 0
            else np.nan
        )
        step_si_signed = (
            (lr_mean - rl_mean) / (0.5 * (lr_mean + rl_mean)) * 100.0
            if np.isfinite(lr_mean) and np.isfinite(rl_mean) and (lr_mean + rl_mean) > 0
            else np.nan
        )
        pre_mean = float(np.mean(pre_steps)) if pre_steps else np.nan
        post_mean = float(np.mean(post_steps)) if post_steps else np.nan
        turn_shift = (
            abs(post_mean - pre_mean) / pre_mean * 100.0
            if np.isfinite(pre_mean) and np.isfinite(post_mean) and pre_mean > 0
            else np.nan
        )

        l_ic = int(counts.loc[(tid, "left"), "initial_contact"]) if (tid, "left") in counts.index and "initial_contact" in counts.columns else 0
        r_ic = int(counts.loc[(tid, "right"), "initial_contact"]) if (tid, "right") in counts.index and "initial_contact" in counts.columns else 0
        l_tc = int(counts.loc[(tid, "left"), "terminal_contact"]) if (tid, "left") in counts.index and "terminal_contact" in counts.columns else 0
        r_tc = int(counts.loc[(tid, "right"), "terminal_contact"]) if (tid, "right") in counts.index and "terminal_contact" in counts.columns else 0

        coord_records.append(
            {
                "trial_id": tid_str,
                "n_straight_steps": len(straight_steps),
                "step_lr_mean_s": round(lr_mean, 4) if np.isfinite(lr_mean) else np.nan,
                "step_rl_mean_s": round(rl_mean, 4) if np.isfinite(rl_mean) else np.nan,
                "step_si_pct": round(step_si, 2) if np.isfinite(step_si) else np.nan,
                "step_si_signed_pct": round(step_si_signed, 2) if np.isfinite(step_si_signed) else np.nan,
                "alternation_pct": round(alt_ok / alt_tot * 100.0, 2) if alt_tot > 0 else np.nan,
                "pre_turn_step_s": round(pre_mean, 4) if np.isfinite(pre_mean) else np.nan,
                "post_turn_step_s": round(post_mean, 4) if np.isfinite(post_mean) else np.nan,
                "pre_post_turn_shift_pct": round(turn_shift, 2) if np.isfinite(turn_shift) else np.nan,
                "events_left_ic": l_ic,
                "events_right_ic": r_ic,
                "events_left_tc": l_tc,
                "events_right_tc": r_tc,
                "left_tc_ic_ratio_pct": round(l_tc / l_ic * 100.0, 1) if l_ic > 0 else np.nan,
                "right_tc_ic_ratio_pct": round(r_tc / r_ic * 100.0, 1) if r_ic > 0 else np.nan,
            }
        )

    return pd.DataFrame(step_records), pd.DataFrame(coord_records)


def _pivot_trial_metrics_to_wide(df_trial_raw: pd.DataFrame) -> pd.DataFrame:
    """Convert Role B's long-format trial_metrics (2 rows/trial) into 1 unique row per trial."""
    df = df_trial_raw.copy()
    df.columns = df.columns.astype(str).str.strip()

    # Standardize subject_id column
    if "subject_id" not in df.columns:
        sub_cols = [
            c
            for c in df.columns
            if any(k in c.lower() for k in ("subject", "participant", "sub_id", "patient", "受试者"))
            and not any(ex in c.lower() for ex in ("trial", "recording", "session"))
        ]
        if sub_cols:
            df = df.rename(columns={sub_cols[0]: "subject_id"})
        else:
            df["subject_id"] = "Subject_01"
    df["subject_id"] = df["subject_id"].fillna("Unknown").astype(str)

    # Standardize trial_id column
    if "trial_id" not in df.columns:
        trial_cols = [c for c in df.columns if any(k in c.lower() for k in ("trial", "recording", "session"))]
        if trial_cols:
            df = df.rename(columns={trial_cols[0]: "trial_id"})
        else:
            df["trial_id"] = [f"Trial_{i + 1:04d}" for i in range(len(df))]
    df["trial_id"] = df["trial_id"].astype(str)

    foot_cols = [c for c in df.columns if any(k in c.lower() for k in ("foot", "side", "leg", "左右"))]
    if not foot_cols:
        # Already wide format
        wide = df.copy()
        left_cols = [c for c in wide.columns if "left" in c.lower() and "time" in c.lower()]
        right_cols = [c for c in wide.columns if "right" in c.lower() and "time" in c.lower()]
        if left_cols and right_cols and "stride_si_pct" not in wide.columns:
            lv = pd.to_numeric(wide[left_cols[0]], errors="coerce")
            rv = pd.to_numeric(wide[right_cols[0]], errors="coerce")
            denom = (0.5 * (lv + rv)).replace(0, np.nan)
            wide["stride_si_pct"] = ((lv - rv).abs() / denom * 100.0).round(2)
        return wide

    foot_col = foot_cols[0]
    foot_norm = df[foot_col].astype(str).str.strip().str.lower()
    df["_side"] = np.where(
        foot_norm.str.contains("left|^l$|左", regex=True),
        "left",
        np.where(foot_norm.str.contains("right|^r$|右", regex=True), "right", "other"),
    )

    # Identify shared trial-level columns vs foot-specific columns
    foot_specific_candidates = ["n_initial_contacts", "stride_time_mean_s", "stride_time_cv_pct"]
    foot_specific = [c for c in foot_specific_candidates if c in df.columns]
    shared_cols = [
        c
        for c in df.columns
        if c not in set(foot_specific + [foot_col, "_side"])
    ]

    base = df.groupby("trial_id", sort=False)[shared_cols].first().reset_index(drop=True)
    # Ensure trial_id is retained cleanly
    if "trial_id" not in base.columns:
        base.insert(0, "trial_id", df.groupby("trial_id", sort=False)["trial_id"].first().to_numpy())

    for side in ("left", "right"):
        sub = df[df["_side"] == side][["trial_id"] + foot_specific].drop_duplicates("trial_id")
        rename_map = {c: f"{side}_{c}" for c in foot_specific}
        base = base.merge(sub.rename(columns=rename_map), on="trial_id", how="left")

    # Compute bilateral stride time summary & SI(%)
    if "left_stride_time_mean_s" in base.columns and "right_stride_time_mean_s" in base.columns:
        ls = pd.to_numeric(base["left_stride_time_mean_s"], errors="coerce")
        rs = pd.to_numeric(base["right_stride_time_mean_s"], errors="coerce")
        base["stride_time_mean_s"] = ((ls + rs) / 2.0).round(4)
        denom = (0.5 * (ls + rs)).replace(0, np.nan)
        base["stride_si_pct"] = ((ls - rs).abs() / denom * 100.0).round(2)
        base["left_cadence_approx_spm"] = (120.0 / ls.replace(0, np.nan)).round(2)
        base["right_cadence_approx_spm"] = (120.0 / rs.replace(0, np.nan)).round(2)
    if "left_stride_time_cv_pct" in base.columns and "right_stride_time_cv_pct" in base.columns:
        lcv = pd.to_numeric(base["left_stride_time_cv_pct"], errors="coerce")
        rcv = pd.to_numeric(base["right_stride_time_cv_pct"], errors="coerce")
        base["stride_time_cv_pct"] = ((lcv + rcv) / 2.0).round(2)

    return base


def load_base_bundle(
    file_trial: Any = None,
    file_events: Any = None,
    file_compare: Any = None,
    file_ref_events: Any = None,
    file_lb_features: Any = None,
) -> dict[str, Any]:
    """Load and join all static project datasets once (designed to be wrapped in st.cache_data)."""
    is_external = file_trial is not None

    if is_external:
        df_trial_raw = read_tabular_flexible(file_trial)
        df_events = read_tabular_flexible(file_events)
        df_compare = read_tabular_flexible(file_compare)
        df_ref_events = read_tabular_flexible(file_ref_events)
        df_lb_features = read_tabular_flexible(file_lb_features)
        df_subject = pd.DataFrame()
        df_inventory = pd.DataFrame()
        df_quality_summary = pd.DataFrame()
        df_quality_labels = pd.DataFrame()
        df_quality_by_cohort = pd.DataFrame()
        reports = {}
        example_figures = []
        sample_trials = {}
    else:
        trial_path = _first_existing(REPO_ROOT / "trial_metrics.csv", ROLE_B_DIR / "trial_metrics.csv")
        events_path = _first_existing(REPO_ROOT / "gait_events.csv", ROLE_B_DIR / "gait_events.csv")
        subj_path = _first_existing(REPO_ROOT / "subject_metrics.csv", ROLE_B_DIR / "subject_metrics.csv")

        df_trial_raw = read_tabular_flexible(trial_path)
        if df_trial_raw.empty:
            return {"status": "error", "message": "未找到有效的 trial_metrics.csv。"}

        df_events = read_tabular_flexible(events_path)
        df_subject = read_tabular_flexible(subj_path)

        # Role A metadata & quality tables
        df_inventory = read_tabular_flexible(ROLE_A_DIR / "data" / "metadata" / "inventory.csv")
        df_quality_summary = read_tabular_flexible(
            ROLE_A_DIR / "data" / "processed" / "quality" / "quality_summary.csv"
        )
        df_quality_labels = read_tabular_flexible(
            ROLE_A_DIR / "data" / "processed" / "quality" / "quality_labels.csv"
        )
        df_quality_by_cohort = read_tabular_flexible(
            ROLE_A_DIR / "data" / "processed" / "quality" / "quality_by_cohort.csv"
        )

        # Optional drop-in extras (local or uploaded)
        df_compare = read_tabular_flexible(file_compare or _first_existing(EXTRAS_DIR / "sensor_comparison.csv"))
        df_ref_events = read_tabular_flexible(file_ref_events or _first_existing(EXTRAS_DIR / "reference_events.csv"))
        df_lb_features = read_tabular_flexible(file_lb_features or _first_existing(EXTRAS_DIR / "lb_trunk_features.csv"))

        reports = {
            "audit": _read_json_safe(ROLE_A_DIR / "data" / "metadata" / "audit_report.json"),
            "empty": _read_json_safe(ROLE_A_DIR / "data" / "metadata" / "empty_field_report.json"),
            "zero": _read_json_safe(ROLE_A_DIR / "data" / "metadata" / "zero_sensor_report.json"),
            "unit": _read_json_safe(ROLE_A_DIR / "data" / "metadata" / "unit_anomaly_report.json"),
        }
        example_figures = _discover_example_figures()
        sample_trials = _discover_sample_trials()

    # 1. Pivot trial metrics cleanly to 1 unique row per trial
    df_master = _pivot_trial_metrics_to_wide(df_trial_raw)

    # 2. Merge Role A inventory & quality summary
    if not df_inventory.empty and "trial_id" in df_inventory.columns:
        inv_cols = [c for c in df_inventory.columns if c not in df_master.columns or c == "trial_id"]
        df_master = df_master.merge(df_inventory[inv_cols], on="trial_id", how="left")

    if not df_quality_summary.empty and "trial_id" in df_quality_summary.columns:
        qs_cols = [c for c in df_quality_summary.columns if c not in df_master.columns or c == "trial_id"]
        df_master = df_master.merge(df_quality_summary[qs_cols], on="trial_id", how="left")

    # Infer cohort if inventory absent
    if "cohort" not in df_master.columns:
        df_master["cohort"] = df_master["subject_id"].astype(str).str.split("_").str[0]
    if "group" not in df_master.columns:
        group_map = {
            "HS": "healthy",
            "HOA": "ortho",
            "KOA": "ortho",
            "ACL": "ortho",
            "CVA": "neuro",
            "PD": "neuro",
            "CIPN": "neuro",
            "RIL": "neuro",
        }
        df_master["group"] = df_master["cohort"].map(group_map).fillna("unknown")

    # 3. Extract step-level series & bilateral coordination from gait_events.csv
    df_steps, df_coord = _extract_step_and_coordination_tables(df_events, df_quality_summary, df_quality_labels)
    if not df_coord.empty:
        coord_cols = [c for c in df_coord.columns if c not in df_master.columns or c == "trial_id"]
        df_master = df_master.merge(df_coord[coord_cols], on="trial_id", how="left")

    # Event coverage against meta.json reference pairs (remember: gaitmap seeds N-1 strides from N HS!)
    if {"events_left_ic", "n_left_event_pairs"}.issubset(df_master.columns):
        l_exp = (pd.to_numeric(df_master["n_left_event_pairs"], errors="coerce") - 1).clip(lower=1)
        r_exp = (pd.to_numeric(df_master["n_right_event_pairs"], errors="coerce") - 1).clip(lower=1)
        df_master["left_ic_coverage_pct"] = (df_master["events_left_ic"] / l_exp * 100.0).round(2)
        df_master["right_ic_coverage_pct"] = (df_master["events_right_ic"] / r_exp * 100.0).round(2)

    # 4. Merge optional LB trunk kinematics table
    has_lb_features = False
    if not df_lb_features.empty and "trial_id" in df_lb_features.columns:
        lb_cols = [c for c in df_lb_features.columns if c not in df_master.columns or c == "trial_id"]
        df_master = df_master.merge(df_lb_features[lb_cols], on="trial_id", how="left")
        has_lb_features = any(c.startswith("lb_") for c in df_master.columns)

    # Quality strata for subgroup analysis
    if "missing_samples_total" in df_master.columns:
        ms = pd.to_numeric(df_master["missing_samples_total"], errors="coerce").fillna(0)
        df_master["packet_loss_level"] = pd.cut(
            ms,
            bins=[-1, 0, 50, 300, 1e9],
            labels=["无丢包 (0)", "轻度 (1–50)", "中度 (51–300)", "重度 (>300)"],
        ).astype(str)
    else:
        df_master["packet_loss_level"] = "未知"

    # Identify target step time column
    step_cols = [c for c in df_master.columns if "step" in c.lower() and "time" in c.lower() and "cv" not in c.lower()]
    target_col = "step_time_mean_s" if "step_time_mean_s" in df_master.columns else (step_cols[0] if step_cols else None)

    return {
        "status": "success",
        "is_external": is_external,
        "master": df_master,
        "trial_raw": df_trial_raw,
        "events": df_events,
        "steps": df_steps,
        "subject": df_subject,
        "inventory": df_inventory,
        "quality_summary": df_quality_summary,
        "quality_labels": df_quality_labels,
        "quality_by_cohort": df_quality_by_cohort,
        "compare": df_compare,
        "ref_events": df_ref_events,
        "has_lb_features": has_lb_features,
        "reports": reports,
        "example_figures": example_figures,
        "sample_trials": sample_trials,
        "target_col": target_col,
    }


def run_pdrkf_on_bout(
    step_times: np.ndarray,
    pairs_sign: np.ndarray,
    pl_flags: np.ndarray,
    z_thresh: float = 2.5,
    huber_c: float = 1.6,
    gamma_pl: float = 5.5,
    q_mu: float = 4.5e-5,
    q_delta: float = 3.0e-5,
) -> dict[str, np.ndarray]:
    """Phase-Decoupled, Packet-Loss-Aware Redescending Huber-Kalman Filter (PD-RKF) + Dual CUSUM.

    State x_k = [mu_k, delta_k]^T tracks slowly varying mean step-time baseline (mu_k) and
    dynamic bilateral half-step asymmetry (delta_k = 0.5 * (T_{L->R} - T_{R->L})) simultaneously.
    Observation: t_k = [1, s_k] x_k + eps_k, Var(eps_k) = sigma0^2 * (1 + gamma_pl * pl_k),
    eliminating hemiplegic bimodal variance masking and suppressing packet-loss false alarms.
    """
    n = len(step_times)
    if n == 0:
        empty = np.array([], dtype=float)
        return {
            "mu": empty,
            "delta": empty,
            "pred": empty,
            "resid": empty,
            "z_score": empty,
            "dyn_si_pct": empty,
            "is_point_abn": np.array([], dtype=bool),
            "is_seg_abn": np.array([], dtype=bool),
            "cusum_stat": empty,
        }

    lr_vals = step_times[pairs_sign > 0]
    rl_vals = step_times[pairs_sign < 0]
    if lr_vals.size and rl_vals.size:
        m_lr, m_rl = float(np.median(lr_vals)), float(np.median(rl_vals))
        mu_cur, de_cur = 0.5 * (m_lr + m_rl), 0.5 * (m_lr - m_rl)
        devs = np.concatenate([np.abs(lr_vals - m_lr), np.abs(rl_vals - m_rl)])
    else:
        mu_cur, de_cur = float(np.median(step_times)), 0.0
        devs = np.abs(step_times - mu_cur)

    # Phase-decoupled robust noise scale (1.4826 * MAD_split, 26 ms quantization floor)
    sigma0 = max(float(np.median(devs)) * 1.4826 if devs.size else 0.028, 0.026)
    r_base = sigma0 * sigma0

    p00 = p11 = r_base * 0.35
    p01 = 0.0
    mu_f = np.empty(n, dtype=float)
    de_f = np.empty(n, dtype=float)
    p00_f = np.empty(n, dtype=float)
    p01_f = np.empty(n, dtype=float)
    p11_f = np.empty(n, dtype=float)
    pred = np.empty(n, dtype=float)
    resid = np.empty(n, dtype=float)
    z_score = np.empty(n, dtype=float)

    for k in range(n):
        pp00 = p00 + q_mu
        pp01 = p01
        pp11 = p11 + q_delta
        sk = float(pairs_sign[k])
        y_hat = mu_cur + sk * de_cur
        hph = pp00 + 2.0 * sk * pp01 + pp11
        r_k = r_base * (1.0 + gamma_pl * float(pl_flags[k]))
        s_k = hph + r_k
        e_k = float(step_times[k]) - y_hat
        z_k = e_k / (s_k ** 0.5 if s_k > 1e-12 else 1e-6)

        pred[k] = y_hat
        resid[k] = e_k
        z_score[k] = z_k

        # Redescending M-estimator weighting prevents freezing spikes or sustained bouts from pulling baseline
        az = abs(z_k)
        w_h = 1.0 if az <= huber_c else (huber_c / az) ** 2
        r_eff = r_k / (w_h if w_h > 1e-3 else 1e-3)
        inv_s = 1.0 / max(hph + r_eff, 1e-12)
        a0 = pp00 + sk * pp01
        a1 = pp01 + sk * pp11
        k0 = a0 * inv_s
        k1 = a1 * inv_s

        mu_cur += k0 * e_k
        de_cur += k1 * e_k
        p00 = max(pp00 - k0 * a0, 1e-9)
        p01 = pp01 - k0 * a1
        p11 = max(pp11 - k1 * a1, 1e-9)

        mu_f[k] = mu_cur
        de_f[k] = de_cur
        p00_f[k] = p00
        p01_f[k] = p01
        p11_f[k] = p11

    # Scalar 2x2 RTS backward smoothing for clean offline state trajectories
    mu_s = mu_f.copy()
    de_s = de_f.copy()
    for k in range(n - 2, -1, -1):
        a = p00_f[k] + q_mu
        b = p01_f[k]
        d = p11_f[k] + q_delta
        det = a * d - b * b
        if det > 1e-18:
            inv_det = 1.0 / det
            ia, ib, id_ = d * inv_det, -b * inv_det, a * inv_det
            g00 = p00_f[k] * ia + p01_f[k] * ib
            g01 = p00_f[k] * ib + p01_f[k] * id_
            g10 = p01_f[k] * ia + p11_f[k] * ib
            g11 = p01_f[k] * ib + p11_f[k] * id_
            dmu = mu_s[k + 1] - mu_f[k]
            dde = de_s[k + 1] - de_f[k]
            mu_s[k] = mu_f[k] + g00 * dmu + g01 * dde
            de_s[k] = de_f[k] + g10 * dmu + g11 * dde

    dyn_si = np.where(mu_s > 0.05, 2.0 * np.abs(de_s) / mu_s * 100.0, np.nan)
    is_point = np.abs(z_score) > z_thresh

    # Non-bleeding sustained segment detection (Winsorized two-sided CUSUM + 3-step variance burst)
    is_seg = np.zeros(n, dtype=bool)
    cusum_stat = np.zeros(n, dtype=float)
    k_ref = 0.65
    h_mean = max(2.6, 1.10 * z_thresh)
    cp = cn = 0.0
    sp = sn = 0
    for k in range(n):
        zk = 0.0 if pl_flags[k] > 0.5 else float(np.clip(z_score[k], -2.3, 2.3))
        if zk > 0.35:
            cp = max(0.0, cp + zk - k_ref)
            if cp == 0.0:
                sp = k + 1
        else:
            cp = 0.0
            sp = k + 1
        if zk < -0.35:
            cn = max(0.0, cn - zk - k_ref)
            if cn == 0.0:
                sn = k + 1
        else:
            cn = 0.0
            sn = k + 1
        cusum_stat[k] = max(cp, cn) / h_mean
        if cp >= h_mean and (k - sp + 1) >= 3:
            is_seg[sp : k + 1] = True
        if cn >= h_mean and (k - sn + 1) >= 3:
            is_seg[sn : k + 1] = True

    if n >= 3:
        z_clip = np.where(pl_flags > 0.5, 0.0, np.clip(np.abs(z_score), 0.0, 2.6))
        burst_thr = max(1.50, 0.62 * z_thresh)
        for k in range(n - 2):
            w3 = z_clip[k : k + 3]
            if float(np.mean(w3)) >= burst_thr and int((w3 >= 1.30).sum()) >= 2 and float(np.min(w3)) >= 0.80:
                is_seg[k : k + 3] = True
                cusum_stat[k : k + 3] = np.maximum(cusum_stat[k : k + 3], float(np.mean(w3)) / burst_thr)

    return {
        "mu": mu_s,
        "delta": de_s,
        "pred": pred,
        "resid": resid,
        "z_score": z_score,
        "dyn_si_pct": dyn_si,
        "is_point_abn": is_point,
        "is_seg_abn": is_seg,
        "cusum_stat": cusum_stat,
    }


def apply_pdrkf_to_steps(df_steps: pd.DataFrame, z_thresh: float = 2.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply PD-RKF + Dual CUSUM to all straight walking bouts and compute per-trial Poincare SD1/SD2."""
    df = df_steps.copy()
    n = len(df)
    if n == 0:
        return df, pd.DataFrame()

    mu_arr = np.full(n, np.nan)
    delta_arr = np.full(n, np.nan)
    pred_arr = np.full(n, np.nan)
    resid_arr = np.full(n, np.nan)
    z_arr = np.full(n, np.nan)
    si_arr = np.full(n, np.nan)
    pt_arr = np.zeros(n, dtype=bool)
    seg_arr = np.zeros(n, dtype=bool)
    cs_arr = np.full(n, np.nan)

    straight_mask = (df["bout"] != "转身段").to_numpy()
    pos_s = np.flatnonzero(straight_mask)
    ps_all = np.where(df["pair"].to_numpy() == "L→R", 1.0, -1.0)
    pl_all = df["overlap_packet_loss"].to_numpy(dtype=float) if "overlap_packet_loss" in df.columns else np.zeros(n)
    st_all = df["step_time_s"].to_numpy(dtype=float)

    sub_df = df.iloc[pos_s]
    for _, grp_idx in sub_df.groupby(["trial_id", "bout"], sort=False).indices.items():
        oi = pos_s[grp_idx]
        r = run_pdrkf_on_bout(st_all[oi], ps_all[oi], pl_all[oi], z_thresh=z_thresh)
        mu_arr[oi] = r["mu"]
        delta_arr[oi] = r["delta"]
        pred_arr[oi] = r["pred"]
        resid_arr[oi] = r["resid"]
        z_arr[oi] = r["z_score"]
        si_arr[oi] = r["dyn_si_pct"]
        pt_arr[oi] = r["is_point_abn"]
        seg_arr[oi] = r["is_seg_abn"]
        cs_arr[oi] = r["cusum_stat"]

    df["pdrkf_mu_s"] = np.round(mu_arr, 4)
    df["pdrkf_delta_s"] = np.round(delta_arr, 4)
    df["pdrkf_pred_s"] = np.round(pred_arr, 4)
    df["pdrkf_resid_s"] = np.round(resid_arr, 4)
    df["pdrkf_z"] = np.round(z_arr, 2)
    df["pdrkf_dyn_si_pct"] = np.round(si_arr, 2)
    df["pdrkf_point_abn"] = pt_arr
    df["pdrkf_seg_abn"] = seg_arr
    df["pdrkf_is_anomaly"] = pt_arr | seg_arr
    df["pdrkf_cusum_ratio"] = np.round(cs_arr, 2)
    df["pdrkf_anomaly_type"] = np.where(
        pt_arr & seg_arr,
        "突变 + 持续失稳片段",
        np.where(pt_arr, "单步节律突变", np.where(seg_arr, "持续失稳片段", "正常")),
    )

    is_edge = df["is_bout_edge"] if "is_bout_edge" in df.columns else pd.Series(False, index=df.index)
    df["pdrkf_context"] = np.where(
        ~df["pdrkf_is_anomaly"],
        "正常",
        np.where(
            df["near_uturn"] & df["overlap_packet_loss"],
            "转身边界 + 伴随丢包",
            np.where(
                df["near_uturn"],
                "转身边界附近",
                np.where(
                    is_edge,
                    "起止加减速步",
                    np.where(
                        df["overlap_packet_loss"],
                        "伴随丢包区间",
                        np.where(seg_arr & ~pt_arr, "稳态持续失稳片段", "稳态直行节律突变"),
                    ),
                ),
            ),
        ),
    )

    trial_rows: list[dict[str, Any]] = []
    for tid, grp_idx in sub_df.groupby("trial_id", sort=False).indices.items():
        oi = pos_s[grp_idx]
        rv = resid_arr[oi]
        rv = rv[np.isfinite(rv)]
        if rv.size >= 4:
            sd1 = float(np.sqrt(0.5 * np.var(np.diff(rv), ddof=1)))
            sd2 = float(np.sqrt(0.5 * np.var(rv[:-1] + rv[1:], ddof=1)))
            innov_rms = float(np.sqrt(np.mean(rv ** 2)))
        else:
            sd1 = sd2 = innov_rms = np.nan
        dsi = si_arr[oi]
        dsi = dsi[np.isfinite(dsi)]
        dyn_si_std = float(np.std(dsi, ddof=1)) if dsi.size >= 3 else np.nan
        trial_rows.append(
            {
                "trial_id": tid,
                "poincare_sd1_ms": round(sd1 * 1000.0, 2) if np.isfinite(sd1) else np.nan,
                "poincare_sd2_ms": round(sd2 * 1000.0, 2) if np.isfinite(sd2) else np.nan,
                "pdrkf_innov_rms_ms": round(innov_rms * 1000.0, 2) if np.isfinite(innov_rms) else np.nan,
                "pdrkf_dyn_si_std": round(dyn_si_std, 2) if np.isfinite(dyn_si_std) else np.nan,
                "pdrkf_n_anomalies": int((pt_arr[oi] | seg_arr[oi]).sum()),
                "pdrkf_n_point_abn": int(pt_arr[oi].sum()),
                "pdrkf_n_seg_abn": int(seg_arr[oi].sum()),
            }
        )
    return df, pd.DataFrame(trial_rows)


def run_pdrkf_synthetic_benchmark(z_thresh: float = 2.5, n_trials: int = 120, seed: int = 2026) -> pd.DataFrame:
    """Controlled 4-scenario synthetic ground-truth benchmark comparing single-median MAD vs PD-RKF + CUSUM."""
    rng = np.random.default_rng(seed)
    scenarios = [
        ("偏瘫双峰 (SI=30%) + 单步冻结", "f1"),
        ("缓慢疲劳减速 (+15% 斜坡，无突变)", "fpr"),
        ("连续 5 步亚阈值失稳片段 (+14%)", "f1"),
        ("伴随丢包时间戳抖动 + 真实突变", "f1"),
    ]
    rows: list[dict[str, Any]] = []
    for sc_idx, (sc_name, metric_kind) in enumerate(scenarios):
        tp_o = fp_o = fn_o = tp_n = fp_n = fn_n = 0
        n_steps_tot = n_trials * 32
        for _ in range(n_trials):
            n_s = 32
            signs = np.where(np.arange(n_s) % 2 == 0, 1.0, -1.0)
            pl = np.zeros(n_s, dtype=float)
            gt = np.zeros(n_s, dtype=bool)
            base = 0.55 + rng.normal(0.0, 0.018, n_s)
            if sc_idx == 0:
                base += 0.085 * signs
                base[[11, 23]] += 0.16
                gt[[11, 23]] = True
            elif sc_idx == 1:
                base += np.linspace(0.0, 0.10, n_s)
            elif sc_idx == 2:
                base[14:19] += 0.075 + rng.normal(0.0, 0.025, 5)
                gt[14:19] = True
            elif sc_idx == 3:
                pl[[8, 20]] = 1.0
                base[[8, 20]] += rng.choice([-1.0, 1.0], 2) * 0.11
                base[15] += 0.15
                gt[15] = True

            med = float(np.median(base))
            mad = max(float(np.median(np.abs(base - med))), 0.03)
            pred_old = (np.abs(base - med) / mad) > z_thresh
            res = run_pdrkf_on_bout(base, signs, pl, z_thresh=z_thresh)
            pred_new = res["is_point_abn"] | res["is_seg_abn"]

            tp_o += int((pred_old & gt).sum())
            fp_o += int((pred_old & ~gt).sum())
            fn_o += int((~pred_old & gt).sum())
            tp_n += int((pred_new & gt).sum())
            fp_n += int((pred_new & ~gt).sum())
            fn_n += int((~pred_new & gt).sum())

        if metric_kind == "fpr":
            fpr_o = round(fp_o / n_steps_tot * 100.0, 2)
            fpr_n = round(fp_n / n_steps_tot * 100.0, 2)
            rows.append(
                {
                    "测试场景": sc_name,
                    "评价指标": "误报率 (越低越好)",
                    "基线单峰 MAD": f"{fpr_o:.2f}%",
                    "PD-RKF + CUSUM": f"{fpr_n:.2f}%",
                    "基线数值": fpr_o,
                    "优化数值": fpr_n,
                }
            )
        else:
            f1_o = round(2 * tp_o / max(2 * tp_o + fp_o + fn_o, 1), 3)
            f1_n = round(2 * tp_n / max(2 * tp_n + fp_n + fn_n, 1), 3)
            rows.append(
                {
                    "测试场景": sc_name,
                    "评价指标": "F1-Score (越高越好)",
                    "基线单峰 MAD": f"{f1_o:.3f}",
                    "PD-RKF + CUSUM": f"{f1_n:.3f}",
                    "基线数值": f1_o,
                    "优化数值": f1_n,
                }
            )
    return pd.DataFrame(rows)


def apply_anomaly_and_split(
    bundle: dict[str, Any],
    mad_threshold: float = 2.5,
    test_split: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run parameter-dependent computations:
    1. Within-trial step-level baseline MAD AND upgraded PD-RKF + Dual CUSUM rhythm anomaly detection (`df_steps`).
    2. Within-subject trial-level MAD anomaly detection on deduplicated trials (`df_master`).
    3. Strictly subject-wise train/test split (`subject_id`).
    """
    df_master = bundle["master"].copy()
    df_steps = bundle["steps"].copy()
    target_col = bundle["target_col"]

    # --- 1. Within-trial STEP-LEVEL rhythm anomaly detection (Baseline MAD + Upgraded PD-RKF) ---
    if not df_steps.empty:
        straight_mask = df_steps["bout"] != "转身段"
        straight_med = df_steps[straight_mask].groupby("trial_id")["step_time_s"].median()
        df_steps["trial_step_median_s"] = df_steps["trial_id"].map(straight_med)

        # Compute MAD per trial strictly on straight-walking steps
        abs_dev_straight = (df_steps.loc[straight_mask, "step_time_s"] - df_steps.loc[straight_mask, "trial_step_median_s"]).abs()
        straight_mad = abs_dev_straight.groupby(df_steps.loc[straight_mask, "trial_id"]).median()
        df_steps["trial_step_mad_s"] = df_steps["trial_id"].map(straight_mad).fillna(0.0)

        # Physiological floor 0.03s prevents flagging tiny 10ms quantization jitter as anomaly
        eff_scale = np.maximum(df_steps["trial_step_mad_s"].to_numpy(dtype=float), 0.03)
        abs_dev = (df_steps["step_time_s"] - df_steps["trial_step_median_s"]).abs().to_numpy(dtype=float)
        df_steps["mad_z"] = np.round(abs_dev / eff_scale, 2)
        df_steps["is_step_anomaly"] = (df_steps["bout"] != "转身段") & (df_steps["mad_z"] > mad_threshold)

        # Contextual explanation tag for every anomalous step (Baseline MAD)
        is_edge = df_steps["is_bout_edge"] if "is_bout_edge" in df_steps.columns else pd.Series(False, index=df_steps.index)
        df_steps["anomaly_context"] = np.where(
            ~df_steps["is_step_anomaly"],
            "正常",
            np.where(
                df_steps["near_uturn"] & df_steps["overlap_packet_loss"],
                "转身边界 + 伴随丢包",
                np.where(
                    df_steps["near_uturn"],
                    "转身边界附近",
                    np.where(
                        is_edge,
                        "起止加减速步",
                        np.where(df_steps["overlap_packet_loss"], "伴随丢包区间", "稳态直行节律突变"),
                    ),
                ),
            ),
        )

        # Upgraded Phase-Decoupled, Packet-Loss-Aware Huber-Kalman + Dual CUSUM + Poincare SD1/SD2
        df_steps, pdrkf_trial = apply_pdrkf_to_steps(df_steps, z_thresh=mad_threshold)

        step_anom_summary = (
            df_steps.groupby("trial_id", sort=False)
            .agg(
                n_step_anomalies=("is_step_anomaly", "sum"),
                max_step_mad_z=("mad_z", "max"),
            )
            .reset_index()
        )
        step_anom_summary["has_step_anomaly"] = step_anom_summary["n_step_anomalies"] > 0
        if not pdrkf_trial.empty:
            step_anom_summary = step_anom_summary.merge(pdrkf_trial, on="trial_id", how="left")

        drop_cols = [c for c in step_anom_summary.columns if c != "trial_id" and c in df_master.columns]
        df_master = df_master.drop(columns=drop_cols).merge(step_anom_summary, on="trial_id", how="left")
        df_master["n_step_anomalies"] = df_master["n_step_anomalies"].fillna(0).astype(int)
        df_master["has_step_anomaly"] = df_master["has_step_anomaly"].fillna(False).astype(bool)
        if "pdrkf_n_anomalies" in df_master.columns:
            df_master["pdrkf_n_anomalies"] = df_master["pdrkf_n_anomalies"].fillna(0).astype(int)
            df_master["pdrkf_n_point_abn"] = df_master["pdrkf_n_point_abn"].fillna(0).astype(int)
            df_master["pdrkf_n_seg_abn"] = df_master["pdrkf_n_seg_abn"].fillna(0).astype(int)
            df_master["pdrkf_has_anomaly"] = df_master["pdrkf_n_anomalies"] > 0
        else:
            df_master["pdrkf_has_anomaly"] = df_master["has_step_anomaly"]
    else:
        df_master["n_step_anomalies"] = 0
        df_master["has_step_anomaly"] = False
        df_master["pdrkf_n_anomalies"] = 0
        df_master["pdrkf_has_anomaly"] = False

    # --- 2. Within-subject TRIAL-LEVEL MAD anomaly detection (deduplicated: 1 row = 1 trial) ---
    if target_col and target_col in df_master.columns:
        vals = pd.to_numeric(df_master[target_col], errors="coerce")
        sub_med = vals.groupby(df_master["subject_id"]).transform("median")
        filled = vals.fillna(sub_med).fillna(0.0)
        abs_dev = (filled - sub_med).abs()
        sub_mad = abs_dev.groupby(df_master["subject_id"]).transform("median")
        # Physiological floor 0.03s when a subject has 1–2 identical trials
        eff_thr = mad_threshold * np.maximum(sub_mad.to_numpy(dtype=float), 0.03)
        df_master["subject_step_median_s"] = sub_med.round(4)
        df_master["trial_mad_z"] = (abs_dev / np.maximum(sub_mad, 0.03)).round(2)
        df_master["is_trial_anomaly"] = abs_dev.to_numpy(dtype=float) > eff_thr
    else:
        df_master["is_trial_anomaly"] = False

    # --- 3. Subject-wise train/test split (zero subject leakage) ---
    unique_subjects = sorted(df_master["subject_id"].dropna().astype(str).unique().tolist())
    if len(unique_subjects) > 1:
        num_test = max(1, min(len(unique_subjects) - 1, int(round(len(unique_subjects) * test_split))))
        rng = np.random.default_rng(seed)
        test_subjects = sorted([str(s) for s in rng.choice(unique_subjects, size=num_test, replace=False)])
        train_subjects = [s for s in unique_subjects if s not in set(test_subjects)]
    else:
        test_subjects = []
        train_subjects = unique_subjects

    df_master["split"] = np.where(df_master["subject_id"].isin(test_subjects), "test", "train")

    return {
        "master": df_master,
        "steps": df_steps,
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "train_trials": int((df_master["split"] == "train").sum()),
        "test_trials": int((df_master["split"] == "test").sum()),
    }


def run_subject_split_classification(
    df_master: pd.DataFrame,
    task: str = "healthy_vs_pathological",
    model_type: str = "gbdt",
    n_splits: int = 5,
    include_ablation: bool = True,
    include_holdout: bool = True,
) -> dict[str, Any]:
    """Run strictly subject-grouped holdout + StratifiedGroupKFold classification & sensor ablation.

    Defaults to GradientBoostingClassifier (GBDT), incorporates dynamic rhythm features from the
    phase-decoupled anomaly engine, and computes subject-level multi-trial probability aggregation
    alongside single-trial metrics.

    Tasks:
    - 'healthy_vs_pathological': HS (0) vs ortho+neuro (1)
    - 'healthy_vs_cva': HS (0) vs CVA stroke (1)
    - 'healthy_vs_pd': HS (0) vs PD Parkinson's (1)
    - 'three_group': healthy vs ortho vs neuro (multi-class)
    """
    if df_master.empty or "group" not in df_master.columns:
        return {"available": False, "message": "缺少队列/分组字段（group / cohort），无法进行分类评估。"}

    df = df_master.copy()
    is_binary = True
    if task == "healthy_vs_pathological":
        df = df[df["group"].isin(["healthy", "ortho", "neuro"])].copy()
        y = (df["group"] != "healthy").astype(int).to_numpy()
        class_names = ["健康 (HS)", "病理步态 (Ortho+Neuro)"]
    elif task == "healthy_vs_cva":
        df = df[df["cohort"].isin(["HS", "CVA"])].copy()
        y = (df["cohort"] == "CVA").astype(int).to_numpy()
        class_names = ["健康 (HS)", "脑卒中 (CVA)"]
    elif task == "healthy_vs_pd":
        df = df[df["cohort"].isin(["HS", "PD"])].copy()
        y = (df["cohort"] == "PD").astype(int).to_numpy()
        class_names = ["健康 (HS)", "帕金森 (PD)"]
    elif task == "three_group":
        is_binary = False
        df = df[df["group"].isin(["healthy", "ortho", "neuro"])].copy()
        label_map = {"healthy": 0, "ortho": 1, "neuro": 2}
        y = df["group"].map(label_map).to_numpy(dtype=int)
        class_names = ["健康 (healthy)", "骨科 (ortho)", "神经科 (neuro)"]
    else:
        return {"available": False, "message": f"未知任务：{task}"}

    if len(df) < 20 or len(np.unique(y)) < 2 or df["subject_id"].nunique() < 5:
        return {"available": False, "message": "当前任务有效受试者或类别样本不足，无法执行受试者级评估。"}

    # Define strictly nested sensor-combination feature sets (integrating dynamic rhythm features)
    lf_cols = [
        c
        for c in ("left_stride_time_mean_s", "left_stride_time_cv_pct", "left_cadence_approx_spm", "left_n_initial_contacts")
        if c in df.columns
    ]
    rf_cols = [
        c
        for c in ("right_stride_time_mean_s", "right_stride_time_cv_pct", "right_cadence_approx_spm", "right_n_initial_contacts")
        if c in df.columns
    ]
    both_extra = [
        c
        for c in (
            "cadence_spm",
            "step_time_mean_s",
            "step_time_cv_pct",
            "stride_si_pct",
            "step_si_pct",
            "alternation_pct",
            "poincare_sd1_ms",
            "poincare_sd2_ms",
            "pdrkf_innov_rms_ms",
            "pdrkf_dyn_si_std",
        )
        if c in df.columns
    ]
    both_cols = list(dict.fromkeys(lf_cols + rf_cols + both_extra))
    ctx_extra = [c for c in ("uturn_duration_s", "stationary_duration_s", "pre_post_turn_shift_pct") if c in df.columns]
    ctx_cols = list(dict.fromkeys(both_cols + ctx_extra))
    lb_extra = [c for c in df.columns if c.startswith("lb_")]
    lb_cols = list(dict.fromkeys(ctx_cols + lb_extra)) if lb_extra else []

    sensor_configs: list[tuple[str, list[str]]] = []
    if lf_cols:
        sensor_configs.append(("单脚 - 左脚 (LF)", lf_cols))
    if rf_cols:
        sensor_configs.append(("单脚 - 右脚 (RF)", rf_cols))
    if len(both_cols) > max(len(lf_cols), len(rf_cols)):
        sensor_configs.append(("双脚 (LF + RF)", both_cols))
    if len(ctx_cols) > len(both_cols):
        sensor_configs.append(("双脚 + 转身/静立上下文", ctx_cols))
    if lb_cols:
        sensor_configs.append(("双脚 + 腰背 IMU (LF + RF + LB)", lb_cols))

    if not sensor_configs:
        return {"available": False, "message": "未找到可用于建模的步态特征列。"}

    def _fit_clf(X_tr: np.ndarray, y_tr: np.ndarray):
        if model_type == "logreg":
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=800, class_weight="balanced", random_state=42))
            clf.fit(X_tr, y_tr)
            return clf
        if model_type == "rf":
            clf = RandomForestClassifier(
                n_estimators=80,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_tr, y_tr)
            return clf
        clf = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.85,
            min_samples_leaf=8,
            random_state=42,
        )
        sw = compute_sample_weight("balanced", y_tr)
        clf.fit(X_tr, y_tr, sample_weight=sw)
        return clf

    def _aggregate_subject_preds(sub_ids: np.ndarray, y_true: np.ndarray, prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Average multi-trial predicted probabilities per subject_id for subject-level diagnosis."""
        if is_binary:
            sdf = pd.DataFrame({"sub": sub_ids, "y": y_true, "p": prob}).groupby("sub", sort=False).mean()
            sy = np.rint(sdf["y"].to_numpy(dtype=float)).astype(int)
            sp = sdf["p"].to_numpy(dtype=float)
            spred = (sp >= 0.5).astype(int)
            return sy, sp, spred
        n_cls = prob.shape[1]
        p_cols = [f"p{i}" for i in range(n_cls)]
        pdf = pd.DataFrame(prob, columns=p_cols)
        pdf["sub"] = sub_ids
        pdf["y"] = y_true
        sdf = pdf.groupby("sub", sort=False).mean()
        sy = np.rint(sdf["y"].to_numpy(dtype=float)).astype(int)
        sp = sdf[p_cols].to_numpy(dtype=float)
        spred = np.argmax(sp, axis=1)
        return sy, sp, spred

    groups = df["subject_id"].to_numpy()
    k = min(n_splits, int(df["subject_id"].nunique()))
    sgkf = StratifiedGroupKFold(n_splits=k)

    # 1. Nested 5-Fold StratifiedGroupKFold Sensor Ablation (with subject multi-trial aggregation)
    ablation_rows: list[dict[str, Any]] = []
    best_cfg_name, best_cols = sensor_configs[-1]
    if include_ablation:
        avg_mode = "binary" if is_binary else "macro"
        for cfg_name, cols in sensor_configs:
            X_df = df[cols].apply(pd.to_numeric, errors="coerce")

            t_aucs, s_aucs, s_f1s, s_precs, s_recs, s_accs = [], [], [], [], [], []
            for tr, te in sgkf.split(X_df, y, groups):
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                meds = X_df.iloc[tr].median()
                X_tr = X_df.iloc[tr].fillna(meds).fillna(0.0).to_numpy(dtype=float)
                X_te = X_df.iloc[te].fillna(meds).fillna(0.0).to_numpy(dtype=float)
                clf = _fit_clf(X_tr, y[tr])

                if is_binary:
                    prob = clf.predict_proba(X_te)[:, 1]
                    t_aucs.append(roc_auc_score(y[te], prob))
                    sy, sp, spred = _aggregate_subject_preds(groups[te], y[te], prob)
                    if len(np.unique(sy)) >= 2:
                        s_aucs.append(roc_auc_score(sy, sp))
                else:
                    prob = clf.predict_proba(X_te)
                    t_aucs.append(roc_auc_score(y[te], prob, multi_class="ovr", average="macro"))
                    sy, sp, spred = _aggregate_subject_preds(groups[te], y[te], prob)
                    if len(np.unique(sy)) >= prob.shape[1]:
                        s_aucs.append(roc_auc_score(sy, sp, multi_class="ovr", average="macro"))

                s_accs.append(accuracy_score(sy, spred))
                s_f1s.append(f1_score(sy, spred, average=avg_mode, zero_division=0))
                s_precs.append(precision_score(sy, spred, average=avg_mode, zero_division=0))
                s_recs.append(recall_score(sy, spred, average=avg_mode, zero_division=0))

            ablation_rows.append(
                {
                    "传感器配置": cfg_name,
                    "特征数": len(cols),
                    "ROC-AUC (均值)": round(float(np.mean(s_aucs)), 4) if s_aucs else np.nan,
                    "单试次 AUC": round(float(np.mean(t_aucs)), 4) if t_aucs else np.nan,
                    "ROC-AUC (标准差)": round(float(np.std(s_aucs)), 4) if s_aucs else np.nan,
                    "F1-Score": round(float(np.mean(s_f1s)), 4) if s_f1s else np.nan,
                    "Precision": round(float(np.mean(s_precs)), 4) if s_precs else np.nan,
                    "Recall": round(float(np.mean(s_recs)), 4) if s_recs else np.nan,
                    "Accuracy": round(float(np.mean(s_accs)), 4) if s_accs else np.nan,
                }
            )

    ablation_df = pd.DataFrame(ablation_rows)
    if not ablation_df.empty and len(ablation_df) >= 2:
        single_mask = ablation_df["传感器配置"].str.startswith("单脚")
        base_auc = float(ablation_df.loc[single_mask, "ROC-AUC (均值)"].mean()) if single_mask.any() else float(ablation_df["ROC-AUC (均值)"].iloc[0])
        base_f1 = float(ablation_df.loc[single_mask, "F1-Score"].mean()) if single_mask.any() else float(ablation_df["F1-Score"].iloc[0])
        ablation_df["相对单脚 ΔAUC"] = (ablation_df["ROC-AUC (均值)"] - base_auc).round(4)
        ablation_df["相对单脚 ΔF1"] = (ablation_df["F1-Score"] - base_f1).round(4)

    # 2. Holdout Subject-Split Evaluation using strictly held-out test subjects
    holdout: dict[str, Any] = {"available": False}
    tr_mask = (df["split"] == "train").to_numpy()
    te_mask = (df["split"] == "test").to_numpy()
    if include_holdout and tr_mask.any() and te_mask.any() and len(np.unique(y[tr_mask])) >= 2 and len(np.unique(y[te_mask])) >= 2:
        X_full_df = df[best_cols].apply(pd.to_numeric, errors="coerce")
        meds = X_full_df.iloc[tr_mask].median()
        X_tr = X_full_df.iloc[tr_mask].fillna(meds).fillna(0.0).to_numpy(dtype=float)
        X_te = X_full_df.iloc[te_mask].fillna(meds).fillna(0.0).to_numpy(dtype=float)

        clf = _fit_clf(X_tr, y[tr_mask])
        y_pred_trial = clf.predict(X_te)
        y_te = y[te_mask]
        avg_mode = "binary" if is_binary else "macro"

        roc_data = None
        trial_roc_data = None
        ovr_roc_data = None
        if is_binary:
            y_prob_trial = clf.predict_proba(X_te)[:, 1]
            trial_auc = float(roc_auc_score(y_te, y_prob_trial))
            fpr_t, tpr_t, _ = roc_curve(y_te, y_prob_trial)
            trial_roc_data = {"fpr": fpr_t, "tpr": tpr_t, "auc": trial_auc}

            sy_te, sp_te, spred_te = _aggregate_subject_preds(groups[te_mask], y_te, y_prob_trial)
            auc_val = float(roc_auc_score(sy_te, sp_te)) if len(np.unique(sy_te)) >= 2 else trial_auc
            fpr_s, tpr_s, _ = roc_curve(sy_te, sp_te)
            roc_data = {"fpr": fpr_s, "tpr": tpr_s, "auc": auc_val}
        else:
            y_prob_trial = clf.predict_proba(X_te)
            trial_auc = float(roc_auc_score(y_te, y_prob_trial, multi_class="ovr", average="macro"))
            sy_te, sp_te, spred_te = _aggregate_subject_preds(groups[te_mask], y_te, y_prob_trial)
            auc_val = (
                float(roc_auc_score(sy_te, sp_te, multi_class="ovr", average="macro"))
                if len(np.unique(sy_te)) >= y_prob_trial.shape[1]
                else trial_auc
            )
            if len(np.unique(sy_te)) >= y_prob_trial.shape[1]:
                ovr_roc_data = []
                for c_idx, c_name in enumerate(class_names):
                    y_bin = (sy_te == c_idx).astype(int)
                    if len(np.unique(y_bin)) >= 2:
                        fpr_c, tpr_c, _ = roc_curve(y_bin, sp_te[:, c_idx])
                        auc_c = float(roc_auc_score(y_bin, sp_te[:, c_idx]))
                        ovr_roc_data.append(
                            {"label": str(c_name).split(" (")[0], "fpr": fpr_c, "tpr": tpr_c, "auc": auc_c}
                        )

        cm = confusion_matrix(sy_te, spred_te)

        # Native feature importances for GBDT / RF; abs coefficients for LogReg
        if hasattr(clf, "feature_importances_"):
            imp_vals = clf.feature_importances_
        else:
            coefs = clf.named_steps["logisticregression"].coef_
            imp_vals = np.mean(np.abs(coefs), axis=0)
        feat_imp = pd.DataFrame({"特征": best_cols, "重要性": np.round(imp_vals, 4)}).sort_values("重要性", ascending=False)

        holdout = {
            "available": True,
            "config_used": best_cfg_name,
            "train_subjects": int(df.iloc[tr_mask]["subject_id"].nunique()),
            "test_subjects": int(len(sy_te)),
            "train_trials": int(tr_mask.sum()),
            "test_trials": int(te_mask.sum()),
            "accuracy": round(float(accuracy_score(sy_te, spred_te)), 4),
            "precision": round(float(precision_score(sy_te, spred_te, average=avg_mode, zero_division=0)), 4),
            "recall": round(float(recall_score(sy_te, spred_te, average=avg_mode, zero_division=0)), 4),
            "f1": round(float(f1_score(sy_te, spred_te, average=avg_mode, zero_division=0)), 4),
            "auc": round(auc_val, 4),
            "trial_auc": round(trial_auc, 4),
            "trial_f1": round(float(f1_score(y_te, y_pred_trial, average=avg_mode, zero_division=0)), 4),
            "trial_accuracy": round(float(accuracy_score(y_te, y_pred_trial)), 4),
            "cm": cm,
            "class_names": class_names,
            "roc": roc_data,
            "trial_roc": trial_roc_data,
            "ovr_roc": ovr_roc_data,
            "feature_importance": feat_imp,
            "subgroup_df": pd.DataFrame(),
        }

    return {
        "available": True,
        "task": task,
        "is_binary": is_binary,
        "n_folds": k,
        "ablation_df": ablation_df,
        "holdout": holdout,
        "has_lb_features": bool(lb_cols),
    }


def evaluate_event_detection_consistency(
    df_master: pd.DataFrame,
    df_events: pd.DataFrame,
    df_ref_events: pd.DataFrame | None = None,
    tol_s: float = 0.10,
) -> dict[str, Any]:
    """Evaluate gait event detection consistency across all 1,356 trials.

    1. Always computes count-level IC coverage vs meta.json (`n_left/right_event_pairs - 1`)
       and TC/IC detection rate stratified by device, packet-loss level, and cohort.
    2. When `df_ref_events` (from `scripts/extract_dataset_extras.py`) is available,
       computes exact timestamp-level IC & TC MAE (ms), RMSE (ms), Bias (ms), Precision, Recall, F1.
    """
    out: dict[str, Any] = {"available": False}
    if df_master.empty:
        return out

    needed = {"left_ic_coverage_pct", "right_ic_coverage_pct", "left_tc_ic_ratio_pct", "right_tc_ic_ratio_pct"}
    if needed.issubset(df_master.columns):
        m = df_master.copy()
        m["ic_coverage_pct"] = (m["left_ic_coverage_pct"] + m["right_ic_coverage_pct"]) / 2.0
        m["tc_ic_ratio_pct"] = (m["left_tc_ic_ratio_pct"] + m["right_tc_ic_ratio_pct"]) / 2.0

        by_device = (
            m.groupby("device", dropna=False)
            .agg(
                试次数=("trial_id", "count"),
                IC覆盖率均值=("ic_coverage_pct", "mean"),
                TC检出比均值=("tc_ic_ratio_pct", "mean"),
                平均缺失样本=("missing_samples_total", "mean") if "missing_samples_total" in m.columns else ("trial_id", "count"),
            )
            .reset_index()
            .round(2)
            if "device" in m.columns
            else pd.DataFrame()
        )

        by_pl = (
            m.groupby("packet_loss_level", dropna=False)
            .agg(
                试次数=("trial_id", "count"),
                IC覆盖率均值=("ic_coverage_pct", "mean"),
                TC检出比均值=("tc_ic_ratio_pct", "mean"),
                步时CV均值=("step_time_cv_pct", "mean") if "step_time_cv_pct" in m.columns else ("ic_coverage_pct", "mean"),
            )
            .reset_index()
            .round(2)
        )

        by_cohort = (
            m.groupby("cohort", dropna=False)
            .agg(
                试次数=("trial_id", "count"),
                IC覆盖率均值=("ic_coverage_pct", "mean"),
                TC检出比均值=("tc_ic_ratio_pct", "mean"),
            )
            .reset_index()
            .round(2)
        )

        out["available"] = True
        out["summary"] = {
            "n_trials": len(m),
            "ic_coverage_mean_pct": round(float(m["ic_coverage_pct"].mean()), 2),
            "tc_ic_ratio_mean_pct": round(float(m["tc_ic_ratio_pct"].mean()), 2),
            "low_tc_trials": int((m["tc_ic_ratio_pct"] < 25.0).sum()),
        }
        out["by_device"] = by_device
        out["by_packet_loss"] = by_pl
        out["by_cohort"] = by_cohort

    # Exact timestamp-level evaluation if reference_events.csv is present
    out["timestamp_eval"] = pd.DataFrame()
    if (
        df_ref_events is not None
        and not df_ref_events.empty
        and df_events is not None
        and not df_events.empty
        and {"trial_id", "foot", "event_type", "timestamp_s"}.issubset(df_ref_events.columns)
    ):
        eval_rows = []
        for etype in ("initial_contact", "terminal_contact"):
            pred_sub = df_events[df_events["event_type"] == etype]
            ref_sub = df_ref_events[df_ref_events["event_type"] == etype]
            if ref_sub.empty:
                continue
            pred_grp = {k: g["timestamp_s"].to_numpy(dtype=float) for k, g in pred_sub.groupby(["trial_id", "foot"])}
            all_errs = []
            tot_tp = tot_fp = tot_fn = 0
            for key, g in ref_sub.groupby(["trial_id", "foot"]):
                ref_t = g["timestamp_s"].to_numpy(dtype=float)
                pred_t = pred_grp.get(key, np.array([], dtype=float))
                res = evaluate_event_timestamps(pred_t, ref_t, tol_s=tol_s)
                tot_tp += res["n_matched"]
                tot_fn += res["n_missed"]
                tot_fp += res["n_extra"]
                if res["errors_ms"].size:
                    all_errs.append(res["errors_ms"])
            errs_cat = np.concatenate(all_errs) if all_errs else np.array([], dtype=float)
            prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
            rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            eval_rows.append(
                {
                    "事件类型": etype,
                    "参考事件总数": tot_tp + tot_fn,
                    "检出事件总数": tot_tp + tot_fp,
                    "匹配数": tot_tp,
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1-Score": round(f1, 4),
                    "MAE (ms)": round(float(np.mean(np.abs(errs_cat))), 2) if errs_cat.size else np.nan,
                    "RMSE (ms)": round(float(np.sqrt(np.mean(errs_cat ** 2))), 2) if errs_cat.size else np.nan,
                    "Bias (ms)": round(float(np.mean(errs_cat)), 2) if errs_cat.size else np.nan,
                }
            )
        out["timestamp_eval"] = pd.DataFrame(eval_rows)

    return out


def compute_turning_rhythm_correlations(df_master: pd.DataFrame) -> pd.DataFrame:
    """Quantify Spearman & Pearson correlations between U-turn duration / trunk amplitude and gait rhythm."""
    if df_master.empty or "uturn_duration_s" not in df_master.columns:
        return pd.DataFrame()

    x_candidates = [("uturn_duration_s", "转身用时 (s)")]
    for col, label in (
        ("lb_acc_rms_m_s2", "腰背躯干 Acc RMS (m/s²)"),
        ("lb_gyr_rms_rad_s", "腰背躯干 Gyr RMS (rad/s)"),
        ("lb_uturn_yaw_peak_rad_s", "转身腰背峰值偏航角速度 (rad/s)"),
    ):
        if col in df_master.columns:
            x_candidates.append((col, label))

    y_candidates = [
        ("cadence_spm", "步频 (steps/min)"),
        ("step_time_mean_s", "平均步时 (s)"),
        ("step_time_cv_pct", "步时变异性 CV (%)"),
        ("step_si_pct", "左右步时对称指数 Step SI (%)"),
        ("pre_post_turn_shift_pct", "转身前后程步时偏移 (%)"),
    ]

    rows = []
    for xcol, xlabel in x_candidates:
        for ycol, ylabel in y_candidates:
            if ycol not in df_master.columns:
                continue
            sub = df_master[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) < 10:
                continue
            rho, p_s = stats.spearmanr(sub[xcol], sub[ycol])
            r_p, p_p = stats.pearsonr(sub[xcol], sub[ycol])
            rows.append(
                {
                    "转身/躯干指标": xlabel,
                    "步态节律指标": ylabel,
                    "样本量": len(sub),
                    "Spearman ρ": round(float(rho), 3),
                    "Spearman p": f"{p_s:.2e}" if p_s < 0.001 else f"{p_s:.4f}",
                    "Pearson r": round(float(r_p), 3),
                    "显著性": "*** (p<0.001)" if p_s < 0.001 else ("** (p<0.01)" if p_s < 0.01 else ("* (p<0.05)" if p_s < 0.05 else "不显著")),
                }
            )
    return pd.DataFrame(rows)


def get_dashboard_data(
    mad_threshold: float = 2.5,
    test_split: float = 0.2,
    file_trial: Any = None,
    file_events: Any = None,
    file_raw: Any = None,
    file_compare: Any = None,
) -> dict[str, Any]:
    """Legacy-compatible entry point returning the upgraded analytics payload."""
    try:
        bundle = load_base_bundle(
            file_trial=file_trial,
            file_events=file_events,
            file_compare=file_compare,
        )
        if bundle["status"] != "success":
            return bundle
        dyn = apply_anomaly_and_split(bundle, mad_threshold=mad_threshold, test_split=test_split)
        df_raw = read_tabular_flexible(file_raw) if file_raw is not None else pd.DataFrame()
        return {
            **bundle,
            **dyn,
            "trial": dyn["master"],
            "raw": df_raw,
            "train_count": dyn["train_trials"],
            "test_count": dyn["test_trials"],
        }
    except Exception as e:
        return {"status": "error", "message": f"解析出错: {e}"}
