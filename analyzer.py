import io
import os
import numpy as np
import pandas as pd


def _read_csv_flexible(source):
    """兼容本地文件路径与 Streamlit 上传对象，自动适配 UTF-8 / GBK 等编码。"""
    if source is None:
        return pd.DataFrame()

    if isinstance(source, (str, os.PathLike)):
        if not os.path.exists(source):
            return pd.DataFrame()
        for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
            try:
                df = pd.read_csv(source, encoding=enc)
                df.columns = df.columns.astype(str).str.strip()
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法识别文件编码：{source}")

    raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()
    if not raw_bytes:
        return pd.DataFrame()
    for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            df.columns = df.columns.astype(str).str.strip()
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别上传文件编码：{getattr(source, 'name', 'uploaded.csv')}")


def _compute_symmetry_index(df_trial, target_col):
    """
    计算左右脚时间对称性指数 SI(%) = |L - R| / (0.5 * (L + R)) * 100。
    同时兼容两种表结构：
    1. 宽表结构：列名中直接包含 left_*_time 和 right_*_time。
    2. 长表结构：通过 foot / side / leg 列的值（left / right）区分左右脚，
       自动优先选用真正分左右脚计算的跨步时间（stride_time），避免双脚合并步时相减全为 0。
    """
    df = df_trial.copy()
    if "对称性指数(%)" in df.columns:
        df = df.drop(columns=["对称性指数(%)"])
    sym_summary = pd.DataFrame()
    sym_col_used = None

    # 方式 A：优先检查宽表左右分列
    left_cols = [c for c in df.columns if "left" in c.lower() and "time" in c.lower()]
    right_cols = [c for c in df.columns if "right" in c.lower() and "time" in c.lower()]
    if left_cols and right_cols:
        l_num = pd.to_numeric(df[left_cols[0]], errors="coerce")
        r_num = pd.to_numeric(df[right_cols[0]], errors="coerce")
        denom = (0.5 * (l_num + r_num)).replace(0, np.nan)
        df["对称性指数(%)"] = ((np.abs(l_num - r_num) / denom) * 100).round(2)
        sym_col_used = f"{left_cols[0]} vs {right_cols[0]}"
        return df, sym_summary, sym_col_used

    # 方式 B：长表结构（通过 foot / side / leg 列区分 left / right）
    foot_cols = [c for c in df.columns if any(k in c.lower() for k in ("foot", "side", "leg", "左右"))]
    if foot_cols:
        foot_col = foot_cols[0]
        foot_norm = df[foot_col].astype(str).str.strip().str.lower()
        side_series = np.where(
            foot_norm.str.contains("left|^l$|左", regex=True),
            "left",
            np.where(foot_norm.str.contains("right|^r$|右", regex=True), "right", None),
        )

        # 候选指标列：优先分脚独立的 stride_time / stance_time / swing_time，其次 step_time
        stride_cols = [c for c in df.columns if "stride" in c.lower() and "time" in c.lower() and "cv" not in c.lower()]
        stance_cols = [c for c in df.columns if ("stance" in c.lower() or "swing" in c.lower()) and "time" in c.lower()]
        candidates = []
        for col in stride_cols + stance_cols + ([target_col] if target_col else []):
            if col and col in df.columns and col not in candidates:
                candidates.append(col)

        trial_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ("trial", "recording", "session")) and c != "subject_id"
        ]
        group_keys = ["subject_id", trial_cols[0]] if trial_cols else ["subject_id"]

        fallback_pivoted = None
        fallback_col = None

        for cand_col in candidates:
            tmp = df[group_keys + [cand_col]].copy()
            tmp["_side_norm"] = side_series
            tmp[cand_col] = pd.to_numeric(tmp[cand_col], errors="coerce")
            valid = tmp.dropna(subset=["_side_norm", cand_col])
            if valid.empty or not {"left", "right"}.issubset(set(valid["_side_norm"].unique())):
                continue

            pivoted = (
                valid.groupby(group_keys + ["_side_norm"])[cand_col]
                .mean()
                .unstack("_side_norm")
                .reset_index()
            )
            pivoted.columns.name = None
            if "left" in pivoted.columns and "right" in pivoted.columns:
                denom = (0.5 * (pivoted["left"] + pivoted["right"])).replace(0, np.nan)
                pivoted["对称性指数(%)"] = ((np.abs(pivoted["left"] - pivoted["right"]) / denom) * 100).round(2)
                valid_si = pivoted.dropna(subset=["对称性指数(%)"])
                if not valid_si.empty:
                    # 优先选择左右脚确实存在差异的列（不全为 0）
                    if (valid_si["对称性指数(%)"] > 0).any():
                        sym_summary = valid_si.copy()
                        sym_col_used = cand_col
                        break
                    elif fallback_pivoted is None:
                        fallback_pivoted = valid_si.copy()
                        fallback_col = cand_col

        if sym_summary.empty and fallback_pivoted is not None:
            sym_summary = fallback_pivoted
            sym_col_used = fallback_col

        if not sym_summary.empty:
            df = df.merge(sym_summary[group_keys + ["对称性指数(%)"]], on=group_keys, how="left")

    return df, sym_summary, sym_col_used


def get_dashboard_data(
    mad_threshold=2.5,
    test_split=0.2,
    file_trial=None,
    file_events=None,
    file_raw=None,
    file_compare=None,
):
    try:
        # ================= 1. 数据加载模块 =================
        if file_trial is not None:
            df_trial = _read_csv_flexible(file_trial)
            df_events = _read_csv_flexible(file_events)
            df_raw = _read_csv_flexible(file_raw)
            df_compare = _read_csv_flexible(file_compare)
            df_subject = pd.DataFrame()
        else:
            df_trial = _read_csv_flexible("trial_metrics.csv")
            if df_trial.empty:
                return {"status": "error", "message": "未找到有效的 trial_metrics.csv，请确认文件存在或切换为外部导入模式。"}
            df_events = _read_csv_flexible("gait_events.csv")
            df_raw = _read_csv_flexible("raw_imu_signals.csv")
            df_subject = _read_csv_flexible("subject_metrics.csv")
            df_compare = pd.DataFrame()

        # ================= 2. 精确识别 subject_id（优先保留已有 subject_id，避免重名或误抓 trial_id） =================
        if "subject_id" not in df_trial.columns:
            sub_cols = [
                c for c in df_trial.columns
                if any(k in c.lower() for k in ("subject", "participant", "sub_id", "patient", "受试者"))
                and not any(ex in c.lower() for ex in ("trial", "recording", "session"))
            ]
            if sub_cols:
                df_trial = df_trial.rename(columns={sub_cols[0]: "subject_id"})
            else:
                df_trial["subject_id"] = "Subject_01"

        df_trial["subject_id"] = df_trial["subject_id"].fillna("Unknown").astype(str)

        # ================= 3. 步态参数、按受试者分组异常检测与对称性 =================
        step_time_cols = [col for col in df_trial.columns if "step" in col.lower() and "time" in col.lower()]
        target_col = step_time_cols[0] if step_time_cols else None
        symmetry_summary = pd.DataFrame()
        symmetry_source_col = None

        if target_col:
            df_trial[target_col] = pd.to_numeric(df_trial[target_col], errors="coerce")

            # 使用 groupby().transform() 替代 groupby().apply()，彻底兼容 pandas 2.x / 3.x，不会丢失 subject_id 列
            raw_med = df_trial.groupby("subject_id")[target_col].transform("median")
            filled = df_trial[target_col].fillna(raw_med).fillna(0.0)

            df_trial["_tmp_filled"] = filled
            group_med = df_trial.groupby("subject_id")["_tmp_filled"].transform("median")
            df_trial["_tmp_abs_dev"] = (filled - group_med).abs()
            group_mad = df_trial.groupby("subject_id")["_tmp_abs_dev"].transform("median")

            threshold = np.where(group_mad > 1e-9, mad_threshold * group_mad, 0.1)
            df_trial["受试者基线中位数"] = group_med.round(4)
            df_trial["是否异常"] = (filled - group_med).abs() > threshold
            df_trial = df_trial.drop(columns=["_tmp_filled", "_tmp_abs_dev"])

            # 左右对称性计算（自动优先使用分脚独立的 stride_time_mean_s）
            df_trial, symmetry_summary, symmetry_source_col = _compute_symmetry_index(df_trial, target_col)
        else:
            df_trial["是否异常"] = False

        # ================= 4. 按受试者整组划分训练/测试集 =================
        unique_subjects = [str(s) for s in df_trial["subject_id"].dropna().unique()]
        if len(unique_subjects) > 1:
            num_test = max(1, min(len(unique_subjects) - 1, int(round(len(unique_subjects) * test_split))))
            rng = np.random.default_rng(42)
            test_subjects = [str(s) for s in rng.choice(unique_subjects, size=num_test, replace=False)]
            train_subjects = [s for s in unique_subjects if s not in test_subjects]
        else:
            test_subjects = []
            train_subjects = unique_subjects

        df_test = df_trial[df_trial["subject_id"].isin(test_subjects)]
        df_train = df_trial[df_trial["subject_id"].isin(train_subjects)]

        return {
            "status": "success",
            "events": df_events,
            "trial": df_trial,
            "raw": df_raw,
            "subject": df_subject,
            "compare": df_compare,
            "symmetry_summary": symmetry_summary,
            "symmetry_source_col": symmetry_source_col,
            "target_col": target_col,
            "train_subjects": train_subjects,
            "test_subjects": test_subjects,
            "train_count": len(df_train),
            "test_count": len(df_test),
        }

    except Exception as e:
        return {"status": "error", "message": f"解析出错: {str(e)}"}
