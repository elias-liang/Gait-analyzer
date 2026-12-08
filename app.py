"""Multi-IMU Clinical Gait Visualization, Anomaly Detection & Evaluation System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analyzer import (
    COHORT_LABELS,
    apply_anomaly_and_split,
    compute_turning_rhythm_correlations,
    evaluate_event_detection_consistency,
    load_base_bundle,
    run_subject_split_classification,
)
from signal_processor import (
    analyze_prototype_trial,
    detect_foot_events_gyro,
    evaluate_event_timestamps,
    inspect_imu_signal,
    make_prototype_template_csv,
    read_tabular_flexible,
)

# ================= 1. 页面配置与简洁样式 =================
st.set_page_config(
    page_title="Multi-IMU 步态分析系统",
    page_icon="🦶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    div[data-testid="stMetricValue"] {font-size: 1.55rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Multi-IMU 步态可视化与异常片段提示系统")
st.caption("Clinical Gait Signals · 260 名受试者 · 1,356 次试次 · 4 位置 IMU（100 Hz）")


# ================= 2. 数据缓存 =================
@st.cache_data(show_spinner="正在加载步态数据...")
def _cached_default_bundle() -> dict[str, Any]:
    return load_base_bundle()


@st.cache_data(show_spinner="正在运行受试者级评估...")
def _cached_classification(
    _df_master: pd.DataFrame,
    task: str,
    model_type: str,
    split_seed: int,
    test_split: float,
    include_ablation: bool = True,
    include_holdout: bool = True,
    data_sig: str = "default",
) -> dict[str, Any]:
    _ = (split_seed, test_split, data_sig)
    return run_subject_split_classification(
        _df_master,
        task=task,
        model_type=model_type,
        n_splits=5,
        include_ablation=include_ablation,
        include_holdout=include_holdout,
    )


@st.cache_data(show_spinner="正在计算事件一致性指标...")
def _cached_event_eval(
    _df_master: pd.DataFrame,
    _df_events: pd.DataFrame,
    _df_ref_events: pd.DataFrame,
    tol_s: float,
    data_sig: str = "default",
) -> dict[str, Any]:
    _ = data_sig
    return evaluate_event_detection_consistency(_df_master, _df_events, _df_ref_events, tol_s=tol_s)


@st.cache_data(show_spinner=False)
def _cached_read_signal(path_str: str) -> pd.DataFrame:
    return read_tabular_flexible(path_str)


def _render_interactive_waveform(
    df_sig: pd.DataFrame,
    sig_name: str,
    trial_id: str | None,
    df_ref_events: pd.DataFrame,
    df_events: pd.DataFrame,
    key_prefix: str,
) -> None:
    """Render clean multi-channel IMU waveform with unit checks, overlays, and live event check."""
    insp = inspect_imu_signal(df_sig, default_fs=100.0, filename=sig_name)
    if not insp["available"]:
        st.warning("信号文件为空。")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("采样率", f"{insp['fs']:.0f} Hz")
    m2.metric("记录时长", f"{insp['duration_s']:.2f} s")
    m3.metric("检测传感器", ", ".join(insp["sensor_groups"].keys()) or "-")
    pl_n = int(insp["segments"]["片段类型"].str.contains("丢包").sum()) if not insp["segments"].empty else 0
    m4.metric("检出丢包 / 回绕", f"{pl_n} 段 / {insp['wrap_count']} 次")

    sg = insp["sensor_groups"]
    avail_sensors = list(sg.keys())
    t_sec = insp["t_sec"]

    if avail_sensors:
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.5, 1.1])
        with c1:
            default_s = [s for s in ("LB", "LF", "RF") if s in avail_sensors] or avail_sensors[: min(3, len(avail_sensors))]
            chosen_sensors = st.multiselect("显示传感器", avail_sensors, default=default_s, key=f"{key_prefix}_sens")
        with c2:
            sig_kind = st.selectbox("通道类型", ["Gyr", "Acc", "FreeAcc"], key=f"{key_prefix}_kind")
        with c3:
            t_max = max(0.5, round(float(t_sec[-1]), 2)) if len(t_sec) > 1 else 1.0
            t_win = st.slider("时间窗口 (s)", 0.0, t_max, (0.0, t_max), step=0.1, key=f"{key_prefix}_win")
        with c4:
            show_events = st.checkbox("叠加步态事件 (IC/TC)", value=True, key=f"{key_prefix}_ev")

        if chosen_sensors:
            win_mask = (t_sec >= t_win[0]) & (t_sec <= t_win[1])
            t_sub = t_sec[win_mask]
            df_sub = df_sig.loc[win_mask]

            fig = make_subplots(
                rows=len(chosen_sensors),
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.06,
                subplot_titles=[f"{s} · {sig_kind}" for s in chosen_sensors],
            )
            axis_colors = ["#2563eb", "#f97316", "#10b981"]

            for r_idx, s in enumerate(chosen_sensors, 1):
                cols_plot = sg[s].get(sig_kind) or sg[s].get("Gyr") or sg[s].get("Acc") or []
                for c_i, col in enumerate(cols_plot):
                    fig.add_trace(
                        go.Scatter(
                            x=t_sub,
                            y=pd.to_numeric(df_sub[col], errors="coerce").to_numpy(dtype=float),
                            mode="lines",
                            name=col,
                            line=dict(color=axis_colors[c_i % len(axis_colors)], width=1.4),
                        ),
                        row=r_idx,
                        col=1,
                    )

                if not insp["segments"].empty:
                    seg_colors = {
                        "转身 (uturn_lumbar)": "rgba(245, 158, 11, 0.18)",
                        "静止 (stationary)": "rgba(148, 163, 184, 0.16)",
                        "丢包 (packet_loss)": "rgba(147, 51, 234, 0.22)",
                        "部分缺失 (missing/partial)": "rgba(239, 68, 68, 0.18)",
                    }
                    for _, srow in insp["segments"].iterrows():
                        s0, s1 = float(srow["起始时间(s)"]), float(srow["结束时间(s)"])
                        if s1 < t_win[0] or s0 > t_win[1]:
                            continue
                        fig.add_vrect(
                            x0=max(s0, t_win[0]),
                            x1=min(s1, t_win[1]),
                            fillcolor=seg_colors.get(srow["片段类型"], "rgba(100,116,139,0.12)"),
                            line_width=0,
                            row=r_idx,
                            col=1,
                        )

                if show_events and s in ("LF", "RF") and sg[s].get("Gyr"):
                    gcols = sg[s]["Gyr"]
                    sag_col = next((c for c in gcols if c.lower().endswith("_y")), gcols[0])
                    det = detect_foot_events_gyro(
                        t_sec,
                        pd.to_numeric(df_sig[sag_col], errors="coerce").to_numpy(dtype=float),
                        fs=insp["fs"],
                        force_positive_swing=insp["is_official_processed"],
                    )
                    for ic_t in det["ic_s"]:
                        if t_win[0] <= ic_t <= t_win[1]:
                            fig.add_vline(x=ic_t, line_color="#16a34a", line_width=1, opacity=0.55, row=r_idx, col=1)
                    for tc_t in det["tc_s"]:
                        if t_win[0] <= tc_t <= t_win[1]:
                            fig.add_vline(x=tc_t, line_color="#dc2626", line_width=1, line_dash="dot", opacity=0.45, row=r_idx, col=1)

            fig.update_layout(
                height=max(320, 220 * len(chosen_sensors)),
                margin=dict(l=40, r=20, t=35, b=35),
                xaxis_title="时间 (s)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_wave_chart")

            # Live gyro detector accuracy vs reference_events (or gait_events fallback)
            ref_src = df_ref_events if (df_ref_events is not None and not df_ref_events.empty) else df_events
            if show_events and trial_id and ref_src is not None and not ref_src.empty:
                ev_match = ref_src[ref_src["trial_id"] == trial_id]
                if not ev_match.empty:
                    eval_rows = []
                    for fc, side in (("LF", "left"), ("RF", "right")):
                        if fc not in sg or not sg[fc].get("Gyr"):
                            continue
                        gcols = sg[fc]["Gyr"]
                        sag_col = next((c for c in gcols if c.lower().endswith("_y")), gcols[0])
                        det = detect_foot_events_gyro(
                            t_sec,
                            pd.to_numeric(df_sig[sag_col], errors="coerce").to_numpy(dtype=float),
                            fs=insp["fs"],
                            force_positive_swing=insp["is_official_processed"],
                        )
                        for etype, k in (("initial_contact", "ic_s"), ("terminal_contact", "tc_s")):
                            rt = ev_match[(ev_match["foot"] == side) & (ev_match["event_type"] == etype)]["timestamp_s"].to_numpy(dtype=float)
                            if rt.size:
                                r = evaluate_event_timestamps(det[k], rt, tol_s=0.10)
                                eval_rows.append(
                                    {
                                        "足别": "左脚" if side == "left" else "右脚",
                                        "事件": "IC (着地)" if etype == "initial_contact" else "TC (离地)",
                                        "参考数": r["n_ref"],
                                        "检出数": r["n_pred"],
                                        "F1": r["f1"],
                                        "MAE (ms)": r["mae_ms"],
                                        "RMSE (ms)": r["rmse_ms"],
                                    }
                                )
                    if eval_rows:
                        with st.expander("实时步态事件检测误差（容差 ±100 ms）", expanded=False):
                            st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)

    with st.expander("单位检查与检出特殊片段明细", expanded=False):
        u_col, s_col = st.columns(2)
        with u_col:
            if not insp["unit_checks"].empty:
                st.dataframe(insp["unit_checks"], width="stretch", hide_index=True)
        with s_col:
            if not insp["segments"].empty:
                st.dataframe(insp["segments"], width="stretch", hide_index=True)
            else:
                st.write("未检出异常片段。")


# ================= 3. 侧边栏参数 =================
st.sidebar.header("参数设置")
mad_slider = st.sidebar.slider("节律异常阈值 (MAD 倍数)", 1.5, 4.5, 2.5, 0.1)
split_slider = st.sidebar.slider("测试集受试者比例", 0.10, 0.40, 0.20, 0.05)
seed_input = st.sidebar.number_input("随机划分种子", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.markdown("---")
data_mode = st.sidebar.radio("数据模式", ["内置完整数据集", "导入外部 CSV"])

file_trial = file_events = file_compare = None
file_raw_upload = None

if data_mode == "导入外部 CSV":
    file_trial = st.sidebar.file_uploader("Trial 指标表 (CSV)", type=["csv", "txt"])
    file_events = st.sidebar.file_uploader("步态事件表 (CSV, 可选)", type=["csv", "txt"])
    file_compare = st.sidebar.file_uploader("传感器对比表 (CSV, 可选)", type=["csv", "txt"])
else:
    with st.sidebar.expander("上传自定义波形 / 对比表", expanded=False):
        file_raw_upload = st.file_uploader("多通道 IMU 文件 (TXT/CSV)", type=["txt", "csv"], key="sb_raw")
        file_compare = st.file_uploader("外部传感器对比表 (CSV)", type=["csv"], key="sb_cmp")

# ================= 4. 加载主数据 =================
if data_mode == "导入外部 CSV":
    if file_trial is None:
        st.warning("请在左侧上传 Trial 指标表，或切换至“内置完整数据集”。")
        st.stop()
    bundle = load_base_bundle(file_trial=file_trial, file_events=file_events, file_compare=file_compare)
else:
    bundle = load_base_bundle(file_compare=file_compare) if file_compare is not None else _cached_default_bundle()

if bundle.get("status") != "success":
    st.error(f"数据加载失败：{bundle.get('message', '未知错误')}")
    st.stop()

dyn = apply_anomaly_and_split(bundle, mad_threshold=mad_slider, test_split=split_slider, seed=int(seed_input))
df_master: pd.DataFrame = dyn["master"]
df_steps: pd.DataFrame = dyn["steps"]
df_events: pd.DataFrame = bundle["events"]
data_sig = f"{data_mode}:{len(df_master)}:{len(df_events)}:{getattr(file_trial, 'name', '')}"
df_ref_events: pd.DataFrame = bundle["ref_events"]
df_qlabels: pd.DataFrame = bundle["quality_labels"]
df_qsum: pd.DataFrame = bundle["quality_summary"]
df_qcohort: pd.DataFrame = bundle["quality_by_cohort"]
reports: dict[str, Any] = bundle["reports"]
sample_trials: dict[str, dict[str, Path]] = bundle.get("sample_trials", {})
cohort_order = [c for c in ("HS", "ACL", "HOA", "KOA", "CIPN", "PD", "RIL", "CVA") if c in set(df_master["cohort"])]

# ================= 5. 顶部核心 KPI =================
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("总试次数 (Trials)", f"{len(df_master):,}")
k2.metric("受试者总数", f"{df_master['subject_id'].nunique():,} 人")
n_step_abn = int(df_steps["is_step_anomaly"].sum()) if not df_steps.empty else 0
n_steady_abn = int((df_steps["anomaly_context"] == "稳态直行节律突变").sum()) if not df_steps.empty else 0
k3.metric("节律异常步数", f"{n_step_abn:,}", delta=f"稳态突变 {n_steady_abn:,}", delta_color="off")
k4.metric("训练集受试者", f"{len(dyn['train_subjects'])} 人", delta=f"{dyn['train_trials']} 试次", delta_color="off")
k5.metric("测试集受试者", f"{len(dyn['test_subjects'])} 人", delta=f"{dyn['test_trials']} 试次", delta_color="off")

# ================= 6. 七大展示模块 =================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "📡 多通道信号回看与审计",
        "🔍 步态节律与异常片段",
        "📊 步态参数与对称性",
        "🧪 特殊片段分析",
        "🎯 模型与事件评估",
        "⚖️ 多传感器收益与三IMU原型",
        "📋 数据明细与说明",
    ]
)


# ==============================================================================
# TAB 1: 多通道信号回看与数据审计
# ==============================================================================
with tab1:
    st.subheader("多通道 IMU 交互回看")

    live_df = pd.DataFrame()
    live_name = ""
    live_tid = None

    if file_raw_upload is not None:
        live_df = read_tabular_flexible(file_raw_upload)
        live_name = getattr(file_raw_upload, "name", "uploaded.csv")
        for suf in ("_processed_data.txt", "_raw_data_LF.txt", "_raw_data_RF.txt", "_raw_data_LB.txt", "_raw_data_HE.txt"):
            if live_name.endswith(suf):
                live_tid = live_name.removesuffix(suf)
                break
    elif sample_trials:
        sample_labels = {
            "HS_1_1": "HS_1_1 · 健康对照基准",
            "HS_28_2": "HS_28_2 · 计数器回绕样例",
            "KOA_17_4": "KOA_17_4 · 膝骨关节炎 / 重度丢包",
            "PD_23_3": "PD_23_3 · 帕金森病 / 高丢包",
            "CVA_1_1": "CVA_1_1 · 脑卒中不对称步态",
            "RIL_12_1": "RIL_12_1 · 头部传感器全零样例",
        }
        sc1, sc2 = st.columns([2, 1.2])
        with sc1:
            tids = sorted(sample_trials.keys())
            default_idx = tids.index("HS_1_1") if "HS_1_1" in tids else 0
            sel_s = st.selectbox("选择典型试次", tids, index=default_idx, format_func=lambda x: sample_labels.get(x, x))
        sfiles = sample_trials[sel_s]
        layers = [k for k in ("processed", "raw_LF", "raw_RF", "raw_LB", "raw_HE", "csv") if k in sfiles]
        layer_labels = {"processed": "标准化对齐信号 (processed 37列)", "raw_LF": "左足原始信号 (raw LF)"}
        with sc2:
            sel_layer = st.radio("信号层级", layers, horizontal=True, format_func=lambda x: layer_labels.get(x, x))
        live_df = _cached_read_signal(str(sfiles[sel_layer]))
        live_name = sfiles[sel_layer].name
        live_tid = sel_s

    if not live_df.empty:
        _render_interactive_waveform(live_df, live_name, live_tid, df_ref_events, df_events, key_prefix="t1")

    st.markdown("---")
    st.subheader("全数据集质量审计与坐标系核验")

    audit_sum = reports.get("audit", {}).get("summary", {})
    empty_proc = reports.get("empty", {}).get("processed_summary", {})
    unit_rep = reports.get("unit", {})
    zero_rep = reports.get("zero", {})

    if audit_sum:
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("数据文件总数", f"{audit_sum.get('file_count', 9492):,}")
        a2.metric("统一采样率", "100 Hz")
        a3.metric("物理量单位", "m/s² · rad/s")
        a4.metric("raw 静立偏置文件", f"{unit_rep.get('abnormal_count', 106)} / 5424")
        a5.metric("全零 / 尾部空值试次", f"{len(zero_rep.get('hits', []))} / {empty_proc.get('files_with_bad_rows', 419)}")

        with st.expander("坐标系标准化与时间对齐核验摘要", expanded=False):
            frame_tbl = pd.DataFrame(
                [
                    {"数据层": "raw", "时间基准": "去回绕 PacketCounter（11 试次存在 16 位回绕）", "坐标系": "设备佩戴原始坐标系", "主要用途": "单位检查、丢包与全零检测"},
                    {"数据层": "processed", "时间基准": "0 基 100 Hz 规则网格", "坐标系": "每试次轴标准化（头/腰 X 向下，足部 Z 向上）", "主要用途": "步态事件检测、转身偏航角速度与双脚对称性"},
                ]
            )
            st.dataframe(frame_tbl, width="stretch", hide_index=True)

    ex_figs = bundle.get("example_figures", [])
    if ex_figs:
        with st.expander("多通道静态总览图库", expanded=False):
            sel_fig_title = st.selectbox("选择示例图", [f["title"] for f in ex_figs])
            chosen_fig = next(f for f in ex_figs if f["title"] == sel_fig_title)
            st.image(chosen_fig["path"], width="stretch")


# ==============================================================================
# TAB 2: 步态节律与异常片段提示
# ==============================================================================
with tab2:
    st.subheader("单次试次逐周期步态节律与异常片段")

    if df_steps.empty:
        st.info("未载入步态事件明细，暂仅展示试次级统计。")
        sel_subject = str(df_master["subject_id"].iloc[0])
    else:
        qcol1, qcol2, qcol3, qcol4 = st.columns(4)
        quick_tid = None
        if qcol1.button("健康基准 · HS_1_1", width="stretch"):
            quick_tid = "HS_1_1"
        if qcol2.button("帕金森 · PD_23_3", width="stretch"):
            quick_tid = "PD_23_3" if "PD_23_3" in set(df_master["trial_id"]) else None
        if qcol3.button("重度丢包 · KOA_17_4", width="stretch"):
            quick_tid = "KOA_17_4" if "KOA_17_4" in set(df_master["trial_id"]) else None
        if qcol4.button("不对称步态 · CVA_1_1", width="stretch"):
            quick_tid = "CVA_1_1" if "CVA_1_1" in set(df_master["trial_id"]) else None

        if quick_tid and quick_tid in set(df_master["trial_id"]):
            st.session_state["selected_trial_id"] = quick_tid

        cohorts_avail = sorted(df_master["cohort"].dropna().astype(str).unique().tolist())
        default_tid = st.session_state.get("selected_trial_id", "PD_23_3" if "PD_23_3" in set(df_master["trial_id"]) else str(df_master["trial_id"].iloc[0]))
        default_row = df_master[df_master["trial_id"] == default_tid].iloc[0]

        sel_c1, sel_c2, sel_c3 = st.columns(3)
        with sel_c1:
            sel_cohort = st.selectbox(
                "临床队列",
                cohorts_avail,
                index=cohorts_avail.index(str(default_row["cohort"])) if str(default_row["cohort"]) in cohorts_avail else 0,
                format_func=lambda c: COHORT_LABELS.get(c, c),
            )
        sub_options = sorted(df_master[df_master["cohort"] == sel_cohort]["subject_id"].unique().tolist())
        with sel_c2:
            sel_subject = st.selectbox(
                "受试者",
                sub_options,
                index=sub_options.index(str(default_row["subject_id"])) if str(default_row["subject_id"]) in sub_options else 0,
            )
        trial_options = sorted(df_master[df_master["subject_id"] == sel_subject]["trial_id"].unique().tolist())
        with sel_c3:
            sel_trial = st.selectbox(
                "试次",
                trial_options,
                index=trial_options.index(default_tid) if default_tid in trial_options else 0,
            )
        st.session_state["selected_trial_id"] = sel_trial

        t_info = df_master[df_master["trial_id"] == sel_trial].iloc[0]
        t_steps = df_steps[df_steps["trial_id"] == sel_trial].sort_values("start_s")
        t_qlabels = df_qlabels[df_qlabels["trial_id"] == sel_trial] if not df_qlabels.empty else pd.DataFrame()

        tm1, tm2, tm3, tm4, tm5 = st.columns(5)
        tm1.metric("队列 / 设备", str(t_info.get("cohort", "-")))
        tm2.metric("平均步频", f"{t_info.get('cadence_spm', np.nan):.1f} 步/分" if pd.notna(t_info.get("cadence_spm")) else "-")
        tm3.metric("步时变异 CV", f"{t_info.get('step_time_cv_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_time_cv_pct")) else "-")
        tm4.metric("步时对称 Step SI", f"{t_info.get('step_si_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_si_pct")) else "-")
        tm5.metric("转身用时", f"{t_info.get('uturn_duration_s', np.nan):.2f} s" if pd.notna(t_info.get("uturn_duration_s")) else "-")

        if not t_steps.empty:
            fig_step = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                row_heights=[0.65, 0.35],
                vertical_spacing=0.07,
                subplot_titles=(f"{sel_trial} · 逐周期步时变化（MAD = {mad_slider:.1f}×）", "瞬时步频 (步/分)"),
            )

            med_val = float(t_steps["trial_step_median_s"].iloc[0])
            eff_scale = max(float(t_steps["trial_step_mad_s"].iloc[0]), 0.03)
            upper_thr = med_val + mad_slider * eff_scale
            lower_thr = max(0.0, med_val - mad_slider * eff_scale)

            fig_step.add_trace(
                go.Scatter(
                    x=t_steps["mid_s"],
                    y=t_steps["step_time_s"],
                    mode="lines+markers",
                    name="步时序列",
                    line=dict(color="#2563eb", width=2),
                    marker=dict(size=6, color="#2563eb"),
                    customdata=np.stack([t_steps["pair"], t_steps["bout"], t_steps["mad_z"], t_steps["anomaly_context"]], axis=-1),
                    hovertemplate="t=%{x:.2f}s | 步时=%{y:.3f}s (%{customdata[0]})<br>阶段: %{customdata[1]} | MAD: %{customdata[2]}× | %{customdata[3]}<extra></extra>",
                ),
                row=1,
                col=1,
            )

            fig_step.add_hline(y=med_val, line_dash="dash", line_color="#64748b", opacity=0.75, row=1, col=1)
            fig_step.add_hline(y=upper_thr, line_dash="dot", line_color="#ef4444", opacity=0.55, row=1, col=1)
            fig_step.add_hline(y=lower_thr, line_dash="dot", line_color="#ef4444", opacity=0.55, row=1, col=1)

            abn_steps = t_steps[t_steps["is_step_anomaly"]]
            ctx_palette = {
                "稳态直行节律突变": "#dc2626",
                "转身边界附近": "#d97706",
                "起止加减速步": "#0284c7",
                "伴随丢包区间": "#9333ea",
                "转身边界 + 伴随丢包": "#be123c",
            }
            for ctx_name, grp in abn_steps.groupby("anomaly_context"):
                fig_step.add_trace(
                    go.Scatter(
                        x=grp["mid_s"],
                        y=grp["step_time_s"],
                        mode="markers",
                        name=ctx_name,
                        marker=dict(size=10, color=ctx_palette.get(ctx_name, "#ef4444"), symbol="diamond", line=dict(width=1, color="white")),
                    ),
                    row=1,
                    col=1,
                )

            fig_step.add_trace(
                go.Scatter(
                    x=t_steps["mid_s"],
                    y=t_steps["inst_cadence_spm"],
                    mode="lines+markers",
                    line=dict(color="#0d9488", width=1.8),
                    marker=dict(size=5),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

            # Subtle background spans without overlapping repeated text annotations
            if not t_qlabels.empty:
                for etype, rgba in (("uturn", "rgba(245, 158, 11, 0.22)"), ("stationary", "rgba(148, 163, 184, 0.16)")):
                    for _, qrow in t_qlabels[t_qlabels["event_type"] == etype].iterrows():
                        for r_i in (1, 2):
                            fig_step.add_vrect(
                                x0=float(qrow["start_time_s"]),
                                x1=float(qrow["end_time_s"]),
                                fillcolor=rgba,
                                line_width=0,
                                row=r_i,
                                col=1,
                            )

            fig_step.update_layout(
                height=500,
                margin=dict(l=40, r=20, t=40, b=35),
                xaxis2_title="时间 (s)（橙色背景=转身，灰色背景=静止）",
                yaxis_title="步时 (s)",
                yaxis2_title="步频 (步/分)",
                legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
            )
            st.plotly_chart(fig_step, width="stretch")

            if not abn_steps.empty:
                show_cols = ["step_idx", "start_s", "end_s", "pair", "bout", "step_time_s", "trial_step_median_s", "mad_z", "anomaly_context"]
                st.dataframe(
                    abn_steps[show_cols].rename(
                        columns={
                            "step_idx": "步序号",
                            "start_s": "起始(s)",
                            "end_s": "结束(s)",
                            "pair": "交替",
                            "bout": "阶段",
                            "step_time_s": "步时(s)",
                            "trial_step_median_s": "中位数(s)",
                            "mad_z": "MAD倍数",
                            "anomaly_context": "归因提示",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            # Live raw/processed waveform rollback right inside Tab 2 for bundled sample trials
            if sel_trial in sample_trials and "processed" in sample_trials[sel_trial]:
                with st.expander(f"回看 {sel_trial} 原始多通道 IMU 波形", expanded=False):
                    sig_df = _cached_read_signal(str(sample_trials[sel_trial]["processed"]))
                    _render_interactive_waveform(sig_df, sample_trials[sel_trial]["processed"].name, sel_trial, df_ref_events, df_events, key_prefix="t2")

    st.markdown("---")
    c_t1, c_t2 = st.columns([1.25, 1.0])
    with c_t1:
        sub_df = df_master[df_master["subject_id"] == sel_subject].sort_values("trial_id")
        target_col = bundle.get("target_col") or "step_time_mean_s"
        if target_col in sub_df.columns:
            fig_sub = go.Figure()
            fig_sub.add_trace(go.Scatter(x=sub_df["trial_id"], y=sub_df[target_col], mode="lines+markers", name="试次均值", line=dict(color="#2563eb", width=2), marker=dict(size=8)))
            abn_tr = sub_df[sub_df["is_trial_anomaly"]]
            if not abn_tr.empty:
                fig_sub.add_trace(go.Scatter(x=abn_tr["trial_id"], y=abn_tr[target_col], mode="markers", name="异常试次", marker=dict(color="#ef4444", size=11, symbol="x")))
            fig_sub.update_layout(title=f"受试者 {sel_subject} 跨试次步时趋势", xaxis_title="Trial ID", yaxis_title="平均步时 (s)", height=340)
            st.plotly_chart(fig_sub, width="stretch")

    with c_t2:
        if not df_steps.empty:
            abn_all = df_steps[df_steps["is_step_anomaly"]]
            if not abn_all.empty:
                ctx_counts = abn_all["anomaly_context"].value_counts().reset_index()
                ctx_counts.columns = ["异常归因", "步数"]
                fig_ctx = px.bar(ctx_counts, x="步数", y="异常归因", orientation="h", color="异常归因", title="全量异常步态归因分布")
                fig_ctx.update_layout(height=340, showlegend=False)
                st.plotly_chart(fig_ctx, width="stretch")


# ==============================================================================
# TAB 3: 步态时空参数与双脚时间对称性
# ==============================================================================
with tab3:
    st.subheader("各临床队列步态时空参数分布")

    metric_choices = {
        "步频 cadence_spm (步/分)": "cadence_spm",
        "平均步时 step_time_mean_s (s)": "step_time_mean_s",
        "步时变异性 step_time_cv_pct (%)": "step_time_cv_pct",
        "平均跨步时间 stride_time_mean_s (s)": "stride_time_mean_s",
        "跨步变异性 stride_time_cv_pct (%)": "stride_time_cv_pct",
        "双脚步时对称性 Step SI (%)": "step_si_pct",
        "跨步对称性 Stride SI (%)": "stride_si_pct",
    }
    avail_metrics = {k: v for k, v in metric_choices.items() if v in df_master.columns}
    sel_metric_label = st.selectbox("选择指标", list(avail_metrics.keys()))
    sel_metric_col = avail_metrics[sel_metric_label]

    fig_box = px.box(
        df_master,
        x="cohort",
        y=sel_metric_col,
        color="group",
        category_orders={"cohort": cohort_order},
        points="outliers",
        labels={"cohort": "队列", sel_metric_col: sel_metric_label, "group": "分组"},
    )
    fig_box.update_layout(height=400, margin=dict(t=25))
    st.plotly_chart(fig_box, width="stretch")

    agg_cols = [c for c in ("cadence_spm", "step_time_mean_s", "step_time_cv_pct", "stride_time_mean_s", "stride_time_cv_pct", "step_si_pct", "stride_si_pct", "alternation_pct") if c in df_master.columns]
    coh_summary = (
        df_master.groupby("cohort")
        .agg(受试者=("subject_id", "nunique"), 试次=("trial_id", "count"), **{c: (c, "mean") for c in agg_cols})
        .reindex(cohort_order)
        .reset_index()
        .round(2)
    )
    st.dataframe(coh_summary, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("左右时间对称性对比：Step SI (L→R vs R→L) vs Stride SI")
    if {"step_si_pct", "stride_si_pct"}.issubset(df_master.columns):
        s_left, s_right = st.columns([1.35, 1.0])
        with s_left:
            si_comp = (
                df_master.groupby("cohort")[["step_si_pct", "stride_si_pct"]]
                .mean()
                .reindex(cohort_order)
                .reset_index()
                .melt(id_vars="cohort", var_name="指标", value_name="SI (%)")
            )
            si_comp["指标"] = si_comp["指标"].map({"step_si_pct": "Step SI (异侧步时)", "stride_si_pct": "Stride SI (同侧跨步)"})
            fig_si = px.bar(si_comp, x="cohort", y="SI (%)", color="指标", barmode="group", color_discrete_sequence=["#ef4444", "#3b82f6"])
            fig_si.add_hline(y=10.0, line_dash="dash", line_color="#991b1b")
            fig_si.update_layout(height=360, margin=dict(t=25), legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_si, width="stretch")

        with s_right:
            cva_si = float(df_master[df_master["cohort"] == "CVA"]["step_si_pct"].mean()) if "CVA" in set(df_master["cohort"]) else np.nan
            hs_si = float(df_master[df_master["cohort"] == "HS"]["step_si_pct"].mean()) if "HS" in set(df_master["cohort"]) else np.nan
            st.markdown(
                f"""
                - 稳态步行中左右跨步均包含 $(L\\to R)+(R\\to L)$，`Stride SI` 会抵消单侧跛行（均值仅 ~1.3%）。
                - 异侧步时 **Step SI** 显著揭示偏瘫不对称：脑卒中 `CVA` 均值 **{cva_si:.2f}%** vs 健康对照 `HS` **{hs_si:.2f}%**。
                """
            )
            if "clinical_deficit_side" in df_master.columns and "step_si_signed_pct" in df_master.columns:
                def_sub = df_master[df_master["clinical_deficit_side"].isin(["left", "right"])]
                if not def_sub.empty:
                    def_tbl = (
                        def_sub.groupby("clinical_deficit_side")[["step_si_pct", "step_si_signed_pct", "step_lr_mean_s", "step_rl_mean_s"]]
                        .mean()
                        .round(3)
                        .reset_index()
                    )
                    st.dataframe(def_tbl, width="stretch", hide_index=True)


# ==============================================================================
# TAB 4: 特殊片段分析（缺失 / 丢包 / 转身 / 静止）
# ==============================================================================
with tab4:
    if df_qsum.empty or df_qlabels.empty:
        st.info("未检测到质量标记数据。")
    else:
        ev_cnts = df_qlabels["event_type"].value_counts().to_dict()
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("丢包区间", f"{ev_cnts.get('packet_loss', 0):,}")
        q2.metric("静止区间", f"{ev_cnts.get('stationary', 0):,}")
        q3.metric("转身区间", f"{ev_cnts.get('uturn', 0):,}")
        q4.metric("尾部部分缺失", f"{ev_cnts.get('processed_partial', 0):,}")
        q5.metric("全零传感器", f"{ev_cnts.get('sensor_zero', 0):,}")

        st_miss, st_pl, st_turn, st_stat = st.tabs(["缺失与异常传感器", "丢包分析", "转身分析", "静止分析"])

        with st_miss:
            m1, m2 = st.columns(2)
            with m1:
                st.markdown("**全零传感器 (`sensor_zero`)**")
                zero_rows = df_qlabels[df_qlabels["event_type"] == "sensor_zero"]
                st.dataframe(zero_rows[["trial_id", "cohort", "sensor", "start_sample", "end_sample", "duration_s"]], width="stretch", hide_index=True)
            with m2:
                st.markdown("**尾部部分空列 (`processed_partial`, Top 12)**")
                part_sub = df_qsum[df_qsum["processed_partial_rows"] > 0].sort_values("processed_partial_rows", ascending=False)
                st.dataframe(part_sub[["trial_id", "cohort", "device", "processed_partial_rows", "processed_rows"]].head(12), width="stretch", hide_index=True)

        with st_pl:
            p1, p2 = st.columns([1.2, 1.0])
            with p1:
                if not df_qcohort.empty:
                    fig_pl = px.bar(df_qcohort, x="cohort", y="missing_samples", color="device", barmode="group", title="各队列 × 设备丢包缺失样本数")
                    fig_pl.update_layout(height=360)
                    st.plotly_chart(fig_pl, width="stretch")
            with p2:
                pl_impact = (
                    df_master.groupby("packet_loss_level", observed=False)
                    .agg(
                        试次数=("trial_id", "count"),
                        步时CV均值=("step_time_cv_pct", "mean"),
                        Step_SI均值=("step_si_pct", "mean"),
                        异常步试次比=("has_step_anomaly", lambda s: s.mean() * 100.0),
                    )
                    .round(2)
                    .reset_index()
                )
                st.markdown("**不同丢包等级下的步态指标对比**")
                st.dataframe(pl_impact, width="stretch", hide_index=True)
            with st.expander("重度丢包 Top 15 试次"):
                top_pl = df_qsum.sort_values("missing_samples_total", ascending=False).head(15)
                st.dataframe(top_pl[["trial_id", "cohort", "device", "missing_samples_total", "n_packet_loss_intervals", "processed_rows"]], width="stretch", hide_index=True)

        with st_turn:
            t1, t2 = st.columns([1.1, 1.0])
            with t1:
                fig_turn = px.box(df_master, x="cohort", y="uturn_duration_s", color="group", category_orders={"cohort": cohort_order}, title="各队列 180° 转身用时分布", labels={"uturn_duration_s": "转身用时 (s)", "cohort": "队列"})
                fig_turn.update_layout(height=370)
                st.plotly_chart(fig_turn, width="stretch")
            with t2:
                fig_ts = px.scatter(df_master, x="uturn_duration_s", y="step_time_cv_pct", color="group", opacity=0.6, hover_data=["trial_id", "cohort", "cadence_spm"], title="转身用时 vs 步时变异性 CV (%)", labels={"uturn_duration_s": "转身用时 (s)", "step_time_cv_pct": "步时 CV (%)"})
                fig_ts.update_layout(height=370)
                st.plotly_chart(fig_ts, width="stretch")

        with st_stat:
            stat_rows = df_qlabels[df_qlabels["event_type"] == "stationary"]
            s1, s2 = st.columns([1.25, 1.0])
            with s1:
                fig_st = px.histogram(stat_rows, x="duration_s", nbins=40, color="group", title="静止区间时长分布", labels={"duration_s": "静止时长 (s)"})
                fig_st.add_vline(x=1.0, line_dash="dash", line_color="#dc2626")
                fig_st.update_layout(height=360)
                st.plotly_chart(fig_st, width="stretch")
            with s2:
                zero_stat = df_qsum[df_qsum["n_stationary_intervals"] == 0]
                st.markdown(f"**无静止段试次分布（共 {len(zero_stat)} / {len(df_qsum)} 次）**")
                st.dataframe(zero_stat.groupby("cohort").size().reset_index(name="试次数"), width="stretch", hide_index=True)


# ==============================================================================
# TAB 5: 受试者级模型评估与步态事件一致性
# ==============================================================================
with tab5:
    st.subheader("受试者级划分分类模型评估")

    ec1, ec2 = st.columns([1.5, 1.0])
    task_map = {
        "健康对照 (HS) vs 病理步态 (Ortho + Neuro)": "healthy_vs_pathological",
        "健康对照 (HS) vs 脑卒中 (CVA)": "healthy_vs_cva",
        "健康对照 (HS) vs 帕金森病 (PD)": "healthy_vs_pd",
        "三分类：健康 vs 骨科 vs 神经科": "three_group",
    }
    with ec1:
        sel_task_label = st.selectbox("分类任务", list(task_map.keys()), key="t5_task")
    with ec2:
        sel_model_label = st.radio("分类模型", ["RandomForest", "LogisticRegression"], horizontal=True, key="t5_model")

    task_key = task_map[sel_task_label]
    model_key = "rf" if sel_model_label == "RandomForest" else "logreg"
    cls_res = _cached_classification(
        df_master, task_key, model_key, int(seed_input), float(split_slider), include_ablation=False, include_holdout=True, data_sig=data_sig
    )

    if cls_res.get("available") and cls_res["holdout"].get("available"):
        ho = cls_res["holdout"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("测试集 ROC-AUC", f"{ho['auc']:.4f}")
        m2.metric("F1-Score", f"{ho['f1']:.4f}")
        m3.metric("Precision", f"{ho['precision']:.4f}")
        m4.metric("Recall", f"{ho['recall']:.4f}")
        m5.metric("Accuracy", f"{ho['accuracy']:.4f}")

        p1, p2, p3 = st.columns([1.0, 1.0, 1.1])
        with p1:
            fig_cm = px.imshow(ho["cm"], x=ho["class_names"], y=ho["class_names"], text_auto=True, color_continuous_scale="Blues", labels=dict(x="预测", y="真实"), title="测试集混淆矩阵")
            fig_cm.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_cm, width="stretch")
        with p2:
            if ho.get("roc") is not None:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=ho["roc"]["fpr"], y=ho["roc"]["tpr"], mode="lines", name=f"AUC={ho['roc']['auc']:.3f}", line=dict(color="#2563eb", width=2.5)))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#94a3b8")))
                fig_roc.update_layout(title="ROC 曲线", xaxis_title="FPR", yaxis_title="TPR", height=340, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_roc, width="stretch")
            else:
                st.dataframe(ho["feature_importance"].head(10), width="stretch", hide_index=True)
        with p3:
            fig_imp = px.bar(ho["feature_importance"].head(10).iloc[::-1], x="重要性", y="特征", orientation="h", title="Top 10 特征重要性", color_discrete_sequence=["#0d9488"])
            fig_imp.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_imp, width="stretch")

        if not ho["subgroup_df"].empty:
            with st.expander("按数据质量与临床队列拆解测试准确率", expanded=False):
                st.dataframe(ho["subgroup_df"], width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("步态事件检测一致性评估")
    st.caption("注：事件参考基准来自数据集官方 meta.json 算法标注（非光学动捕金标准），以下指标衡量 gaitmap 检测结果与参考标注的一致性。")

    tol_ms = st.slider("时间戳匹配容差窗口 (ms)", 50, 200, 120, 10)
    ev_eval = _cached_event_eval(df_master, df_events, df_ref_events, tol_ms / 1000.0, data_sig=data_sig)

    if ev_eval.get("available"):
        es = ev_eval["summary"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("评估试次", f"{es['n_trials']:,}")
        e2.metric("IC 检出覆盖率", f"{es['ic_coverage_mean_pct']:.2f}%")
        e3.metric("TC / IC 检出比", f"{es['tc_ic_ratio_mean_pct']:.2f}%")
        e4.metric("TC 漏检严重试次 (<25%)", f"{es['low_tc_trials']}")

        if not ev_eval.get("timestamp_eval", pd.DataFrame()).empty:
            st.markdown(f"**全量 1,356 试次事件时间戳一致性（容差 ±{tol_ms} ms）**")
            st.dataframe(ev_eval["timestamp_eval"], width="stretch", hide_index=True)

        ec_l, ec_r = st.columns(2)
        with ec_l:
            st.markdown("**按设备分层**")
            st.dataframe(ev_eval["by_device"], width="stretch", hide_index=True)
        with ec_r:
            st.markdown("**按丢包等级分层**")
            st.dataframe(ev_eval["by_packet_loss"], width="stretch", hide_index=True)


# ==============================================================================
# TAB 6: 多传感器组合收益对比 + 转身-躯干-节律关联 + 三 IMU 原型
# ==============================================================================
with tab6:
    st.subheader("多传感器组合收益对比（5-Fold 受试者级 GroupKFold）")

    ab_c1, ab_c2 = st.columns([1.5, 1.0])
    with ab_c1:
        ab_task_label = st.selectbox("消融对比任务", list(task_map.keys()), index=2, key="t6_task")
    with ab_c2:
        ab_model_label = st.radio("评估模型", ["RandomForest", "LogisticRegression"], horizontal=True, key="t6_model")

    ab_cls = _cached_classification(
        df_master,
        task_map[ab_task_label],
        "rf" if ab_model_label == "RandomForest" else "logreg",
        int(seed_input),
        float(split_slider),
        include_ablation=True,
        include_holdout=False,
        data_sig=data_sig,
    )

    if ab_cls.get("available") and not ab_cls["ablation_df"].empty:
        ab_df = ab_cls["ablation_df"]
        col_ab1, col_ab2 = st.columns([1.2, 1.0])
        with col_ab1:
            st.dataframe(ab_df, width="stretch", hide_index=True)
        with col_ab2:
            ab_melt = ab_df.melt(id_vars="传感器配置", value_vars=["ROC-AUC (均值)", "F1-Score", "Accuracy"], var_name="指标", value_name="得分")
            fig_ab = px.bar(
                ab_melt,
                x="传感器配置",
                y="得分",
                color="指标",
                barmode="group",
                range_y=[max(0.4, float(ab_melt["得分"].min()) - 0.08), min(1.0, float(ab_melt["得分"].max()) + 0.05)],
            )
            fig_ab.update_layout(height=360, margin=dict(t=25), legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_ab, width="stretch")

    if not bundle["compare"].empty:
        st.dataframe(bundle["compare"], width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("转身用时、腰背躯干运动幅度与节律变化关联")

    corr_df = compute_turning_rhythm_correlations(df_master)
    if not corr_df.empty:
        c_corr1, c_corr2 = st.columns([1.15, 1.0])
        with c_corr1:
            st.dataframe(corr_df, width="stretch", hide_index=True)
        with c_corr2:
            x_opts = ["uturn_duration_s"] + [c for c in ("lb_acc_rms_m_s2", "lb_gyr_rms_rad_s", "lb_uturn_yaw_peak_rad_s") if c in df_master.columns]
            y_opts = [c for c in ("step_time_cv_pct", "cadence_spm", "step_si_pct", "pre_post_turn_shift_pct") if c in df_master.columns]
            sc_x, sc_y = st.columns(2)
            with sc_x:
                x_opt = st.selectbox("X 轴（转身/躯干）", x_opts, key="t6_x")
            with sc_y:
                y_opt = st.selectbox("Y 轴（步态节律）", y_opts, key="t6_y")
            fig_rel = px.scatter(df_master, x=x_opt, y=y_opt, color="cohort", opacity=0.6, hover_data=["trial_id", "subject_id"])
            fig_rel.update_layout(height=350, margin=dict(t=20))
            st.plotly_chart(fig_rel, width="stretch")

    st.markdown("---")
    st.subheader("双脚 + 腰背三 IMU 自采原型工作台")

    p_c1, p_c2 = st.columns([1.8, 1.0])
    with p_c1:
        proto_files = st.file_uploader("上传三 IMU 重复测量文件 (CSV / TXT)", type=["csv", "txt"], accept_multiple_files=True, key="proto_up")
    with p_c2:
        proto_fs = st.number_input("采样率 (Hz)", min_value=20.0, max_value=500.0, value=100.0, step=10.0)
        st.download_button(
            "📥 下载标准字段模板 (CSV)",
            make_prototype_template_csv().encode("utf-8-sig"),
            "three_imu_prototype_template.csv",
            "text/csv",
            width="stretch",
        )

    if proto_files:
        proto_results, summary_rows = [], []
        for pf in proto_files:
            pdf = read_tabular_flexible(pf)
            res = analyze_prototype_trial(pdf, trial_name=pf.name, default_fs=float(proto_fs))
            if res["status"] == "success":
                proto_results.append((pf.name, pdf, res))
                summary_rows.append(res["summary"])

        if summary_rows:
            sum_df = pd.DataFrame(summary_rows)
            st.dataframe(sum_df, width="stretch", hide_index=True)

            if len(sum_df) >= 2:
                rep_cols = [c for c in ("平均步频(步/分)", "直行步时均值(s)", "步时变异CV(%)", "左右步时对称SI(%)", "转身用时(s)", "躯干Acc_RMS(m/s²)", "躯干Gyr_RMS(rad/s)") if c in sum_df.columns]
                rep_rows = []
                for c in rep_cols:
                    vals = pd.to_numeric(sum_df[c], errors="coerce").dropna()
                    if len(vals) >= 2:
                        m, sd = float(vals.mean()), float(vals.std(ddof=1))
                        rep_rows.append({"指标": c, "试次数": len(vals), "均值": round(m, 3), "SD": round(sd, 3), "重复测量 CV(%)": round(sd / m * 100.0, 2) if m != 0 else np.nan})
                if rep_rows:
                    st.markdown("**重复测量一致性**")
                    st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

            sel_pname = st.selectbox("选择试次查看原始曲线", [x[0] for x in proto_results])
            _, sel_pdf, sel_pres = next(x for x in proto_results if x[0] == sel_pname)
            insp = sel_pres["inspection"]
            t_p = insp["t_sec"]
            turn_info = insp["turn_analysis"]
            p_steps = sel_pres["steps"]

            fig_p = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.07,
                subplot_titles=(f"{sel_pname} · 腰背偏航角速度", "双足矢状面角速度与 IC 事件", "逐周期步时变化"),
            )
            if turn_info.get("available"):
                fig_p.add_trace(go.Scatter(x=t_p, y=turn_info["yaw_lp_rad_s"], mode="lines", name=turn_info["yaw_col"], line=dict(color="#d97706", width=2)), row=1, col=1)
            for fc, color in (("LF", "#2563eb"), ("RF", "#10b981")):
                fev = sel_pres["foot_events"].get(fc)
                if fev:
                    ch = fev["channel"]
                    fig_p.add_trace(go.Scatter(x=t_p, y=pd.to_numeric(sel_pdf[ch], errors="coerce"), mode="lines", name=fc, line=dict(color=color, width=1.4)), row=2, col=1)
                    for ic_t in fev["ic_s"]:
                        fig_p.add_vline(x=ic_t, line_color=color, line_width=0.9, opacity=0.45, row=2, col=1)
            if not p_steps.empty:
                fig_p.add_trace(go.Scatter(x=p_steps["mid_s"], y=p_steps["step_time_s"], mode="lines+markers", name="步时 (s)", line=dict(color="#ef4444", width=2)), row=3, col=1)
            if turn_info.get("available") and not turn_info["turns"].empty:
                for _, tr in turn_info["turns"].iterrows():
                    for r_i in (1, 2, 3):
                        fig_p.add_vrect(x0=float(tr["起始时间(s)"]), x1=float(tr["结束时间(s)"]), fillcolor="rgba(245,158,11,0.20)", line_width=0, row=r_i, col=1)
            fig_p.update_layout(height=640, xaxis3_title="时间 (s)", margin=dict(l=40, r=20, t=40, b=35))
            st.plotly_chart(fig_p, width="stretch")

            ps = sel_pres["summary"]
            md_report = (
                f"# 三 IMU 步态与转身分析说明（{sel_pname}）\n\n"
                f"- **步行节律与对称性**：有效步数 {ps['检出步数']}，步频 {ps['平均步频(步/分)']} 步/分，直行步时 {ps['直行步时均值(s)']} s，CV = {ps['步时变异CV(%)']}%，Step SI = {ps['左右步时对称SI(%)']}%。\n"
                f"- **转身与躯干运动**：转身用时 {ps['转身用时(s)']} s（偏航转角 {ps['偏航转角(deg)']}°），躯干 Acc RMS = {ps['躯干Acc_RMS(m/s²)']} m/s²，Gyr RMS = {ps['躯干Gyr_RMS(rad/s)']} rad/s。\n"
                f"- **节律关联**：转身段相对直行基线的步时变化为 {ps['转身节律变化(%)']}%。\n"
            )
            st.download_button("📥 导出分析说明 (Markdown)", md_report.encode("utf-8"), f"{Path(sel_pname).stem}_report.md", "text/markdown")


# ==============================================================================
# TAB 7: 数据明细、方法说明与导出
# ==============================================================================
with tab7:
    st.subheader("试次分析主表与导出")
    filter_coh = st.multiselect("按队列筛选", sorted(df_master["cohort"].unique().tolist()), default=sorted(df_master["cohort"].unique().tolist()))
    view_master = df_master[df_master["cohort"].isin(filter_coh)]
    st.dataframe(view_master, width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button("📥 导出试次分析主表 (CSV)", view_master.to_csv(index=False).encode("utf-8-sig"), "gait_master_analysis.csv", "text/csv", type="primary", width="stretch")
    with d2:
        if not df_steps.empty:
            abn_export = df_steps[df_steps["is_step_anomaly"]]
            st.download_button(f"📥 导出异常步态片段 ({len(abn_export):,} 条)", abn_export.to_csv(index=False).encode("utf-8-sig"), "gait_step_anomalies.csv", "text/csv", width="stretch")

    if not bundle["subject"].empty:
        with st.expander("受试者汇总表 (subject_metrics.csv)"):
            st.dataframe(bundle["subject"], width="stretch", hide_index=True)

    if not df_qlabels.empty:
        with st.expander(f"质量事件明细表 (quality_labels.csv, 前 500 / {len(df_qlabels):,} 条)"):
            qtype_f = st.multiselect("事件类型", sorted(df_qlabels["event_type"].unique().tolist()), default=sorted(df_qlabels["event_type"].unique().tolist()))
            st.dataframe(df_qlabels[df_qlabels["event_type"].isin(qtype_f)].head(500), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("方法边界与参考文献")
    st.markdown(
        """
        - **参考标注来源**：Clinical Gait Signals 的 `meta.json` 步态事件/转身边界及 `gaitmap`（`filtered_rampp`）输出均为算法参考标注（非光学动捕/测力台金标准），误差指标表示算法间一致性。
        - **可穿戴 IMU 解释边界**：适合刻画步频、步时变异性、双脚时间对称性（Step SI）、转身用时与躯干动态稳定性，但不构成临床医学诊断，且受佩戴位置、坐标系标准化、铁磁干扰及无线丢包影响。
        - **数据集获取口径**：Clinical Gait Signals 可于 Figshare 直接下载；`gaitmap-datasets` 区分直接下载与需邮件/协议申请的数据（部分 eGait 临床数据需申请获取）。
        - **参考文献**：Voisard et al., *Clinical Gait Signals*, *Scientific Data* 12:1674 (2025); Küderle et al., *Gaitmap—An Open Ecosystem for IMU-Based Human Gait Analysis and Algorithm Benchmarking*, IEEE OJEMB (2024).
        """
    )
