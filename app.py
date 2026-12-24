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
    run_pdrkf_synthetic_benchmark,
    run_subject_split_classification,
)
from signal_processor import (
    analyze_prototype_trial,
    benchmark_event_detectors_on_samples,
    build_packet_loss_mask,
    detect_coupled_gait_events,
    detect_foot_events_gyro,
    evaluate_event_timestamps,
    inspect_imu_signal,
    make_prototype_template_csv,
    read_tabular_flexible,
    simulate_event_stress_test,
)

# ================= 1. 页面配置与视觉设计系统 =================
st.set_page_config(
    page_title="Multi-IMU 步态分析系统",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] { background: transparent !important; }

/* 隐藏左侧侧边栏及展开按钮，主画布全宽展示 */
section[data-testid="stSidebar"],
div[data-testid="collapsedControl"],
div[data-testid="stSidebarCollapsedControl"],
button[data-testid="stExpandSidebarButton"] {
    display: none !important;
}

/* 顶部保留留白避免被 Streamlit Cloud 顶栏遮挡 */
.block-container {
    padding-top: 3.8rem !important;
    padding-bottom: 2.8rem;
    max-width: 1440px;
}

/* ---------- 精简首屏 Hero ---------- */
.hero {
    background-color: #FFFFFF;
    background-image:
        radial-gradient(840px 220px at 100% 0%, rgba(15, 82, 186, 0.065), rgba(15, 82, 186, 0) 70%),
        radial-gradient(640px 180px at 0% 100%, rgba(13, 148, 136, 0.04), rgba(13, 148, 136, 0) 70%);
    border: 1px solid #E3E8EF;
    border-radius: 16px;
    padding: 1.3rem 1.8rem 0 1.8rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 12px 30px -22px rgba(15, 23, 42, 0.20);
    margin-bottom: 0.85rem;
}
.hero-title {
    font-size: 1.88rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0B1324;
    line-height: 1.25;
    margin: 0;
}
.hero-stats {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    margin-top: 1.05rem;
    border-top: 1px solid #EDF1F6;
}
.hero-stat {
    padding: 0.82rem 1.15rem 0.92rem 1.15rem;
    border-left: 1px solid #EDF1F6;
}
.hero-stat:first-child { border-left: none; padding-left: 0; }
.hs-label { font-size: 0.78rem; color: #64748B; font-weight: 500; }
.hs-value {
    font-size: 1.6rem;
    font-weight: 650;
    color: #0B1324;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    margin-top: 0.14rem;
    line-height: 1.2;
}
.hs-value small { font-size: 0.86rem; font-weight: 500; color: #64748B; margin-left: 0.15rem; letter-spacing: 0; }
@media (max-width: 960px) {
    .hero-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .hero-stat { border-left: none; padding-left: 0; }
    .hero-title { font-size: 1.5rem; }
}

/* ---------- 分段式导航标签 ---------- */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 4px;
    background: #E8ECF2;
    padding: 4px;
    border-radius: 12px;
    width: fit-content;
    max-width: 100%;
    margin-bottom: 1.0rem;
}
div[data-testid="stTabs"] [role="tablist"]::after { display: none !important; }
div[data-testid="stTabs"] [data-testid="stTab"] {
    padding: 0 1.02rem;
    height: 2.35rem;
    border-radius: 9px;
    color: #475569;
    font-weight: 500;
    transition: color 0.15s ease, background-color 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stTabs"] [data-testid="stTab"] p { font-size: 0.92rem; font-weight: inherit; }
div[data-testid="stTabs"] [data-testid="stTab"][data-hovered] { color: #0F172A; background: rgba(255, 255, 255, 0.55); }
div[data-testid="stTabs"] [data-testid="stTab"][data-selected] {
    color: #0F52BA;
    font-weight: 600;
    background: #FFFFFF;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08), 0 2px 8px -2px rgba(15, 23, 42, 0.10);
}
div[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }

/* ---------- 卡片容器 ---------- */
div[class*="st-key-card_"] {
    background: #FFFFFF;
    border: 1px solid #E3E8EF !important;
    border-radius: 16px !important;
    padding: 1.15rem 1.35rem 1.0rem 1.35rem !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.035), 0 10px 28px -20px rgba(15, 23, 42, 0.18);
}
.card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 0.25rem;
}
.card-title { font-size: 1.04rem; font-weight: 650; color: #0B1324; letter-spacing: -0.01em; line-height: 1.4; }
.card-cap { font-size: 0.8rem; color: #7A8AA0; margin-top: 0.12rem; line-height: 1.45; }
.card-stat { text-align: right; white-space: nowrap; }
.card-stat-v {
    font-size: 1.42rem;
    font-weight: 700;
    color: #0F52BA;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}
.card-stat-l { font-size: 0.74rem; color: #7A8AA0; margin-top: 0.08rem; }
.sub-title { font-size: 0.92rem; font-weight: 600; color: #1E293B; margin: 0.55rem 0 0.35rem 0; }

/* ---------- 算法增益条目 ---------- */
.gain-row {
    display: grid;
    grid-template-columns: 1fr auto;
    align-items: center;
    gap: 0.8rem;
    padding: 0.78rem 0;
    border-top: 1px solid #EEF2F7;
}
.gain-row:first-of-type { border-top: none; }
.gain-name { font-size: 0.93rem; font-weight: 600; color: #0B1324; }
.gain-desc { font-size: 0.8rem; color: #64748B; margin-top: 0.12rem; }
.gain-num {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0F52BA;
    font-variant-numeric: tabular-nums;
    text-align: right;
    white-space: nowrap;
}
.gain-sub { font-size: 0.73rem; color: #0D9488; font-weight: 600; text-align: right; }

/* ---------- 指标卡 ---------- */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E3E8EF;
    border-radius: 12px;
    padding: 0.82rem 1.0rem;
    min-height: 88px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.035);
}
div[class*="st-key-card_"] div[data-testid="stMetric"] {
    background-color: #F7F9FC;
    border: 1px solid #EEF2F7;
    box-shadow: none;
    min-height: 82px;
}
div[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; font-weight: 500 !important; color: #64748B !important; }
div[data-testid="stMetricValue"] {
    font-size: 1.38rem !important;
    font-weight: 650 !important;
    color: #0B1324 !important;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.015em;
}
div[data-testid="stMetricDelta"] { font-size: 0.75rem !important; }
div[data-testid="stMetricDelta"] svg { display: none !important; }
div[data-testid="stMetricDelta"] div { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }

/* ---------- 控件、折叠区与表格 ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 9px;
    font-weight: 500;
    font-size: 0.86rem;
    transition: all 0.15s ease;
}
div[data-testid="stExpander"] details {
    background-color: #FFFFFF;
    border: 1px solid #E3E8EF;
    border-radius: 12px;
}
div[data-testid="stExpander"] summary p { font-size: 0.88rem; font-weight: 550; color: #334155; }
div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
div[data-testid="stWidgetLabel"] p { font-size: 0.82rem; color: #475569; font-weight: 500; }
</style>
""",
    unsafe_allow_html=True,
)

# ================= 2. 统一配色与可读字段映射 =================
PLOT_CFG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

GROUP_COLORS = {
    "healthy": "#0D9488",
    "ortho": "#2563EB",
    "neuro": "#E11D48",
    "unknown": "#64748B",
}

GROUP_ZH = {
    "healthy": "健康对照",
    "ortho": "骨科病理",
    "neuro": "神经病理",
}

GROUP_ZH_COLORS = {"健康对照": "#0D9488", "骨科病理": "#2563EB", "神经病理": "#E11D48", "其他": "#64748B"}

COHORT_COLORS = {
    "HS": "#0D9488",
    "ACL": "#0284C7",
    "HOA": "#1D4ED8",
    "KOA": "#4F46E5",
    "CIPN": "#D97706",
    "PD": "#EA580C",
    "RIL": "#9333EA",
    "CVA": "#E11D48",
}

FEATURE_LABELS = {
    "cadence_spm": "步频 (步/分)",
    "step_time_mean_s": "平均步时 (s)",
    "step_time_cv_pct": "步时变异 CV (%)",
    "stride_time_mean_s": "跨步时间 (s)",
    "stride_time_cv_pct": "跨步变异 CV (%)",
    "step_si_pct": "步时对称 Step SI (%)",
    "stride_si_pct": "跨步对称 Stride SI (%)",
    "alternation_pct": "左右交替率 (%)",
    "uturn_duration_s": "转身用时 (s)",
    "stationary_duration_s": "静止时长 (s)",
    "pre_post_turn_shift_pct": "转身前后节律偏移 (%)",
    "left_stride_time_mean_s": "左足跨步时间 (s)",
    "right_stride_time_mean_s": "右足跨步时间 (s)",
    "left_stride_time_cv_pct": "左足跨步变异 (%)",
    "right_stride_time_cv_pct": "右足跨步变异 (%)",
    "left_cadence_approx_spm": "左足推算步频",
    "right_cadence_approx_spm": "右足推算步频",
    "left_n_initial_contacts": "左足着地步数",
    "right_n_initial_contacts": "右足着地步数",
    "lb_acc_rms_m_s2": "腰背加速度 RMS (m/s²)",
    "lb_v_acc_rms_m_s2": "腰背垂直加速度 RMS",
    "lb_ml_acc_rms_m_s2": "腰背左右晃动 RMS",
    "lb_ap_acc_rms_m_s2": "腰背前后加速度 RMS",
    "lb_gyr_rms_rad_s": "腰背角速度 RMS (rad/s)",
    "lb_uturn_yaw_peak_rad_s": "转身腰背峰值角速度 (rad/s)",
    "lb_uturn_yaw_mean_rad_s": "转身腰背平均角速度",
    "lb_uturn_angle_deg": "转身偏航转角 (°)",
    "lb_uturn_acc_rms_m_s2": "转身期躯干加速度 RMS",
    "lb_uturn_gyr_rms_rad_s": "转身期躯干角速度 RMS",
}

ABLATION_SHORT = {
    "单脚 - 左脚 (LF)": "单脚 LF",
    "单脚 - 右脚 (RF)": "单脚 RF",
    "双脚 (LF + RF)": "双脚 LF+RF",
    "双脚 + 转身/静立上下文": "双脚 + 转身",
    "双脚 + 腰背 IMU (LF + RF + LB)": "双脚 + 腰背 LB",
}

TASK_MAP = {
    "健康对照 (HS) vs 病理步态": "healthy_vs_pathological",
    "健康对照 (HS) vs 脑卒中 (CVA)": "healthy_vs_cva",
    "健康对照 (HS) vs 帕金森病 (PD)": "healthy_vs_pd",
    "三分类：健康 vs 骨科 vs 神经科": "three_group",
}

MODEL_OPTIONS = {"RandomForest": "rf", "LogisticRegression": "logreg"}

SAMPLE_LABELS = {
    "CVA_1_1": "CVA_1_1 · 脑卒中",
    "RIL_12_1": "RIL_12_1 · 脑白质病",
    "KOA_17_4": "KOA_17_4 · 重度丢包",
    "PD_23_3": "PD_23_3 · 帕金森病",
    "HS_1_1": "HS_1_1 · 健康对照",
    "HS_28_2": "HS_28_2 · 计数器回绕",
}


def _style_fig(fig: go.Figure, height: int = 380, title: str | None = None, show_legend: bool = True) -> go.Figure:
    """Apply clean, projector-legible styling to any Plotly figure."""
    legend_cfg = (
        dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12, color="#475569"),
            title=dict(text=""),
        )
        if title
        else dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12, color="#475569"),
            title=dict(text=""),
        )
    )
    layout_kw: dict[str, Any] = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, PingFang SC, Microsoft YaHei, sans-serif",
            size=12.5,
            color="#334155",
        ),
        margin=dict(l=48, r=20, t=44 if title else 34, b=78 if (title and show_legend) else 42),
        showlegend=show_legend,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12.5)),
        legend=legend_cfg,
        barcornerradius=5,
        bargap=0.28,
    )
    if title:
        layout_kw["title"] = dict(text=title, x=0.0, xanchor="left", font=dict(size=14, color="#0B1324"))
    fig.update_layout(**layout_kw)
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickcolor="#CBD5E1", tickfont=dict(color="#64748B", size=12.5))
    fig.update_yaxes(gridcolor="#EEF2F6", zerolinecolor="#E2E8F0", linecolor="#E2E8F0", tickfont=dict(color="#64748B", size=12.5))
    return fig


def _card(key: str):
    """Elevated white surface for one chart/control group."""
    return st.container(border=True, key=f"card_{key}")


def _card_head(title: str, caption: str | None = None, stat: str | None = None, stat_label: str | None = None) -> None:
    cap_html = f'<div class="card-cap">{caption}</div>' if caption else ""
    stat_html = ""
    if stat:
        lbl = f'<div class="card-stat-l">{stat_label}</div>' if stat_label else ""
        stat_html = f'<div class="card-stat"><div class="card-stat-v">{stat}</div>{lbl}</div>'
    st.markdown(
        f'<div class="card-head"><div><div class="card-title">{title}</div>{cap_html}</div>{stat_html}</div>',
        unsafe_allow_html=True,
    )


def _sub(title: str) -> None:
    st.markdown(f'<div class="sub-title">{title}</div>', unsafe_allow_html=True)


def _gap(rem: float = 0.75) -> None:
    st.markdown(f"<div style='height: {rem}rem'></div>", unsafe_allow_html=True)


def _prog(fmt: str = "%.3f", lo: float = 0.0, hi: float = 1.0):
    return st.column_config.ProgressColumn(format=fmt, min_value=lo, max_value=hi)


def _render_hero(stats: list[tuple[str, str, str]] | None = None) -> None:
    """Compact header with title and crisp KPI strip (no redundant sub-captions)."""
    if stats:
        cells = "".join(
            f'<div class="hero-stat"><div class="hs-label">{lbl}</div>'
            f'<div class="hs-value">{val}<small>{unit}</small></div></div>'
            for lbl, val, unit in stats
        )
        stats_html = f'<div class="hero-stats">{cells}</div>'
    else:
        stats_html = "<div style='height: 1.2rem'></div>"
    st.markdown(
        '<div class="hero">'
        '<div class="hero-title">Multi-IMU 步态分析与异常片段提示系统</div>'
        f"{stats_html}"
        "</div>",
        unsafe_allow_html=True,
    )


# ================= 3. 缓存封装 =================
@st.cache_data(show_spinner="正在加载步态数据...")
def _cached_default_bundle() -> dict[str, Any]:
    return load_base_bundle()


@st.cache_data(show_spinner="正在运行节律异常分析...")
def _cached_dynamic_bundle(
    _bundle: dict[str, Any],
    mad_threshold: float,
    test_split: float,
    seed: int,
    data_sig: str = "default",
) -> dict[str, Any]:
    _ = data_sig
    return apply_anomaly_and_split(_bundle, mad_threshold=mad_threshold, test_split=test_split, seed=seed)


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


@st.cache_data(show_spinner="正在计算事件一致性...")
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
def _cached_sample_event_benchmark(
    _sample_trials: dict[str, dict[str, Path]],
    _df_ref_events: pd.DataFrame,
    tol_s: float = 0.10,
    data_sig: str = "default",
) -> dict[str, Any]:
    _ = data_sig
    return benchmark_event_detectors_on_samples(_sample_trials, _df_ref_events, tol_s=tol_s)


@st.cache_data(show_spinner=False)
def _cached_stress_test(
    path_str: str,
    trial_id: str,
    _df_ref_events: pd.DataFrame,
    mode: str,
    target_foot: str = "RF",
) -> pd.DataFrame:
    df = read_tabular_flexible(path_str)
    insp = inspect_imu_signal(df, default_fs=100.0, filename=Path(path_str).name)
    if not insp.get("available"):
        return pd.DataFrame()
    return simulate_event_stress_test(df, insp["t_sec"], _df_ref_events, trial_id, fs=insp["fs"], mode=mode, target_foot=target_foot)


@st.cache_data(show_spinner=False)
def _cached_pdrkf_synthetic(z_thresh: float) -> pd.DataFrame:
    return run_pdrkf_synthetic_benchmark(z_thresh=z_thresh, n_trials=120, seed=2026)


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
    detector_mode: str = "coupled",
) -> None:
    """Render clean multi-channel IMU waveform with event overlays (coupled Viterbi or baseline)."""
    insp = inspect_imu_signal(df_sig, default_fs=100.0, filename=sig_name)
    if not insp["available"]:
        st.warning("信号文件为空。")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("采样率", f"{insp['fs']:.0f} Hz")
    m2.metric("记录时长", f"{insp['duration_s']:.2f} s")
    m3.metric("传感器通道", ", ".join(insp["sensor_groups"].keys()) or "-")
    pl_n = int(insp["segments"]["片段类型"].str.contains("丢包").sum()) if not insp["segments"].empty else 0
    m4.metric("丢包 / 计数器回绕", f"{pl_n} 段 · {insp['wrap_count']} 次")

    sg = insp["sensor_groups"]
    avail_sensors = list(sg.keys())
    t_sec = insp["t_sec"]
    pl_mask = build_packet_loss_mask(insp, len(df_sig))

    coupled_ev: dict[str, Any] = {}
    if detector_mode == "coupled":
        coupled_ev = detect_coupled_gait_events(
            df_sig,
            t_sec,
            fs=insp["fs"],
            pl_mask=pl_mask,
            sensor_groups=sg,
            force_positive_swing=insp["is_official_processed"],
        )

    def _get_foot_det(fc: str) -> dict[str, np.ndarray]:
        if detector_mode == "coupled" and coupled_ev.get("available") and fc in coupled_ev:
            return coupled_ev[fc]
        gcols = sg[fc]["Gyr"]
        sag_col = next((c for c in gcols if c.lower().endswith("_y")), gcols[0])
        return detect_foot_events_gyro(
            t_sec,
            pd.to_numeric(df_sig[sag_col], errors="coerce").to_numpy(dtype=float),
            fs=insp["fs"],
            force_positive_swing=insp["is_official_processed"],
        )

    if avail_sensors:
        c1, c2, c3, c4 = st.columns([1.35, 1.3, 1.5, 0.95], vertical_alignment="bottom")
        with c1:
            default_s = [s for s in ("LB", "LF", "RF") if s in avail_sensors] or avail_sensors[: min(3, len(avail_sensors))]
            chosen_sensors = st.multiselect("显示传感器", avail_sensors, default=default_s, key=f"{key_prefix}_sens")
        with c2:
            sig_kind = st.segmented_control(
                "通道类型", ["Gyr", "Acc", "FreeAcc"], default="Gyr", required=True, key=f"{key_prefix}_kind"
            ) or "Gyr"
        with c3:
            t_max = max(0.5, round(float(t_sec[-1]), 2)) if len(t_sec) > 1 else 1.0
            t_win = st.slider("时间窗口 (s)", 0.0, t_max, (0.0, t_max), step=0.1, key=f"{key_prefix}_win")
        with c4:
            show_events = st.toggle("步态事件标记", value=True, key=f"{key_prefix}_ev")

        if chosen_sensors:
            win_mask = (t_sec >= t_win[0]) & (t_sec <= t_win[1])
            t_sub = t_sec[win_mask]
            df_sub = df_sig.loc[win_mask]

            sensor_zh = {"HE": "头部 HE", "LB": "腰背 LB", "LF": "左足 LF", "RF": "右足 RF"}
            fig = make_subplots(
                rows=len(chosen_sensors),
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.07,
                subplot_titles=[f"{sensor_zh.get(s, s)} · {sig_kind}" for s in chosen_sensors],
            )
            axis_colors = ["#1D4ED8", "#0D9488", "#D97706"]

            for r_idx, s in enumerate(chosen_sensors, 1):
                cols_plot = sg[s].get(sig_kind) or sg[s].get("Gyr") or sg[s].get("Acc") or []
                for c_i, col in enumerate(cols_plot):
                    axis_lbl = col.split("_")[-1] if "_" in col else col
                    fig.add_trace(
                        go.Scatter(
                            x=t_sub,
                            y=pd.to_numeric(df_sub[col], errors="coerce").to_numpy(dtype=float),
                            mode="lines",
                            name=f"{axis_lbl} 轴",
                            line=dict(color=axis_colors[c_i % len(axis_colors)], width=1.5),
                            legendgroup=axis_lbl,
                            showlegend=(r_idx == 1),
                        ),
                        row=r_idx,
                        col=1,
                    )

                if not insp["segments"].empty:
                    seg_colors = {
                        "转身 (uturn_lumbar)": "rgba(217, 119, 6, 0.14)",
                        "静止 (stationary)": "rgba(148, 163, 184, 0.14)",
                        "丢包 (packet_loss)": "rgba(225, 29, 72, 0.16)",
                        "部分缺失 (missing/partial)": "rgba(225, 29, 72, 0.14)",
                    }
                    for _, srow in insp["segments"].iterrows():
                        s0, s1 = float(srow["起始时间(s)"]), float(srow["结束时间(s)"])
                        if s1 < t_win[0] or s0 > t_win[1]:
                            continue
                        fig.add_vrect(
                            x0=max(s0, t_win[0]),
                            x1=min(s1, t_win[1]),
                            fillcolor=seg_colors.get(srow["片段类型"], "rgba(100,116,139,0.10)"),
                            line_width=0,
                            row=r_idx,
                            col=1,
                        )

                if show_events and s in ("LF", "RF") and sg[s].get("Gyr"):
                    det = _get_foot_det(s)
                    for ic_t in det["ic_s"]:
                        if t_win[0] <= ic_t <= t_win[1]:
                            fig.add_vline(x=ic_t, line_color="#0D9488", line_width=1.1, opacity=0.6, row=r_idx, col=1)
                    for tc_t in det["tc_s"]:
                        if t_win[0] <= tc_t <= t_win[1]:
                            fig.add_vline(x=tc_t, line_color="#E11D48", line_width=1.0, line_dash="dot", opacity=0.48, row=r_idx, col=1)

            _style_fig(fig, height=max(330, 215 * len(chosen_sensors)))
            fig.update_xaxes(title_text="时间 (s)", row=len(chosen_sensors), col=1)
            for ann in fig.layout.annotations:
                ann.font = dict(size=13, color="#1E293B")
            st.plotly_chart(fig, width="stretch", config=PLOT_CFG, key=f"{key_prefix}_wave_chart")

            ref_src = df_ref_events if (df_ref_events is not None and not df_ref_events.empty) else df_events
            if show_events and trial_id and ref_src is not None and not ref_src.empty:
                ev_match = ref_src[ref_src["trial_id"] == trial_id]
                if not ev_match.empty:
                    eval_rows = []
                    for fc, side in (("LF", "left"), ("RF", "right")):
                        if fc not in sg or not sg[fc].get("Gyr"):
                            continue
                        det = _get_foot_det(fc)
                        for etype, k in (("initial_contact", "ic_s"), ("terminal_contact", "tc_s")):
                            rt = ev_match[(ev_match["foot"] == side) & (ev_match["event_type"] == etype)]["timestamp_s"].to_numpy(dtype=float)
                            if rt.size:
                                r = evaluate_event_timestamps(det[k], rt, tol_s=0.10)
                                eval_rows.append(
                                    {
                                        "足别": "左足" if side == "left" else "右足",
                                        "事件": "IC 着地" if etype == "initial_contact" else "TC 离地",
                                        "参考数": r["n_ref"],
                                        "检出数": r["n_pred"],
                                        "F1": r["f1"],
                                        "MAE (ms)": r["mae_ms"],
                                        "RMSE (ms)": r["rmse_ms"],
                                    }
                                )
                    if eval_rows:
                        with st.expander("步态事件检测误差明细（±100 ms）", expanded=False):
                            st.dataframe(
                                pd.DataFrame(eval_rows),
                                width="stretch",
                                hide_index=True,
                                column_config={
                                    "F1": _prog(),
                                    "MAE (ms)": st.column_config.NumberColumn(format="%.1f"),
                                    "RMSE (ms)": st.column_config.NumberColumn(format="%.1f"),
                                },
                            )

    with st.expander("单位检查与特殊片段明细", expanded=False):
        u_col, s_col = st.columns(2)
        with u_col:
            if not insp["unit_checks"].empty:
                st.dataframe(insp["unit_checks"], width="stretch", hide_index=True)
        with s_col:
            if not insp["segments"].empty:
                st.dataframe(insp["segments"], width="stretch", hide_index=True)
            else:
                st.caption("未检出异常片段。")


# ================= 4. 数据预加载与中心化参数/数据源面板 =================
# 参数默认值在 session_state 中统一管理，不再占用左侧栏空间
mad_slider = float(st.session_state.get("cfg_mad", 2.5))
split_slider = float(st.session_state.get("cfg_split", 0.20))
seed_input = int(st.session_state.get("cfg_seed", 42))
data_mode = str(st.session_state.get("cfg_mode", "内置数据集"))

file_trial = file_events = file_compare = file_raw_upload = None

# 顶部占位先渲染 Hero（拿到动态数字后再填），参数配置折叠条整合在中间板块
hero_slot = st.empty()

with st.expander("参数配置与外部数据", expanded=False):
    cfg_l, cfg_r = st.columns([1.65, 1.35], gap="large")
    with cfg_l:
        p1, p2, p3 = st.columns([1.25, 1.25, 0.9])
        with p1:
            mad_slider = st.slider("节律异常阈值 (Z / MAD)", 1.5, 4.5, mad_slider, 0.1, key="cfg_mad")
        with p2:
            split_slider = st.slider("测试集受试者比例", 0.10, 0.40, split_slider, 0.05, key="cfg_split")
        with p3:
            seed_input = int(st.number_input("随机划分种子", min_value=0, max_value=9999, value=seed_input, step=1, key="cfg_seed"))
    with cfg_r:
        data_mode = st.segmented_control(
            "数据源", ["内置数据集", "导入外部 CSV"], default=data_mode, required=True, key="cfg_mode"
        ) or "内置数据集"
        if data_mode == "导入外部 CSV":
            u1, u2, u3 = st.columns(3)
            with u1:
                file_trial = st.file_uploader("Trial 指标表 (CSV)", type=["csv", "txt"], key="up_trial")
            with u2:
                file_events = st.file_uploader("步态事件表 (可选)", type=["csv", "txt"], key="up_ev")
            with u3:
                file_compare = st.file_uploader("传感器对比表 (可选)", type=["csv", "txt"], key="up_cmp_ext")
        else:
            u1, u2 = st.columns(2)
            with u1:
                file_raw_upload = st.file_uploader("自定义多通道 IMU (TXT/CSV)", type=["txt", "csv"], key="up_raw")
            with u2:
                file_compare = st.file_uploader("传感器对比表 (CSV)", type=["csv"], key="up_cmp")

# ================= 5. 加载与预处理 =================
if data_mode == "导入外部 CSV":
    if file_trial is None:
        with hero_slot:
            _render_hero()
        st.info("请展开上方「参数配置与外部数据」上传 Trial 指标表，或切换回内置数据集。")
        st.stop()
    bundle = load_base_bundle(file_trial=file_trial, file_events=file_events, file_compare=file_compare)
else:
    bundle = load_base_bundle(file_compare=file_compare) if file_compare is not None else _cached_default_bundle()

if bundle.get("status") != "success":
    with hero_slot:
        _render_hero()
    st.error(f"数据加载失败：{bundle.get('message', '未知错误')}")
    st.stop()

data_sig = f"{data_mode}:{len(bundle['master'])}:{len(bundle['events'])}:{getattr(file_trial, 'name', '')}"
dyn = _cached_dynamic_bundle(bundle, mad_threshold=mad_slider, test_split=split_slider, seed=seed_input, data_sig=data_sig)
df_master: pd.DataFrame = dyn["master"]
df_steps: pd.DataFrame = dyn["steps"]
df_events: pd.DataFrame = bundle["events"]
df_ref_events: pd.DataFrame = bundle["ref_events"]
df_qlabels: pd.DataFrame = bundle["quality_labels"]
df_qsum: pd.DataFrame = bundle["quality_summary"]
df_qcohort: pd.DataFrame = bundle["quality_by_cohort"]
reports: dict[str, Any] = bundle["reports"]
sample_trials: dict[str, dict[str, Path]] = bundle.get("sample_trials", {})
cohort_order = [c for c in ("HS", "ACL", "HOA", "KOA", "CIPN", "PD", "RIL", "CVA") if c in set(df_master["cohort"])]
cohort_group = df_master.groupby("cohort")["group"].first().to_dict() if "group" in df_master.columns else {}

n_step_abn = int(df_steps["pdrkf_is_anomaly"].sum()) if ("pdrkf_is_anomaly" in df_steps.columns and not df_steps.empty) else (
    int(df_steps["is_step_anomaly"].sum()) if not df_steps.empty else 0
)


def _ablation(task_key: str, model_key: str) -> dict[str, Any]:
    """Shared cached entry so overview and multi-sensor tab hit the same cache slot."""
    return _cached_classification(
        df_master,
        task_key,
        model_key,
        int(seed_input),
        float(split_slider),
        include_ablation=True,
        include_holdout=False,
        data_sig=data_sig,
    )


# ================= 6. 填充精简首屏 Hero =================
with hero_slot:
    _render_hero(
        [
            ("独立试次", f"{len(df_master):,}", ""),
            ("受试者", f"{df_master['subject_id'].nunique():,}", "人"),
            ("步态事件", f"{len(df_events):,}", ""),
            ("节律异常步", f"{n_step_abn:,}", ""),
            ("训练 / 测试", f"{len(dyn['train_subjects'])} / {len(dyn['test_subjects'])}", "人"),
        ]
    )

# ================= 7. 分段式全宽导航 =================
tab0, tab_alg, tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["项目总览", "算法对比", "信号回看", "节律异常", "步态参数", "特殊片段", "模型评估", "多传感器对比", "数据导出"]
)


# ==============================================================================
# TAB 0: 项目总览
# ==============================================================================
with tab0:
    ov_l, ov_r = st.columns(2, gap="medium")

    with ov_l:
        with _card("ov_gain"):
            ov_ab = _ablation("healthy_vs_pd", "rf")
            if ov_ab.get("available") and not ov_ab["ablation_df"].empty:
                ab0 = ov_ab["ablation_df"].copy()
                ab0["简称"] = ab0["传感器配置"].map(lambda x: ABLATION_SHORT.get(x, x))
                last = ab0.iloc[-1]
                d_auc = float(last.get("相对单脚 ΔAUC", np.nan))
                d_f1 = float(last.get("相对单脚 ΔF1", np.nan))
                _card_head(
                    "多传感器组合收益",
                    f"HS vs PD · 5 折 GroupKFold · ΔF1 {d_f1:+.3f}",
                    f"{d_auc:+.3f}",
                    "ΔAUC 相对单脚",
                )
                bar_colors = ["#C9D4E5"] * (len(ab0) - 1) + ["#0F52BA"]
                fig_g = go.Figure(
                    go.Bar(
                        x=ab0["ROC-AUC (均值)"],
                        y=ab0["简称"],
                        orientation="h",
                        marker=dict(color=bar_colors),
                        text=[f"{v:.3f}" for v in ab0["ROC-AUC (均值)"]],
                        textposition="outside",
                        textfont=dict(size=13, color="#1E293B"),
                        cliponaxis=False,
                        hovertemplate="%{y} · AUC %{x:.3f}<extra></extra>",
                    )
                )
                _style_fig(fig_g, height=305, show_legend=False)
                lo = max(0.4, float(ab0["ROC-AUC (均值)"].min()) - 0.12)
                fig_g.update_xaxes(range=[lo, 1.0], showgrid=True, gridcolor="#EEF2F6", title_text="ROC-AUC")
                fig_g.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=13, color="#1E293B"))
                fig_g.update_layout(margin=dict(l=8, r=36, t=10, b=38), bargap=0.36)
                st.plotly_chart(fig_g, width="stretch", config=PLOT_CFG, key="t0_gain_chart")
            else:
                _card_head("多传感器组合收益")

    with ov_r:
        with _card("ov_si"):
            if "step_si_pct" in df_master.columns and cohort_order:
                si_mean = df_master.groupby("cohort")["step_si_pct"].mean().reindex(cohort_order)
                hs_si0 = float(si_mean.get("HS", np.nan))
                top_c = str(si_mean.idxmax())
                _card_head(
                    "左右步时不对称（Step SI）",
                    f"异侧步时 L→R vs R→L · 健康均值 {hs_si0:.1f}%",
                    f"{float(si_mean.max()):.1f}%",
                    f"最高队列 · {COHORT_LABELS.get(top_c, top_c)}",
                )
                si_colors = [GROUP_COLORS.get(cohort_group.get(c, "unknown"), "#64748B") for c in si_mean.index]
                fig_si0 = go.Figure(
                    go.Bar(
                        x=list(si_mean.index),
                        y=si_mean.values,
                        marker=dict(color=si_colors),
                        text=[f"{v:.1f}" for v in si_mean.values],
                        textposition="outside",
                        textfont=dict(size=12.5, color="#1E293B"),
                        cliponaxis=False,
                        customdata=[COHORT_LABELS.get(c, c) for c in si_mean.index],
                        hovertemplate="%{customdata} · Step SI %{y:.2f}%<extra></extra>",
                    )
                )
                _style_fig(fig_si0, height=305, show_legend=False)
                fig_si0.update_yaxes(title_text="Step SI (%)", range=[0, float(si_mean.max()) * 1.22])
                fig_si0.update_layout(margin=dict(l=48, r=12, t=10, b=38), bargap=0.38)
                st.plotly_chart(fig_si0, width="stretch", config=PLOT_CFG, key="t0_si_chart")

    _gap(0.6)
    ov_l2, ov_r2 = st.columns([1.45, 1.0], gap="medium")

    with ov_l2:
        with _card("ov_profile"):
            _card_head("临床队列步态画像", "格内为队列均值 · 颜色为相对健康对照的 Z 分数")
            prof_specs = [
                ("cadence_spm", "步频 (步/分)", "{:.0f}"),
                ("step_time_cv_pct", "步时变异 CV (%)", "{:.1f}"),
                ("step_si_pct", "Step SI (%)", "{:.1f}"),
                ("uturn_duration_s", "转身用时 (s)", "{:.2f}"),
                ("lb_acc_rms_m_s2", "腰背加速度 RMS", "{:.2f}"),
            ]
            prof_specs = [p for p in prof_specs if p[0] in df_master.columns]
            if prof_specs and "HS" in cohort_order:
                means = df_master.groupby("cohort")[[p[0] for p in prof_specs]].mean().reindex(cohort_order)
                hs_rows = df_master[df_master["cohort"] == "HS"]
                z_rows, t_rows = [], []
                for col, _, fmt in prof_specs:
                    mu = float(hs_rows[col].mean())
                    sd = float(hs_rows[col].std(ddof=1)) or 1.0
                    z_rows.append(((means[col] - mu) / sd).clip(-2.5, 2.5).round(2).tolist())
                    t_rows.append([fmt.format(v) if pd.notna(v) else "-" for v in means[col]])
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=z_rows,
                        x=cohort_order,
                        y=[p[1] for p in prof_specs],
                        text=t_rows,
                        texttemplate="%{text}",
                        textfont=dict(size=13),
                        colorscale=[[0.0, "#1D4ED8"], [0.5, "#F8FAFC"], [1.0, "#E11D48"]],
                        zmin=-2.5,
                        zmax=2.5,
                        zmid=0,
                        showscale=False,
                        xgap=4,
                        ygap=4,
                        hovertemplate="%{x} · %{y}<br>均值 %{text} · Z = %{z:.2f}<extra></extra>",
                    )
                )
                _style_fig(fig_hm, height=305, show_legend=False)
                fig_hm.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12.5, color="#1E293B"))
                fig_hm.update_xaxes(side="top", tickfont=dict(size=13, color="#1E293B"), linecolor="rgba(0,0,0,0)")
                fig_hm.update_layout(margin=dict(l=8, r=8, t=28, b=8))
                st.plotly_chart(fig_hm, width="stretch", config=PLOT_CFG, key="t0_profile_chart")

    with ov_r2:
        with _card("ov_algo_summary"):
            ev_bm = _cached_sample_event_benchmark(sample_trials, df_ref_events, tol_s=0.10, data_sig=data_sig)
            _card_head("核心算法优化增益", "详见「算法对比」页")
            gain_items = []
            if ev_bm.get("available"):
                s_ev = ev_bm["summary"]
                gain_items.append(
                    (
                        "耦合 Viterbi 事件检测 · IC F1",
                        "步频自适应 + 多通道 ZUPT/冲击 + 双足-腰背解码",
                        f"{s_ev['ic_f1_base']:.3f} → {s_ev['ic_f1_opt']:.3f}",
                        f"+{s_ev['ic_f1_opt'] - s_ev['ic_f1_base']:.3f} F1",
                    )
                )
                gain_items.append(
                    (
                        "着地 / 离地时间戳误差 · MAE",
                        "消除单轴寻峰 ±40 ms 偏置与患侧退化",
                        f"{s_ev['ic_mae_base']:.1f} → {s_ev['ic_mae_opt']:.1f} ms",
                        f"误差降低 {(1 - s_ev['ic_mae_opt'] / max(s_ev['ic_mae_base'], 1e-6)) * 100:.0f}%",
                    )
                )
            if not df_steps.empty and "pdrkf_is_anomaly" in df_steps.columns and "step_si_pct" in df_master.columns:
                sc_ov = df_steps[df_steps["bout"] != "转身段"].merge(df_master[["trial_id", "cohort", "step_si_pct"]], on="trial_id", how="left")
                hi_cva = sc_ov[(sc_ov["cohort"] == "CVA") & (sc_ov["step_si_pct"] > 20)]
                hs_ov = sc_ov[sc_ov["cohort"] == "HS"]
                if not hi_cva.empty and not hs_ov.empty:
                    old_cva = float(hi_cva["is_step_anomaly"].mean() * 100)
                    new_cva = float(hi_cva["pdrkf_is_anomaly"].mean() * 100)
                    old_hs = float(hs_ov["is_step_anomaly"].mean() * 100)
                    new_hs = float(hs_ov["pdrkf_is_anomaly"].mean() * 100)
                    gain_items.append(
                        (
                            "PD-RKF 破解脑卒中方差掩蔽",
                            "重度偏瘫 (SI>20%) 真实异常步检出率",
                            f"{old_cva:.1f}% → {new_cva:.1f}%",
                            f"提升 {new_cva / max(old_cva, 0.1):.1f}×",
                        )
                    )
                    gain_items.append(
                        (
                            "健康对照稳态噪点抑制",
                            "相位解耦 + 丢包异方差降权",
                            f"{old_hs:.1f}% → {new_hs:.1f}%",
                            f"误报下降 {(1 - new_hs / max(old_hs, 0.1)) * 100:.0f}%",
                        )
                    )
            st.markdown(
                "".join(
                    f'<div class="gain-row"><div><div class="gain-name">{nm}</div><div class="gain-desc">{ds}</div></div>'
                    f'<div><div class="gain-num">{val}</div><div class="gain-sub">{sub}</div></div></div>'
                    for nm, ds, val, sub in gain_items
                ),
                unsafe_allow_html=True,
            )


# ==============================================================================
# TAB 1 (NEW): 算法对比与可视化（方向一 + 方向二）
# ==============================================================================
with tab_alg:
    # ---------- 方向一：步态事件检测对比 ----------
    with _card("alg_d1"):
        ev_bm = _cached_sample_event_benchmark(sample_trials, df_ref_events, tol_s=0.10, data_sig=data_sig)
        if ev_bm.get("available"):
            s_ev = ev_bm["summary"]
            _card_head(
                "方向一：步态事件检测对比（基线单轴寻峰 vs 双足-腰背耦合 Viterbi）",
                "融合步频自适应、角加速度、FreeAcc 冲击、ZUPT 零速边沿与双足反相/腰背耦合解码（±100 ms）",
                f"{s_ev['ic_f1_opt']:.3f}",
                f"平均 IC F1 · 基线 {s_ev['ic_f1_base']:.3f}",
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("平均 IC F1", f"{s_ev['ic_f1_opt']:.3f}", delta=f"基线 {s_ev['ic_f1_base']:.3f} (+{s_ev['ic_f1_opt'] - s_ev['ic_f1_base']:.3f})", delta_color="off")
            a2.metric("平均 TC F1", f"{s_ev['tc_f1_opt']:.3f}", delta=f"基线 {s_ev['tc_f1_base']:.3f} (+{s_ev['tc_f1_opt'] - s_ev['tc_f1_base']:.3f})", delta_color="off")
            a3.metric("平均 IC MAE", f"{s_ev['ic_mae_opt']:.1f} ms", delta=f"基线 {s_ev['ic_mae_base']:.1f} ms (−{(1 - s_ev['ic_mae_opt']/max(s_ev['ic_mae_base'],1e-6))*100:.0f}%)", delta_color="off")
            a4.metric("平均 TC MAE", f"{s_ev['tc_mae_opt']:.1f} ms", delta=f"基线 {s_ev['tc_mae_base']:.1f} ms (−{(1 - s_ev['tc_mae_opt']/max(s_ev['tc_mae_base'],1e-6))*100:.0f}%)", delta_color="off")

            _gap(0.35)
            d1_l, d1_r = st.columns([1.05, 1.2], gap="medium")
            with d1_l:
                det_df = ev_bm["detail_df"].copy()
                ic_only = det_df[det_df["事件"] == "IC 着地"].copy()
                ic_only["对象"] = ic_only["试次"] + " " + ic_only["足别"].str.slice(-2)
                ic_melt = ic_only.melt(id_vars="对象", value_vars=["基线 F1", "优化 F1"], var_name="算法", value_name="F1")
                ic_melt["算法"] = ic_melt["算法"].replace({"基线 F1": "基线单轴寻峰", "优化 F1": "耦合 Viterbi"})
                fig_d1_bar = px.bar(
                    ic_melt,
                    x="对象",
                    y="F1",
                    color="算法",
                    barmode="group",
                    color_discrete_sequence=["#CBD5E1", "#0F52BA"],
                    range_y=[0.2, 1.13],
                )
                fig_d1_bar.for_each_trace(
                    lambda tr: tr.update(
                        text=[f"{v:.2f}" for v in tr.y],
                        textposition="outside",
                        textfont=dict(size=10.5, color="#0F52BA"),
                        cliponaxis=False,
                    )
                    if tr.name == "耦合 Viterbi"
                    else tr.update(text=None)
                )
                _style_fig(fig_d1_bar, height=360, title="6 试次 × 双足 IC 着地 F1 对比")
                fig_d1_bar.update_xaxes(title_text="", tickangle=-28, tickfont=dict(size=11))
                st.plotly_chart(fig_d1_bar, width="stretch", config=PLOT_CFG, key="alg_d1_bar")

            with d1_r:
                pref_tids = [t for t in ("CVA_1_1", "RIL_12_1", "KOA_17_4", "PD_23_3", "HS_1_1", "HS_28_2") if t in sample_trials and "processed" in sample_trials[t]]
                wc1, wc2 = st.columns([1.7, 1.0], vertical_alignment="bottom")
                with wc1:
                    sel_d1_tid = st.selectbox("波形对照试次", pref_tids, index=0, format_func=lambda x: SAMPLE_LABELS.get(x, x), key="alg_d1_tid")
                with wc2:
                    default_foot = "RF" if sel_d1_tid in ("CVA_1_1", "KOA_17_4") else "LF"
                    sel_d1_foot = st.segmented_control("足别", ["LF", "RF"], default=default_foot, required=True, key=f"alg_d1_ft_{sel_d1_tid}") or default_foot

                df_d1 = _cached_read_signal(str(sample_trials[sel_d1_tid]["processed"]))
                insp_d1 = inspect_imu_signal(df_d1, default_fs=100.0, filename=sample_trials[sel_d1_tid]["processed"].name)
                t_d1 = insp_d1["t_sec"]
                pl_d1 = build_packet_loss_mask(insp_d1, len(df_d1))
                coup_d1 = detect_coupled_gait_events(df_d1, t_d1, fs=insp_d1["fs"], pl_mask=pl_d1, sensor_groups=insp_d1["sensor_groups"], force_positive_swing=True)
                gy_col = coup_d1[sel_d1_foot]["channel"]
                gy_d1 = pd.to_numeric(df_d1[gy_col], errors="coerce").to_numpy(dtype=float)
                base_d1 = detect_foot_events_gyro(t_d1, gy_d1, fs=insp_d1["fs"], force_positive_swing=True)

                side_str = "left" if sel_d1_foot == "LF" else "right"
                ev_r1 = df_ref_events[(df_ref_events["trial_id"] == sel_d1_tid) & (df_ref_events["foot"] == side_str)]
                ref_ic = ev_r1[ev_r1["event_type"] == "initial_contact"]["timestamp_s"].to_numpy(dtype=float)

                # Zoom to clean 8-second walking window around first 6 strides
                t_start = max(0.0, float(ref_ic[0]) - 0.6) if ref_ic.size else 2.0
                t_end = min(float(t_d1[-1]), t_start + 8.5)
                wm = (t_d1 >= t_start) & (t_d1 <= t_end)
                fig_d1_w = go.Figure()
                fig_d1_w.add_trace(
                    go.Scatter(x=t_d1[wm], y=gy_d1[wm], mode="lines", name=f"{sel_d1_foot} 矢状面角速度", line=dict(color="#64748B", width=1.6))
                )
                for r_t in ref_ic[(ref_ic >= t_start) & (ref_ic <= t_end)]:
                    fig_d1_w.add_vline(x=float(r_t), line_color="#94A3B8", line_dash="dash", line_width=1.1, opacity=0.75)

                b_in = base_d1["ic_s"][(base_d1["ic_s"] >= t_start) & (base_d1["ic_s"] <= t_end)]
                c_in = coup_d1[sel_d1_foot]["ic_s"][(coup_d1[sel_d1_foot]["ic_s"] >= t_start) & (coup_d1[sel_d1_foot]["ic_s"] <= t_end)]
                if b_in.size:
                    fig_d1_w.add_trace(
                        go.Scatter(x=b_in, y=np.interp(b_in, t_d1, gy_d1), mode="markers", name="基线 IC", marker=dict(symbol="x", size=10, color="#EA580C", line=dict(width=2)))
                    )
                if c_in.size:
                    fig_d1_w.add_trace(
                        go.Scatter(x=c_in, y=np.interp(c_in, t_d1, gy_d1), mode="markers", name="耦合 Viterbi IC", marker=dict(symbol="circle", size=9.5, color="#0D9488", line=dict(width=1.4, color="#FFFFFF")))
                    )
                rb_1 = evaluate_event_timestamps(base_d1["ic_s"], ref_ic, tol_s=0.10)
                rc_1 = evaluate_event_timestamps(coup_d1[sel_d1_foot]["ic_s"], ref_ic, tol_s=0.10)
                _style_fig(fig_d1_w, height=320, title=f"{sel_d1_tid} {sel_d1_foot} · 灰虚线=参考 IC（F1: {rb_1['f1']:.2f} → {rc_1['f1']:.2f}）")
                fig_d1_w.update_xaxes(title_text="时间 (s)")
                fig_d1_w.update_yaxes(title_text="rad/s")
                fig_d1_w.update_layout(
                    legend=dict(orientation="h", yanchor="top", y=-0.32, xanchor="center", x=0.5),
                    margin=dict(l=48, r=16, t=44, b=88),
                )
                st.plotly_chart(fig_d1_w, width="stretch", config=PLOT_CFG, key="alg_d1_wave")

            _gap(0.35)
            st_l, st_r = st.columns([1.0, 1.15], gap="medium")
            with st_l:
                stress_mode = st.segmented_control(
                    "鲁棒性压力测试（HS_1_1 右足注入扰动）",
                    ["患侧幅值衰减", "突发丢包注入"],
                    default="患侧幅值衰减",
                    required=True,
                    key="alg_stress_mode",
                ) or "患侧幅值衰减"
                if "HS_1_1" in sample_trials and "processed" in sample_trials["HS_1_1"]:
                    m_key = "attenuation" if stress_mode == "患侧幅值衰减" else "packet_loss"
                    st_df = _cached_stress_test(str(sample_trials["HS_1_1"]["processed"]), "HS_1_1", df_ref_events, m_key, "RF")
                    if not st_df.empty:
                        fig_st_d1 = go.Figure()
                        fig_st_d1.add_trace(go.Scatter(x=st_df["扰动强度 (%)"], y=st_df["耦合 Viterbi IC F1"], mode="lines+markers", name="耦合 IC", line=dict(color="#0F52BA", width=2.5), marker=dict(size=7)))
                        fig_st_d1.add_trace(go.Scatter(x=st_df["扰动强度 (%)"], y=st_df["耦合 Viterbi TC F1"], mode="lines+markers", name="耦合 TC", line=dict(color="#0D9488", width=2.2, dash="dot"), marker=dict(size=6)))
                        fig_st_d1.add_trace(go.Scatter(x=st_df["扰动强度 (%)"], y=st_df["基线 IC F1"], mode="lines+markers", name="基线 IC", line=dict(color="#94A3B8", width=2.0), marker=dict(size=6, symbol="x")))
                        fig_st_d1.add_trace(go.Scatter(x=st_df["扰动强度 (%)"], y=st_df["基线 TC F1"], mode="lines+markers", name="基线 TC", line=dict(color="#EA580C", width=1.8, dash="dash"), marker=dict(size=6, symbol="x")))
                        _style_fig(fig_st_d1, height=300)
                        fig_st_d1.update_xaxes(title_text="右足幅值衰减比例 (%)" if m_key == "attenuation" else "右足突发丢包率 (%)")
                        fig_st_d1.update_yaxes(title_text="F1-Score", range=[0.4, 1.06])
                        fig_st_d1.update_layout(
                            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="center", x=0.5),
                            margin=dict(l=48, r=16, t=18, b=76),
                        )
                        st.plotly_chart(fig_st_d1, width="stretch", config=PLOT_CFG, key="alg_d1_stress")

            with st_r:
                _sub("6 试次全量事件检测摘要（按试次均值，±100 ms）")
                trial_sum = (
                    ev_bm["detail_df"]
                    .groupby("试次", sort=False)
                    .agg(
                        基线F1=("基线 F1", "mean"),
                        优化F1=("优化 F1", "mean"),
                        基线MAE=("基线 MAE (ms)", "mean"),
                        优化MAE=("优化 MAE (ms)", "mean"),
                    )
                    .round({"基线F1": 3, "优化F1": 3, "基线MAE": 1, "优化MAE": 1})
                    .reset_index()
                    .rename(columns={"基线F1": "基线 F1", "优化F1": "优化 F1", "基线MAE": "基线 MAE (ms)", "优化MAE": "优化 MAE (ms)"})
                )
                st.dataframe(
                    trial_sum,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "基线 F1": _prog("%.3f"),
                        "优化 F1": _prog("%.3f"),
                        "基线 MAE (ms)": st.column_config.NumberColumn(format="%.1f"),
                        "优化 MAE (ms)": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
                with st.expander("展开 24 组逐足 × 逐事件完整明细表", expanded=False):
                    st.dataframe(
                        ev_bm["detail_df"],
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "基线 F1": _prog("%.3f"),
                            "优化 F1": _prog("%.3f"),
                            "ΔF1": st.column_config.NumberColumn(format="%+.3f"),
                            "基线 MAE (ms)": st.column_config.NumberColumn(format="%.1f"),
                            "优化 MAE (ms)": st.column_config.NumberColumn(format="%.1f"),
                            "ΔMAE (ms)": st.column_config.NumberColumn(format="%+.1f"),
                        },
                    )
        else:
            _card_head("方向一：步态事件检测对比", "当前模式未包含内置参考事件与原始样例。")

    _gap(0.65)

    # ---------- 方向二：节律异常检测对比 ----------
    with _card("alg_d2"):
        if not df_steps.empty and "pdrkf_is_anomaly" in df_steps.columns:
            sc_d2 = df_steps[df_steps["bout"] != "转身段"].merge(
                df_master[["trial_id", "cohort", "step_si_pct"]], on="trial_id", how="left"
            )
            hi_cva = sc_d2[(sc_d2["cohort"] == "CVA") & (sc_d2["step_si_pct"] > 20)]
            hs_d2 = sc_d2[sc_d2["cohort"] == "HS"]
            syn_df = _cached_pdrkf_synthetic(mad_slider)

            old_cva_r = float(hi_cva["is_step_anomaly"].mean() * 100) if not hi_cva.empty else np.nan
            new_cva_r = float(hi_cva["pdrkf_is_anomaly"].mean() * 100) if not hi_cva.empty else np.nan
            old_hs_r = float(hs_d2["is_step_anomaly"].mean() * 100) if not hs_d2.empty else np.nan
            new_hs_r = float(hs_d2["pdrkf_is_anomaly"].mean() * 100) if not hs_d2.empty else np.nan

            _card_head(
                "方向二：节律异常检测对比（基线单峰 MAD vs 相位解耦鲁棒卡尔曼 PD-RKF + CUSUM）",
                "联合估计动态基线 μ_k 与左右偏置 δ_k，引入丢包异方差降权与双边 CUSUM 片段检测（N = 47,864 步）",
                f"{new_cva_r:.1f}% vs {old_cva_r:.1f}%" if pd.notna(new_cva_r) else None,
                "重度脑卒中 (SI>20%) 检出率",
            )

            k_d1, k_d2, k_d3, k_d4 = st.columns(4)
            k_d1.metric("重度脑卒中检出率", f"{new_cva_r:.2f}%" if pd.notna(new_cva_r) else "-", delta=f"基线 MAD {old_cva_r:.2f}%（破解掩蔽）" if pd.notna(old_cva_r) else None, delta_color="off")
            k_d2.metric("健康对照异常率", f"{new_hs_r:.2f}%" if pd.notna(new_hs_r) else "-", delta=f"基线 MAD {old_hs_r:.2f}%（降低噪点）" if pd.notna(old_hs_r) else None, delta_color="off")
            if not syn_df.empty:
                k_d3.metric("偏瘫双峰+冻结 F1", str(syn_df.iloc[0]["PD-RKF + CUSUM"]), delta=f"基线 MAD {syn_df.iloc[0]['基线单峰 MAD']}", delta_color="off")
                k_d4.metric("丢包抗干扰 F1", str(syn_df.iloc[3]["PD-RKF + CUSUM"]), delta=f"基线 MAD {syn_df.iloc[3]['基线单峰 MAD']}", delta_color="off")

            _gap(0.35)
            c2_l, c2_r = st.columns([1.2, 1.0], gap="medium")
            with c2_l:
                coh_rows = []
                for coh in cohort_order:
                    sub = sc_d2[sc_d2["cohort"] == coh]
                    coh_rows.append({"队列": coh, "基线单峰 MAD": sub["is_step_anomaly"].mean() * 100, "PD-RKF + CUSUM": sub["pdrkf_is_anomaly"].mean() * 100})
                if not hi_cva.empty:
                    coh_rows.append({"队列": "CVA(SI>20%)", "基线单峰 MAD": old_cva_r, "PD-RKF + CUSUM": new_cva_r})
                coh_cmp = pd.DataFrame(coh_rows).melt(id_vars="队列", var_name="算法", value_name="异常步占比 (%)")
                fig_d2_coh = px.bar(
                    coh_cmp,
                    x="队列",
                    y="异常步占比 (%)",
                    color="算法",
                    barmode="group",
                    text_auto=".1f",
                    color_discrete_sequence=["#CBD5E1", "#0F52BA"],
                )
                fig_d2_coh.update_traces(textposition="outside", textfont=dict(size=10.5, color="#334155"), cliponaxis=False)
                _style_fig(fig_d2_coh, height=340, title="全库各队列异常步占比（重度 CVA 破解双峰掩蔽）")
                fig_d2_coh.update_xaxes(title_text="")
                fig_d2_coh.update_yaxes(range=[0, float(coh_cmp["异常步占比 (%)"].max()) * 1.25])
                st.plotly_chart(fig_d2_coh, width="stretch", config=PLOT_CFG, key="alg_d2_coh")

            with c2_r:
                _sub("4 场景可控仿真真值基准测试（120 次/场景）")
                if not syn_df.empty:
                    syn_disp = syn_df[["测试场景", "评价指标", "基线单峰 MAD", "PD-RKF + CUSUM"]].rename(
                        columns={"基线单峰 MAD": "基线 MAD", "PD-RKF + CUSUM": "优化 PD-RKF"}
                    )
                    st.dataframe(syn_disp, width="stretch", hide_index=True)
                    f1_syn = syn_df[syn_df["评价指标"].str.contains("F1")].copy()
                    f1_m = f1_syn.melt(id_vars="测试场景", value_vars=["基线数值", "优化数值"], var_name="算法", value_name="F1")
                    f1_m["算法"] = f1_m["算法"].replace({"基线数值": "基线 MAD", "优化数值": "优化 PD-RKF"})
                    short_sc = {
                        "偏瘫双峰 (SI=30%) + 单步冻结": "偏瘫双峰 + 冻结",
                        "连续 5 步亚阈值失稳片段 (+14%)": "持续失稳片段",
                        "伴随丢包时间戳抖动 + 真实突变": "丢包抗干扰",
                    }
                    f1_m["简称"] = f1_m["测试场景"].map(lambda x: short_sc.get(x, x))
                    fig_syn = px.bar(
                        f1_m,
                        x="简称",
                        y="F1",
                        color="算法",
                        barmode="group",
                        text_auto=".2f",
                        color_discrete_sequence=["#CBD5E1", "#0D9488"],
                        range_y=[0, 1.15],
                    )
                    fig_syn.update_traces(textposition="outside", textfont=dict(size=10.5, color="#334155"), cliponaxis=False)
                    _style_fig(fig_syn, height=205)
                    fig_syn.update_xaxes(title_text="")
                    st.plotly_chart(fig_syn, width="stretch", config=PLOT_CFG, key="alg_d2_syn")

            _gap(0.35)
            demo_opts = [t for t in ("CVA_1_1", "PD_23_3", "KOA_17_4", "HS_1_1") if t in set(df_steps["trial_id"])]
            sel_d2_tid = st.segmented_control(
                "单试次解耦诊断与 Poincaré 相空间",
                demo_opts,
                default=demo_opts[0] if demo_opts else None,
                required=True,
                format_func=lambda x: SAMPLE_LABELS.get(x, x),
                key="alg_d2_tid",
            ) or (demo_opts[0] if demo_opts else str(df_steps["trial_id"].iloc[0]))

            ts_d2 = df_steps[df_steps["trial_id"] == sel_d2_tid].sort_values("start_s")
            ts_str = ts_d2[ts_d2["bout"] != "转身段"]
            t_info_d2 = df_master[df_master["trial_id"] == sel_d2_tid].iloc[0]

            d2_bl, d2_br = st.columns([1.4, 1.0], gap="medium")
            with d2_bl:
                fig_trk = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    row_heights=[0.64, 0.36],
                    vertical_spacing=0.09,
                    subplot_titles=(f"{sel_d2_tid} · 相位解耦动态基线与异常对比", "逐周期动态 Step SI 演化轨迹 (%)"),
                )
                fig_trk.add_trace(
                    go.Scatter(x=ts_d2["mid_s"], y=ts_d2["step_time_s"], mode="lines+markers", name="实测步时", line=dict(color="#94A3B8", width=1.4), marker=dict(size=5.5, color="#64748B")),
                    row=1, col=1,
                )
                fig_trk.add_trace(
                    go.Scatter(x=ts_str["mid_s"], y=ts_str["pdrkf_pred_s"], mode="lines", name="PD-RKF 相位预测", line=dict(color="#0F52BA", width=2.0)),
                    row=1, col=1,
                )
                # Baseline MAD alerts vs PD-RKF alerts
                old_pts = ts_str[ts_str["is_step_anomaly"]]
                new_pts = ts_str[ts_str["pdrkf_point_abn"]]
                new_seg = ts_str[ts_str["pdrkf_seg_abn"] & ~ts_str["pdrkf_point_abn"]]
                if not old_pts.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=old_pts["mid_s"], y=old_pts["step_time_s"], mode="markers", name="基线 MAD 报警", marker=dict(symbol="x", size=10, color="#EA580C", line=dict(width=2))),
                        row=1, col=1,
                    )
                if not new_pts.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=new_pts["mid_s"], y=new_pts["step_time_s"], mode="markers", name="PD-RKF 单步突变", marker=dict(symbol="diamond", size=10, color="#E11D48", line=dict(width=1.2, color="#FFFFFF"))),
                        row=1, col=1,
                    )
                if not new_seg.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=new_seg["mid_s"], y=new_seg["step_time_s"], mode="markers", name="CUSUM 持续失稳", marker=dict(symbol="square", size=9, color="#7C3AED", line=dict(width=1.2, color="#FFFFFF"))),
                        row=1, col=1,
                    )
                fig_trk.add_trace(
                    go.Scatter(
                        x=ts_str["mid_s"],
                        y=ts_str["pdrkf_dyn_si_pct"],
                        mode="lines+markers",
                        name="动态 Step SI",
                        line=dict(color="#0D9488", width=2.1),
                        marker=dict(size=4.5, color="#0D9488"),
                        fill="tozeroy",
                        fillcolor="rgba(13, 148, 136, 0.08)",
                        showlegend=False,
                    ),
                    row=2, col=1,
                )
                _style_fig(fig_trk, height=420)
                fig_trk.update_layout(
                    legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0),
                    margin=dict(l=48, r=16, t=68, b=42),
                )
                fig_trk.update_yaxes(title_text="步时 (s)", row=1, col=1)
                fig_trk.update_yaxes(title_text="动态 SI (%)", row=2, col=1)
                fig_trk.update_xaxes(title_text="时间 (s)", row=2, col=1)
                for ann in fig_trk.layout.annotations:
                    ann.font = dict(size=12.5, color="#1E293B")
                st.plotly_chart(fig_trk, width="stretch", config=PLOT_CFG, key="alg_d2_track")

            with d2_br:
                rv = ts_str["pdrkf_resid_s"].dropna().to_numpy(dtype=float) * 1000.0
                ab_f = ts_str.loc[ts_str["pdrkf_resid_s"].notna(), "pdrkf_is_anomaly"].to_numpy(dtype=bool)
                fig_pc = go.Figure()
                if rv.size >= 4:
                    rx, ry = rv[:-1], rv[1:]
                    ab_pair = ab_f[:-1] | ab_f[1:]
                    sd1 = float(t_info_d2.get("poincare_sd1_ms", np.nan))
                    sd2 = float(t_info_d2.get("poincare_sd2_ms", np.nan))
                    # 95% confidence ellipse rotated 45 deg
                    if np.isfinite(sd1) and np.isfinite(sd2) and sd1 > 0 and sd2 > 0:
                        th = np.linspace(0, 2 * np.pi, 100)
                        u_e = 1.96 * sd2 * np.cos(th)
                        v_e = 1.96 * sd1 * np.sin(th)
                        ex = (u_e - v_e) / np.sqrt(2.0)
                        ey = (u_e + v_e) / np.sqrt(2.0)
                        fig_pc.add_trace(
                            go.Scatter(x=ex, y=ey, mode="lines", name="95% 稳态吸引子", line=dict(color="#94A3B8", dash="dash", width=1.4), fill="toself", fillcolor="rgba(15, 82, 186, 0.05)")
                        )
                    fig_pc.add_trace(
                        go.Scatter(x=rx[~ab_pair], y=ry[~ab_pair], mode="markers", name="稳态步", marker=dict(size=7.5, color="#0F52BA", opacity=0.78))
                    )
                    if ab_pair.any():
                        fig_pc.add_trace(
                            go.Scatter(x=rx[ab_pair], y=ry[ab_pair], mode="markers", name="异常离群步", marker=dict(size=10, symbol="diamond", color="#E11D48", line=dict(width=1.2, color="#FFFFFF")))
                        )
                    pc_title = f"Poincaré 解耦残差相图（SD1={sd1:.1f} · SD2={sd2:.1f} ms）" if np.isfinite(sd1) else "Poincaré 解耦残差相图"
                else:
                    pc_title = "Poincaré 解耦残差相图"
                _style_fig(fig_pc, height=400, title=pc_title)
                fig_pc.update_xaxes(title_text="当前步残差 eₖ (ms)", zeroline=True, zerolinecolor="#CBD5E1")
                fig_pc.update_yaxes(title_text="下一步残差 eₖ₊₁ (ms)", zeroline=True, zerolinecolor="#CBD5E1")
                st.plotly_chart(fig_pc, width="stretch", config=PLOT_CFG, key="alg_d2_poincare")
        else:
            _card_head("方向二：节律异常检测对比", "当前数据缺少逐周期步态序列。")


# ==============================================================================
# TAB 1: 信号回看与数据审计
# ==============================================================================
with tab1:
    with _card("t1_wave"):
        _card_head("多通道 IMU 波形回看")

        live_df = pd.DataFrame()
        live_name = ""
        live_tid = None

        t1_alg = st.segmented_control(
            "事件检测算法",
            ["耦合 Viterbi (优化)", "单轴寻峰 (基线)"],
            default="耦合 Viterbi (优化)",
            required=True,
            key="t1_alg_mode",
        ) or "耦合 Viterbi (优化)"
        det_mode_t1 = "coupled" if "Viterbi" in t1_alg else "baseline"

        if file_raw_upload is not None:
            live_df = read_tabular_flexible(file_raw_upload)
            live_name = getattr(file_raw_upload, "name", "uploaded.csv")
            for suf in ("_processed_data.txt", "_raw_data_LF.txt", "_raw_data_RF.txt", "_raw_data_LB.txt", "_raw_data_HE.txt"):
                if live_name.endswith(suf):
                    live_tid = live_name.removesuffix(suf)
                    break
        elif sample_trials:
            pref_order = ["HS_1_1", "PD_23_3", "CVA_1_1", "KOA_17_4", "HS_28_2", "RIL_12_1"]
            tids = [t for t in pref_order if t in sample_trials] + sorted(t for t in sample_trials if t not in pref_order)
            sel_s = st.segmented_control(
                "典型试次",
                tids,
                default=tids[0],
                required=True,
                format_func=lambda x: SAMPLE_LABELS.get(x, x),
                key="t1_trial",
            ) or tids[0]
            sfiles = sample_trials[sel_s]
            layers = [k for k in ("processed", "raw_LF", "raw_RF", "raw_LB", "raw_HE", "csv") if k in sfiles]
            layer_labels = {"processed": "标准化对齐", "raw_LF": "左足原始"}
            sel_layer = st.segmented_control(
                "信号层级",
                layers,
                default=layers[0],
                required=True,
                format_func=lambda x: layer_labels.get(x, x),
                key=f"t1_layer_{sel_s}",
            ) or layers[0]
            live_df = _cached_read_signal(str(sfiles[sel_layer]))
            live_name = sfiles[sel_layer].name
            live_tid = sel_s

        if not live_df.empty:
            _render_interactive_waveform(live_df, live_name, live_tid, df_ref_events, df_events, key_prefix="t1", detector_mode=det_mode_t1)

    audit_sum = reports.get("audit", {}).get("summary", {})
    empty_proc = reports.get("empty", {}).get("processed_summary", {})
    unit_rep = reports.get("unit", {})
    zero_rep = reports.get("zero", {})

    if audit_sum:
        _gap(0.6)
        with _card("t1_audit"):
            _card_head("全数据集审计概览")
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.metric("文件总数", f"{audit_sum.get('file_count', 9492):,}")
            a2.metric("采样率", "100 Hz")
            a3.metric("物理量单位", "m/s² · rad/s")
            a4.metric("raw 静立偏置", f"{unit_rep.get('abnormal_count', 106)} / 5424")
            a5.metric("全零 / 尾部空值", f"{len(zero_rep.get('hits', []))} / {empty_proc.get('files_with_bad_rows', 419)}")

            c_exp1, c_exp2 = st.columns(2)
            with c_exp1:
                with st.expander("坐标系与时间对齐说明", expanded=False):
                    frame_tbl = pd.DataFrame(
                        [
                            {"数据层": "raw", "时间基准": "去回绕 PacketCounter", "坐标系": "设备原始坐标系", "用途": "单位检查、丢包与全零检测"},
                            {"数据层": "processed", "时间基准": "100 Hz 规则网格", "坐标系": "标准化坐标系", "用途": "步态事件、转身偏航与对称性"},
                        ]
                    )
                    st.dataframe(frame_tbl, width="stretch", hide_index=True)
            with c_exp2:
                ex_figs = bundle.get("example_figures", [])
                if ex_figs:
                    with st.expander("多通道静态总览图库", expanded=False):
                        sel_fig_title = st.selectbox("选择示例图", [f["title"] for f in ex_figs])
                        chosen_fig = next(f for f in ex_figs if f["title"] == sel_fig_title)
                        st.image(chosen_fig["path"], width="stretch")


# ==============================================================================
# TAB 2: 步态节律与异常片段
# ==============================================================================
def _clear_quick_pick() -> None:
    st.session_state["t2_quick"] = None


def _apply_quick_pick() -> None:
    val = st.session_state.get("t2_quick")
    if val:
        st.session_state["selected_trial_id"] = val


with tab2:
    if df_steps.empty:
        sel_subject = str(df_master["subject_id"].iloc[0])
        t2_engine = "PD-RKF + CUSUM (优化)"
    else:
        with _card("t2_rhythm"):
            _card_head("单次试次逐周期节律分析")

            all_tids = set(df_master["trial_id"])
            quick_opts = [t for t in ("CVA_1_1", "PD_23_3", "KOA_17_4", "HS_1_1") if t in all_tids]
            qc1, qc2 = st.columns([2.2, 1.2], vertical_alignment="bottom")
            with qc1:
                if quick_opts:
                    st.segmented_control(
                        "典型试次快速定位",
                        quick_opts,
                        format_func=lambda x: SAMPLE_LABELS.get(x, x),
                        key="t2_quick",
                        on_change=_apply_quick_pick,
                    )
            with qc2:
                t2_engine = st.segmented_control(
                    "异常检测引擎",
                    ["PD-RKF + CUSUM (优化)", "单峰 MAD (基线)"],
                    default="PD-RKF + CUSUM (优化)",
                    required=True,
                    key="t2_engine",
                ) or "PD-RKF + CUSUM (优化)"
            use_pdrkf = ("PD-RKF" in t2_engine) and ("pdrkf_is_anomaly" in df_steps.columns)

            cohorts_avail = sorted(df_master["cohort"].dropna().astype(str).unique().tolist())
            default_tid = st.session_state.get("selected_trial_id", "CVA_1_1" if "CVA_1_1" in all_tids else str(df_master["trial_id"].iloc[0]))
            if default_tid not in all_tids:
                default_tid = str(df_master["trial_id"].iloc[0])
            default_row = df_master[df_master["trial_id"] == default_tid].iloc[0]

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                sel_cohort = st.selectbox(
                    "临床队列",
                    cohorts_avail,
                    index=cohorts_avail.index(str(default_row["cohort"])) if str(default_row["cohort"]) in cohorts_avail else 0,
                    format_func=lambda c: COHORT_LABELS.get(c, c),
                    on_change=_clear_quick_pick,
                )
            sub_options = sorted(df_master[df_master["cohort"] == sel_cohort]["subject_id"].unique().tolist())
            with sc2:
                sel_subject = st.selectbox(
                    "受试者",
                    sub_options,
                    index=sub_options.index(str(default_row["subject_id"])) if str(default_row["subject_id"]) in sub_options else 0,
                    on_change=_clear_quick_pick,
                )
            trial_options = sorted(df_master[df_master["subject_id"] == sel_subject]["trial_id"].unique().tolist())
            with sc3:
                sel_trial = st.selectbox(
                    "试次",
                    trial_options,
                    index=trial_options.index(default_tid) if default_tid in trial_options else 0,
                    on_change=_clear_quick_pick,
                )
            st.session_state["selected_trial_id"] = sel_trial

            t_info = df_master[df_master["trial_id"] == sel_trial].iloc[0]
            t_steps = df_steps[df_steps["trial_id"] == sel_trial].sort_values("start_s")
            t_qlabels = df_qlabels[df_qlabels["trial_id"] == sel_trial] if not df_qlabels.empty else pd.DataFrame()

            tm1, tm2, tm3, tm4, tm5 = st.columns(5)
            tm1.metric("队列", str(t_info.get("cohort", "-")))
            tm2.metric("平均步频", f"{t_info.get('cadence_spm', np.nan):.1f} 步/分" if pd.notna(t_info.get("cadence_spm")) else "-")
            tm3.metric("步时变异 CV", f"{t_info.get('step_time_cv_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_time_cv_pct")) else "-")
            tm4.metric("步时对称 Step SI", f"{t_info.get('step_si_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_si_pct")) else "-")
            if use_pdrkf and pd.notna(t_info.get("poincare_sd1_ms")):
                tm5.metric("Poincaré SD1", f"{t_info.get('poincare_sd1_ms'):.1f} ms")
            else:
                tm5.metric("转身用时", f"{t_info.get('uturn_duration_s', np.nan):.2f} s" if pd.notna(t_info.get("uturn_duration_s")) else "-")

            if not t_steps.empty:
                sub2_title = "逐周期动态 Step SI (%)" if use_pdrkf else "瞬时步频 (步/分)"
                top_title = f"{sel_trial} · {'PD-RKF 相位解耦与 CUSUM 片段' if use_pdrkf else '单峰 MAD 逐周期步时'}（阈值 = {mad_slider:.1f}×）"
                fig_step = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    row_heights=[0.64, 0.36],
                    vertical_spacing=0.08,
                    subplot_titles=(top_title, sub2_title),
                )

                abn_col = "pdrkf_is_anomaly" if use_pdrkf else "is_step_anomaly"
                ctx_col = "pdrkf_context" if use_pdrkf else "anomaly_context"
                score_col = "pdrkf_z" if use_pdrkf else "mad_z"

                fig_step.add_trace(
                    go.Scatter(
                        x=t_steps["mid_s"],
                        y=t_steps["step_time_s"],
                        mode="lines+markers",
                        name="实测步时",
                        line=dict(color="#1D4ED8" if not use_pdrkf else "#64748B", width=2.0 if not use_pdrkf else 1.6),
                        marker=dict(size=6, color="#1D4ED8" if not use_pdrkf else "#475569"),
                        customdata=np.stack([t_steps["pair"], t_steps["bout"], t_steps[score_col], t_steps[ctx_col]], axis=-1),
                        hovertemplate="t=%{x:.2f}s · 步时 %{y:.3f}s (%{customdata[0]})<br>阶段: %{customdata[1]} · 得分 %{customdata[2]} · %{customdata[3]}<extra></extra>",
                    ),
                    row=1, col=1,
                )

                if use_pdrkf:
                    t_str = t_steps[t_steps["bout"] != "转身段"]
                    fig_step.add_trace(
                        go.Scatter(
                            x=t_str["mid_s"],
                            y=t_str["pdrkf_pred_s"],
                            mode="lines",
                            name="PD-RKF 相位预测",
                            line=dict(color="#0F52BA", width=2.2),
                        ),
                        row=1, col=1,
                    )
                    # Highlight sustained CUSUM instability segments
                    seg_rows = t_str[t_str["pdrkf_seg_abn"]]
                    if not seg_rows.empty:
                        for _, srow in seg_rows.iterrows():
                            fig_step.add_vrect(
                                x0=float(srow["start_s"]),
                                x1=float(srow["end_s"]),
                                fillcolor="rgba(124, 58, 237, 0.13)",
                                line_width=0,
                                row=1, col=1,
                            )
                else:
                    med_val = float(t_steps["trial_step_median_s"].iloc[0])
                    eff_scale = max(float(t_steps["trial_step_mad_s"].iloc[0]), 0.03)
                    upper_thr = med_val + mad_slider * eff_scale
                    lower_thr = max(0.0, med_val - mad_slider * eff_scale)
                    fig_step.add_hrect(y0=lower_thr, y1=upper_thr, fillcolor="rgba(29, 78, 216, 0.05)", line_width=0, row=1, col=1)
                    fig_step.add_hline(y=med_val, line_dash="dash", line_color="#94A3B8", opacity=0.8, row=1, col=1)
                    fig_step.add_hline(y=upper_thr, line_dash="dot", line_color="#E11D48", opacity=0.5, row=1, col=1)
                    fig_step.add_hline(y=lower_thr, line_dash="dot", line_color="#E11D48", opacity=0.5, row=1, col=1)

                abn_steps = t_steps[t_steps[abn_col]]
                ctx_palette = {
                    "稳态直行节律突变": "#E11D48",
                    "稳态持续失稳片段": "#7C3AED",
                    "转身边界附近": "#D97706",
                    "起止加减速步": "#0284C7",
                    "伴随丢包区间": "#9333EA",
                    "转身边界 + 伴随丢包": "#BE123C",
                }
                for ctx_name, grp in abn_steps.groupby(ctx_col):
                    fig_step.add_trace(
                        go.Scatter(
                            x=grp["mid_s"],
                            y=grp["step_time_s"],
                            mode="markers",
                            name=ctx_name,
                            marker=dict(size=10.5, color=ctx_palette.get(ctx_name, "#E11D48"), symbol="diamond", line=dict(width=1.4, color="#FFFFFF")),
                        ),
                        row=1, col=1,
                    )

                if use_pdrkf:
                    t_str = t_steps[t_steps["bout"] != "转身段"]
                    fig_step.add_trace(
                        go.Scatter(
                            x=t_str["mid_s"],
                            y=t_str["pdrkf_dyn_si_pct"],
                            mode="lines+markers",
                            line=dict(color="#0D9488", width=2.0),
                            marker=dict(size=5, color="#0D9488"),
                            fill="tozeroy",
                            fillcolor="rgba(13, 148, 136, 0.07)",
                            showlegend=False,
                        ),
                        row=2, col=1,
                    )
                else:
                    fig_step.add_trace(
                        go.Scatter(
                            x=t_steps["mid_s"],
                            y=t_steps["inst_cadence_spm"],
                            mode="lines+markers",
                            line=dict(color="#0D9488", width=1.9, shape="spline", smoothing=0.4),
                            marker=dict(size=5, color="#0D9488"),
                            fill="tozeroy",
                            fillcolor="rgba(13, 148, 136, 0.06)",
                            showlegend=False,
                        ),
                        row=2, col=1,
                    )

                if not t_qlabels.empty:
                    for etype, rgba in (("uturn", "rgba(217, 119, 6, 0.16)"), ("stationary", "rgba(148, 163, 184, 0.14)")):
                        for _, qrow in t_qlabels[t_qlabels["event_type"] == etype].iterrows():
                            for r_i in (1, 2):
                                fig_step.add_vrect(
                                    x0=float(qrow["start_time_s"]),
                                    x1=float(qrow["end_time_s"]),
                                    fillcolor=rgba,
                                    line_width=0,
                                    row=r_i, col=1,
                                )

                _style_fig(fig_step, height=500)
                fig_step.update_layout(
                    legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0),
                    margin=dict(l=48, r=20, t=72, b=44),
                )
                if not use_pdrkf:
                    cad_vals = pd.to_numeric(t_steps["inst_cadence_spm"], errors="coerce").dropna()
                    if not cad_vals.empty:
                        fig_step.update_yaxes(range=[max(0.0, float(cad_vals.min()) * 0.85), float(cad_vals.max()) * 1.08], row=2, col=1)
                fig_step.update_yaxes(title_text="步时 (s)", row=1, col=1)
                fig_step.update_yaxes(title_text="动态 SI (%)" if use_pdrkf else "步频 (步/分)", row=2, col=1)
                fig_step.update_xaxes(title_text="时间 (s)", row=2, col=1)
                for ann in fig_step.layout.annotations:
                    ann.font = dict(size=13, color="#1E293B")
                st.plotly_chart(fig_step, width="stretch", config=PLOT_CFG, key="t2_step_chart")

                if not abn_steps.empty:
                    if use_pdrkf:
                        show_cols = ["step_idx", "start_s", "end_s", "pair", "bout", "step_time_s", "pdrkf_pred_s", "pdrkf_z", "pdrkf_anomaly_type", "pdrkf_context"]
                        rename_m = {
                            "step_idx": "步序号", "start_s": "起始 (s)", "end_s": "结束 (s)", "pair": "交替", "bout": "阶段",
                            "step_time_s": "步时 (s)", "pdrkf_pred_s": "预测基线 (s)", "pdrkf_z": "标准化新息 Z",
                            "pdrkf_anomaly_type": "异常形态", "pdrkf_context": "异常归因",
                        }
                    else:
                        show_cols = ["step_idx", "start_s", "end_s", "pair", "bout", "step_time_s", "trial_step_median_s", "mad_z", "anomaly_context"]
                        rename_m = {
                            "step_idx": "步序号", "start_s": "起始 (s)", "end_s": "结束 (s)", "pair": "交替", "bout": "阶段",
                            "step_time_s": "步时 (s)", "trial_step_median_s": "中位数 (s)", "mad_z": "MAD 倍数", "anomaly_context": "异常归因",
                        }
                    with st.expander(f"异常步明细（{len(abn_steps)} 步）", expanded=False):
                        st.dataframe(abn_steps[show_cols].rename(columns=rename_m), width="stretch", hide_index=True)

                if sel_trial in sample_trials and "processed" in sample_trials[sel_trial]:
                    with st.expander(f"展开 {sel_trial} 原始多通道波形", expanded=False):
                        sig_df = _cached_read_signal(str(sample_trials[sel_trial]["processed"]))
                        _render_interactive_waveform(sig_df, sample_trials[sel_trial]["processed"].name, sel_trial, df_ref_events, df_events, key_prefix="t2", detector_mode="coupled")

    _gap(0.6)
    c_t1, c_t2 = st.columns([1.25, 1.0], gap="medium")
    with c_t1:
        with _card("t2_trend"):
            _card_head(f"受试者 {sel_subject} 跨试次步时")
            sub_df = df_master[df_master["subject_id"] == sel_subject].sort_values("trial_id")
            target_col = bundle.get("target_col") or "step_time_mean_s"
            if target_col in sub_df.columns:
                fig_sub = go.Figure()
                fig_sub.add_trace(
                    go.Scatter(
                        x=sub_df["trial_id"],
                        y=sub_df[target_col],
                        mode="lines+markers",
                        name="试次均值",
                        line=dict(color="#1D4ED8", width=2.2),
                        marker=dict(size=8, color="#1D4ED8", line=dict(width=1.5, color="#FFFFFF")),
                    )
                )
                abn_tr = sub_df[sub_df["is_trial_anomaly"]]
                if not abn_tr.empty:
                    fig_sub.add_trace(go.Scatter(x=abn_tr["trial_id"], y=abn_tr[target_col], mode="markers", name="异常试次", marker=dict(color="#E11D48", size=12, symbol="x")))
                _style_fig(fig_sub, height=320)
                fig_sub.update_xaxes(title_text="Trial ID")
                fig_sub.update_yaxes(title_text="平均步时 (s)")
                st.plotly_chart(fig_sub, width="stretch", config=PLOT_CFG, key="t2_sub_chart")

    with c_t2:
        with _card("t2_ctx"):
            use_pdrkf_ctx = ("PD-RKF" in t2_engine) and ("pdrkf_is_anomaly" in df_steps.columns)
            col_ab = "pdrkf_is_anomaly" if use_pdrkf_ctx else "is_step_anomaly"
            col_cx = "pdrkf_context" if use_pdrkf_ctx else "anomaly_context"
            abn_all = df_steps[df_steps[col_ab]] if not df_steps.empty else pd.DataFrame()
            _card_head("全量异常步归因", f"阈值 = {mad_slider:.1f}×", f"{len(abn_all):,}", "异常步总数")
            if not abn_all.empty:
                ctx_counts = abn_all[col_cx].value_counts().reset_index()
                ctx_counts.columns = ["异常归因", "步数"]
                fig_ctx = px.bar(
                    ctx_counts.iloc[::-1],
                    x="步数",
                    y="异常归因",
                    orientation="h",
                    color="异常归因",
                    text="步数",
                    color_discrete_map={
                        "稳态直行节律突变": "#E11D48",
                        "稳态持续失稳片段": "#7C3AED",
                        "起止加减速步": "#0284C7",
                        "伴随丢包区间": "#9333EA",
                        "转身边界附近": "#D97706",
                        "转身边界 + 伴随丢包": "#BE123C",
                    },
                )
                fig_ctx.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False, textfont=dict(size=12.5, color="#1E293B"))
                _style_fig(fig_ctx, height=320, show_legend=False)
                fig_ctx.update_yaxes(title_text="", tickfont=dict(size=12.5, color="#1E293B"))
                fig_ctx.update_xaxes(showgrid=True, gridcolor="#EEF2F6")
                fig_ctx.update_layout(margin=dict(l=8, r=48, t=12, b=38))
                st.plotly_chart(fig_ctx, width="stretch", config=PLOT_CFG, key="t2_ctx_chart")


# ==============================================================================
# TAB 3: 步态参数与双脚对称性
# ==============================================================================
with tab3:
    with _card("t3_params"):
        _card_head("临床队列步态时空参数")
        metric_cols = [
            c
            for c in ("cadence_spm", "step_time_mean_s", "step_time_cv_pct", "stride_time_mean_s", "stride_time_cv_pct", "step_si_pct", "stride_si_pct")
            if c in df_master.columns
        ]
        pc1, _pc2 = st.columns([1.0, 2.2])
        with pc1:
            sel_metric_col = st.selectbox("选择指标", metric_cols, format_func=lambda c: FEATURE_LABELS.get(c, c))

        plot_m = df_master.copy()
        plot_m["分组"] = plot_m["group"].map(GROUP_ZH).fillna("其他")
        fig_box = px.box(
            plot_m,
            x="cohort",
            y=sel_metric_col,
            color="分组",
            category_orders={"cohort": cohort_order},
            color_discrete_map=GROUP_ZH_COLORS,
            points="outliers",
            labels={"cohort": "临床队列", sel_metric_col: FEATURE_LABELS.get(sel_metric_col, sel_metric_col)},
        )
        fig_box.update_traces(marker=dict(size=4, opacity=0.6), line=dict(width=1.6))
        _style_fig(fig_box, height=390)
        st.plotly_chart(fig_box, width="stretch", config=PLOT_CFG, key="t3_box_chart")

        agg_cols = [c for c in ("cadence_spm", "step_time_mean_s", "step_time_cv_pct", "stride_time_mean_s", "stride_time_cv_pct", "step_si_pct", "stride_si_pct", "alternation_pct") if c in df_master.columns]
        coh_summary = (
            df_master.groupby("cohort")
            .agg(受试者=("subject_id", "nunique"), 试次=("trial_id", "count"), **{c: (c, "mean") for c in agg_cols})
            .reindex(cohort_order)
            .reset_index()
            .round(2)
            .rename(columns={"cohort": "队列", **FEATURE_LABELS})
        )
        with st.expander("队列均值汇总表", expanded=False):
            st.dataframe(coh_summary, width="stretch", hide_index=True)

    if {"step_si_pct", "stride_si_pct"}.issubset(df_master.columns):
        _gap(0.6)
        with _card("t3_si"):
            cva_si = float(df_master[df_master["cohort"] == "CVA"]["step_si_pct"].mean()) if "CVA" in set(df_master["cohort"]) else np.nan
            hs_si = float(df_master[df_master["cohort"] == "HS"]["step_si_pct"].mean()) if "HS" in set(df_master["cohort"]) else np.nan
            _card_head(
                "左右时间对称性：Step SI vs Stride SI",
                stat=f"{cva_si:.1f}% vs {hs_si:.1f}%",
                stat_label="脑卒中 vs 健康对照 Step SI",
            )
            s_left, s_right = st.columns([1.45, 1.0], gap="medium")
            with s_left:
                si_comp = (
                    df_master.groupby("cohort")[["step_si_pct", "stride_si_pct"]]
                    .mean()
                    .reindex(cohort_order)
                    .reset_index()
                    .melt(id_vars="cohort", var_name="指标", value_name="SI (%)")
                )
                si_comp["指标"] = si_comp["指标"].map({"step_si_pct": "Step SI (异侧步时)", "stride_si_pct": "Stride SI (同侧跨步)"})
                fig_si = px.bar(
                    si_comp,
                    x="cohort",
                    y="SI (%)",
                    color="指标",
                    barmode="group",
                    color_discrete_sequence=["#E11D48", "#93A8C9"],
                    labels={"cohort": "临床队列"},
                )
                fig_si.add_hline(y=10.0, line_dash="dash", line_color="#94A3B8")
                _style_fig(fig_si, height=345)
                st.plotly_chart(fig_si, width="stretch", config=PLOT_CFG, key="t3_si_chart")

            with s_right:
                r1, r2 = st.columns(2)
                r1.metric("健康对照 Step SI", f"{hs_si:.2f}%")
                r2.metric("脑卒中 CVA Step SI", f"{cva_si:.2f}%")
                if "clinical_deficit_side" in df_master.columns and "step_si_signed_pct" in df_master.columns:
                    def_sub = df_master[df_master["clinical_deficit_side"].isin(["left", "right"])]
                    if not def_sub.empty:
                        def_tbl = (
                            def_sub.groupby("clinical_deficit_side")[["step_si_pct", "step_si_signed_pct", "step_lr_mean_s", "step_rl_mean_s"]]
                            .mean()
                            .round(3)
                            .reset_index()
                            .rename(
                                columns={
                                    "clinical_deficit_side": "临床缺损侧",
                                    "step_si_pct": "Step SI (%)",
                                    "step_si_signed_pct": "有符号 SI (%)",
                                    "step_lr_mean_s": "L→R 步时 (s)",
                                    "step_rl_mean_s": "R→L 步时 (s)",
                                }
                            )
                        )
                        def_tbl["临床缺损侧"] = def_tbl["临床缺损侧"].map({"left": "左侧", "right": "右侧"}).fillna(def_tbl["临床缺损侧"])
                        _sub("按临床缺损侧拆分")
                        st.dataframe(def_tbl, width="stretch", hide_index=True)


# ==============================================================================
# TAB 4: 特殊片段分析
# ==============================================================================
with tab4:
    if df_qsum.empty or df_qlabels.empty:
        st.info("未检测到质量标记数据。")
    else:
        ev_cnts = df_qlabels["event_type"].value_counts().to_dict()
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("丢包区间", f"{ev_cnts.get('packet_loss', 0):,}", delta="缺失 0.70% · 多为单帧", delta_color="off")
        q2.metric("静止区间", f"{ev_cnts.get('stationary', 0):,}", delta=f"覆盖 {int((df_qsum['n_stationary_intervals'] > 0).sum()):,} 次试次", delta_color="off")
        q3.metric("转身区间", f"{ev_cnts.get('uturn', 0):,}", delta="全部 1,356 次试次", delta_color="off")
        q4.metric("尾部部分缺失", f"{ev_cnts.get('processed_partial', 0):,}", delta="0 事件落入尾部", delta_color="off")
        q5.metric("全零传感器", f"{ev_cnts.get('sensor_zero', 0):,}", delta="仅 RIL_12 头部 HE", delta_color="off")

        _gap(0.65)
        with _card("t4_seg"):
            st_miss, st_pl, st_turn, st_stat = st.tabs(["缺失异常", "丢包", "转身", "静止"])

            with st_miss:
                m1, m2 = st.columns(2, gap="medium")
                with m1:
                    _sub("全零断连传感器")
                    zero_rows = df_qlabels[df_qlabels["event_type"] == "sensor_zero"]
                    st.dataframe(
                        zero_rows[["trial_id", "cohort", "sensor", "start_sample", "end_sample", "duration_s"]].rename(
                            columns={"trial_id": "试次", "cohort": "队列", "sensor": "传感器", "start_sample": "起样本", "end_sample": "止样本", "duration_s": "时长 (s)"}
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                with m2:
                    _sub("尾部部分空列（Top 12）")
                    part_sub = df_qsum[df_qsum["processed_partial_rows"] > 0].sort_values("processed_partial_rows", ascending=False)
                    st.dataframe(
                        part_sub[["trial_id", "cohort", "device", "processed_partial_rows", "processed_rows"]].head(12).rename(
                            columns={"trial_id": "试次", "cohort": "队列", "device": "设备", "processed_partial_rows": "尾部空行数", "processed_rows": "总行数"}
                        ),
                        width="stretch",
                        hide_index=True,
                    )

            with st_pl:
                p1, p2 = st.columns([1.2, 1.0], gap="medium")
                with p1:
                    if not df_qcohort.empty:
                        fig_pl = px.bar(
                            df_qcohort,
                            x="cohort",
                            y="missing_samples",
                            color="device",
                            barmode="group",
                            color_discrete_sequence=["#1D4ED8", "#0D9488"],
                            labels={"cohort": "队列", "missing_samples": "缺失样本数", "device": "设备"},
                        )
                        _style_fig(fig_pl, height=350, title="各队列 × 设备丢包缺失样本数")
                        st.plotly_chart(fig_pl, width="stretch", config=PLOT_CFG, key="t4_pl_chart")
                with p2:
                    _sub("不同丢包等级下的步态指标")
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
                        .rename(columns={"packet_loss_level": "丢包等级", "步时CV均值": "步时 CV (%)", "Step_SI均值": "Step SI (%)", "异常步试次比": "含异常步试次 (%)"})
                    )
                    st.dataframe(
                        pl_impact,
                        width="stretch",
                        hide_index=True,
                        column_config={"含异常步试次 (%)": _prog("%.1f%%", 0.0, 100.0)},
                    )
                    with st.expander("重度丢包 Top 15 试次"):
                        top_pl = df_qsum.sort_values("missing_samples_total", ascending=False).head(15)
                        st.dataframe(
                            top_pl[["trial_id", "cohort", "device", "missing_samples_total", "n_packet_loss_intervals", "processed_rows"]].rename(
                                columns={"trial_id": "试次", "cohort": "队列", "device": "设备", "missing_samples_total": "缺失样本", "n_packet_loss_intervals": "丢包段数", "processed_rows": "总行数"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )

            with st_turn:
                plot_t = df_master.copy()
                plot_t["分组"] = plot_t["group"].map(GROUP_ZH).fillna("其他")
                t1, t2 = st.columns([1.1, 1.0], gap="medium")
                with t1:
                    fig_turn = px.box(
                        plot_t,
                        x="cohort",
                        y="uturn_duration_s",
                        color="分组",
                        category_orders={"cohort": cohort_order},
                        color_discrete_map=GROUP_ZH_COLORS,
                        labels={"uturn_duration_s": "转身用时 (s)", "cohort": "队列"},
                    )
                    fig_turn.update_traces(marker=dict(size=4, opacity=0.6), line=dict(width=1.6))
                    _style_fig(fig_turn, height=360, title="各队列 180° 转身用时")
                    st.plotly_chart(fig_turn, width="stretch", config=PLOT_CFG, key="t4_turn_box")
                with t2:
                    fig_ts = px.scatter(
                        plot_t,
                        x="uturn_duration_s",
                        y="step_time_cv_pct",
                        color="分组",
                        opacity=0.62,
                        color_discrete_map=GROUP_ZH_COLORS,
                        hover_data=["trial_id", "cohort", "cadence_spm"],
                        labels={"uturn_duration_s": "转身用时 (s)", "step_time_cv_pct": "步时变异 CV (%)"},
                    )
                    fig_ts.update_traces(marker=dict(size=7, line=dict(width=0.6, color="#FFFFFF")))
                    _style_fig(fig_ts, height=360, title="转身用时 vs 步时变异性")
                    st.plotly_chart(fig_ts, width="stretch", config=PLOT_CFG, key="t4_turn_scatter")

            with st_stat:
                stat_rows = df_qlabels[df_qlabels["event_type"] == "stationary"].copy()
                stat_rows["分组"] = stat_rows["group"].map(GROUP_ZH).fillna("其他")
                s1, s2 = st.columns([1.25, 1.0], gap="medium")
                with s1:
                    fig_st = px.histogram(
                        stat_rows,
                        x="duration_s",
                        nbins=40,
                        color="分组",
                        color_discrete_map=GROUP_ZH_COLORS,
                        labels={"duration_s": "静止时长 (s)"},
                    )
                    fig_st.add_vline(x=1.0, line_dash="dash", line_color="#94A3B8")
                    _style_fig(fig_st, height=350, title="静止区间时长分布")
                    fig_st.update_layout(barcornerradius=2, bargap=0.06)
                    st.plotly_chart(fig_st, width="stretch", config=PLOT_CFG, key="t4_stat_hist")
                with s2:
                    zero_stat = df_qsum[df_qsum["n_stationary_intervals"] == 0]
                    _sub(f"无静止段试次分布（{len(zero_stat)} / {len(df_qsum)}）")
                    st.dataframe(
                        zero_stat.groupby("cohort").size().reset_index(name="试次数").rename(columns={"cohort": "队列"}),
                        width="stretch",
                        hide_index=True,
                    )


# ==============================================================================
# TAB 5: 受试者级模型与事件评估
# ==============================================================================
with tab5:
    with _card("t5_model"):
        _card_head("受试者级分类模型评估")
        ec1, ec2 = st.columns([1.5, 1.0], vertical_alignment="bottom")
        with ec1:
            sel_task_label = st.selectbox("分类任务", list(TASK_MAP.keys()), key="t5_task")
        with ec2:
            sel_model_label = st.segmented_control(
                "分类模型", list(MODEL_OPTIONS.keys()), default="RandomForest", required=True, key="t5_model"
            ) or "RandomForest"

        task_key = TASK_MAP[sel_task_label]
        model_key = MODEL_OPTIONS[sel_model_label]
        cls_res = _cached_classification(
            df_master, task_key, model_key, int(seed_input), float(split_slider), include_ablation=False, include_holdout=True, data_sig=data_sig
        )

        if cls_res.get("available") and cls_res["holdout"].get("available"):
            ho = cls_res["holdout"]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("ROC-AUC", f"{ho['auc']:.4f}")
            m2.metric("F1-Score", f"{ho['f1']:.4f}")
            m3.metric("Precision", f"{ho['precision']:.4f}")
            m4.metric("Recall", f"{ho['recall']:.4f}")
            m5.metric("Accuracy", f"{ho['accuracy']:.4f}")

            p1, p2, p3 = st.columns([1.0, 1.0, 1.15], gap="medium")
            with p1:
                cm_names = [str(c).split(" (")[0] for c in ho["class_names"]]
                fig_cm = px.imshow(
                    ho["cm"],
                    x=cm_names,
                    y=cm_names,
                    aspect="auto",
                    text_auto=True,
                    color_continuous_scale=[[0.0, "#F5F8FC"], [0.5, "#93C5FD"], [1.0, "#0F52BA"]],
                    labels=dict(x="预测标签", y="真实标签"),
                )
                fig_cm.update_traces(xgap=4, ygap=4, textfont=dict(size=15))
                _style_fig(fig_cm, height=340, title="测试集混淆矩阵", show_legend=False)
                fig_cm.update_coloraxes(showscale=False)
                fig_cm.update_xaxes(tickangle=0)
                fig_cm.update_layout(margin=dict(l=64, r=12, t=46, b=48))
                st.plotly_chart(fig_cm, width="stretch", config=PLOT_CFG, key="t5_cm_chart")
            with p2:
                if ho.get("roc") is not None:
                    fig_roc = go.Figure()
                    fig_roc.add_trace(
                        go.Scatter(
                            x=ho["roc"]["fpr"],
                            y=ho["roc"]["tpr"],
                            mode="lines",
                            name=f"AUC = {ho['roc']['auc']:.3f}",
                            line=dict(color="#0F52BA", width=2.6, shape="hv"),
                            fill="tozeroy",
                            fillcolor="rgba(15, 82, 186, 0.08)",
                        )
                    )
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="基线", line=dict(dash="dash", color="#CBD5E1")))
                    _style_fig(fig_roc, height=340, title="ROC 曲线")
                    fig_roc.update_xaxes(title_text="False Positive Rate")
                    fig_roc.update_yaxes(title_text="True Positive Rate")
                    fig_roc.update_layout(
                        legend=dict(x=0.97, y=0.05, xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)"),
                        margin=dict(l=56, r=16, t=46, b=48),
                    )
                    st.plotly_chart(fig_roc, width="stretch", config=PLOT_CFG, key="t5_roc_chart")
                else:
                    imp_disp = ho["feature_importance"].head(10).copy()
                    imp_disp["特征"] = imp_disp["特征"].map(lambda c: FEATURE_LABELS.get(c, c))
                    st.dataframe(imp_disp, width="stretch", hide_index=True)
            with p3:
                imp_top = ho["feature_importance"].head(10).iloc[::-1].copy()
                imp_top["特征"] = imp_top["特征"].map(lambda c: FEATURE_LABELS.get(c, c))
                fig_imp = px.bar(imp_top, x="重要性", y="特征", orientation="h", color_discrete_sequence=["#0D9488"])
                _style_fig(fig_imp, height=340, title="Top 10 特征重要性", show_legend=False)
                fig_imp.update_yaxes(title_text="")
                fig_imp.update_xaxes(showgrid=True, gridcolor="#EEF2F6")
                st.plotly_chart(fig_imp, width="stretch", config=PLOT_CFG, key="t5_imp_chart")

            if not ho["subgroup_df"].empty:
                with st.expander("按数据质量与临床队列拆解测试准确率", expanded=False):
                    st.dataframe(ho["subgroup_df"], width="stretch", hide_index=True)

    _gap(0.6)
    with _card("t5_events"):
        tol_ms = st.session_state.get("t5_tol", 120)
        ev_eval = _cached_event_eval(df_master, df_events, df_ref_events, tol_ms / 1000.0, data_sig=data_sig)
        ts_df = ev_eval.get("timestamp_eval", pd.DataFrame()) if ev_eval.get("available") else pd.DataFrame()
        ic_f1 = np.nan
        if not ts_df.empty and "事件类型" in ts_df.columns:
            ic_match = ts_df[ts_df["事件类型"].astype(str).str.contains("initial", case=False)]
            ic_f1 = float(ic_match["F1-Score"].iloc[0]) if not ic_match.empty else np.nan
        _card_head(
            "步态事件检测一致性",
            stat=f"{ic_f1:.3f}" if pd.notna(ic_f1) else None,
            stat_label="全库批处理 IC F1",
        )
        tc1, _tc2 = st.columns([1.0, 2.0])
        with tc1:
            st.slider("匹配容差窗口 (ms)", 50, 200, 120, 10, key="t5_tol")

        if ev_eval.get("available"):
            es = ev_eval["summary"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("评估试次", f"{es['n_trials']:,}")
            e2.metric("IC 检出覆盖率", f"{es['ic_coverage_mean_pct']:.2f}%")
            e3.metric("TC / IC 检出比", f"{es['tc_ic_ratio_mean_pct']:.2f}%")
            e4.metric("TC 严重漏检试次", f"{es['low_tc_trials']}")

            if not ts_df.empty:
                ts_show = ts_df.copy()
                if "事件类型" in ts_show.columns:
                    ts_show["事件类型"] = ts_show["事件类型"].replace({"initial_contact": "IC 着地", "terminal_contact": "TC 离地"})
                _gap(0.35)
                st.dataframe(
                    ts_show,
                    width="stretch",
                    hide_index=True,
                    column_config={"Precision": _prog(), "Recall": _prog(), "F1-Score": _prog()},
                )

            ec_l, ec_r = st.columns(2)
            with ec_l:
                with st.expander("按设备分层", expanded=False):
                    st.dataframe(ev_eval["by_device"], width="stretch", hide_index=True)
            with ec_r:
                with st.expander("按丢包等级分层", expanded=False):
                    st.dataframe(ev_eval["by_packet_loss"], width="stretch", hide_index=True)


# ==============================================================================
# TAB 6: 多传感器组合收益与三 IMU 原型
# ==============================================================================
with tab6:
    with _card("t6_ablation"):
        ab_c1, ab_c2 = st.columns([1.5, 1.0], vertical_alignment="bottom")
        with ab_c1:
            ab_task_label = st.selectbox("评估任务", list(TASK_MAP.keys()), index=2, key="t6_task")
        with ab_c2:
            ab_model_label = st.segmented_control(
                "评估模型", list(MODEL_OPTIONS.keys()), default="RandomForest", required=True, key="t6_model"
            ) or "RandomForest"

        ab_cls = _ablation(TASK_MAP[ab_task_label], MODEL_OPTIONS[ab_model_label])

        if ab_cls.get("available") and not ab_cls["ablation_df"].empty:
            ab_df = ab_cls["ablation_df"].copy()
            best_auc = float(ab_df["ROC-AUC (均值)"].iloc[-1])
            d_auc6 = float(ab_df["相对单脚 ΔAUC"].iloc[-1]) if "相对单脚 ΔAUC" in ab_df.columns else np.nan
            _card_head(
                "多传感器组合收益对比（5-Fold GroupKFold）",
                stat=f"{best_auc:.3f}",
                stat_label=f"双脚 + 腰背 AUC · {d_auc6:+.3f}" if pd.notna(d_auc6) else "双脚 + 腰背 AUC",
            )
            ab_plot = ab_df.copy()
            ab_plot["配置简称"] = ab_plot["传感器配置"].map(lambda x: ABLATION_SHORT.get(x, x))
            ab_melt = ab_plot.melt(id_vars="配置简称", value_vars=["ROC-AUC (均值)", "F1-Score", "Accuracy"], var_name="指标", value_name="得分")
            fig_ab = px.bar(
                ab_melt,
                x="配置简称",
                y="得分",
                color="指标",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=["#0F52BA", "#0D9488", "#A3B3C9"],
                range_y=[max(0.4, float(ab_melt["得分"].min()) - 0.08), min(1.02, float(ab_melt["得分"].max()) + 0.06)],
            )
            fig_ab.update_traces(textposition="outside", textfont=dict(size=11.5, color="#334155"), cliponaxis=False)
            _style_fig(fig_ab, height=370)
            fig_ab.update_xaxes(title_text="", tickangle=0, tickfont=dict(size=13, color="#1E293B"))
            st.plotly_chart(fig_ab, width="stretch", config=PLOT_CFG, key="t6_ab_chart")
            ab_df.insert(1, "配置简称", ab_df.pop("传感器配置").map(lambda x: ABLATION_SHORT.get(x, x)))
            st.dataframe(
                ab_df.rename(columns={"配置简称": "传感器配置"}),
                width="stretch",
                hide_index=True,
                column_config={
                    "ROC-AUC (均值)": _prog(),
                    "F1-Score": _prog(),
                    "Accuracy": _prog(),
                    "相对单脚 ΔAUC": st.column_config.NumberColumn(format="%+.3f"),
                    "相对单脚 ΔF1": st.column_config.NumberColumn(format="%+.3f"),
                },
            )
        else:
            _card_head("多传感器组合收益对比")

        if not bundle["compare"].empty:
            with st.expander("外部传感器对比表", expanded=False):
                st.dataframe(bundle["compare"], width="stretch", hide_index=True)

    _gap(0.6)
    corr_df = compute_turning_rhythm_correlations(df_master)
    if not corr_df.empty:
        with _card("t6_corr"):
            top_corr = corr_df.reindex(corr_df["Spearman ρ"].abs().sort_values(ascending=False).index).iloc[0]
            _card_head(
                "转身用时、躯干运动幅度与节律关联",
                f"最强关联：{top_corr['转身/躯干指标']} × {top_corr['步态节律指标']}",
                f"ρ = {float(top_corr['Spearman ρ']):+.3f}",
                "Spearman 相关",
            )
            x_opts = ["uturn_duration_s"] + [c for c in ("lb_acc_rms_m_s2", "lb_gyr_rms_rad_s", "lb_uturn_yaw_peak_rad_s") if c in df_master.columns]
            y_opts = [c for c in ("step_time_cv_pct", "cadence_spm", "step_si_pct", "pre_post_turn_shift_pct") if c in df_master.columns]
            sc_x, sc_y, _sc_z = st.columns([1.0, 1.0, 1.0])
            with sc_x:
                x_opt = st.selectbox("X 轴指标", x_opts, format_func=lambda c: FEATURE_LABELS.get(c, c), key="t6_x")
            with sc_y:
                y_opt = st.selectbox("Y 轴指标", y_opts, format_func=lambda c: FEATURE_LABELS.get(c, c), key="t6_y")
            fig_rel = px.scatter(
                df_master,
                x=x_opt,
                y=y_opt,
                color="cohort",
                opacity=0.68,
                color_discrete_map=COHORT_COLORS,
                category_orders={"cohort": cohort_order},
                hover_data=["trial_id", "subject_id"],
                labels={x_opt: FEATURE_LABELS.get(x_opt, x_opt), y_opt: FEATURE_LABELS.get(y_opt, y_opt), "cohort": "队列"},
            )
            fig_rel.update_traces(marker=dict(size=7, line=dict(width=0.6, color="#FFFFFF")))
            _style_fig(fig_rel, height=370)
            st.plotly_chart(fig_rel, width="stretch", config=PLOT_CFG, key="t6_rel_chart")
            with st.expander("全量相关性检验表（Spearman / Pearson）", expanded=False):
                st.dataframe(
                    corr_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Spearman ρ": st.column_config.NumberColumn(format="%+.3f"),
                        "Pearson r": st.column_config.NumberColumn(format="%+.3f"),
                    },
                )

    _gap(0.6)
    with _card("t6_proto"):
        _card_head("双脚 + 腰背三 IMU 原型分析")
        p_c1, p_c2 = st.columns([1.8, 1.0], gap="medium")
        with p_c1:
            proto_files = st.file_uploader("上传三 IMU 测量文件 (CSV / TXT)", type=["csv", "txt"], accept_multiple_files=True, key="proto_up")
        with p_c2:
            proto_fs = st.number_input("采样率 (Hz)", min_value=20.0, max_value=500.0, value=100.0, step=10.0)
            st.download_button(
                "下载字段模板 (CSV)",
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
                        _sub("重复测量一致性")
                        st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

                sel_pname = st.selectbox("查看单次曲线", [x[0] for x in proto_results])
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
                    fig_p.add_trace(go.Scatter(x=t_p, y=turn_info["yaw_lp_rad_s"], mode="lines", name=turn_info["yaw_col"], line=dict(color="#D97706", width=2)), row=1, col=1)
                for fc, color in (("LF", "#1D4ED8"), ("RF", "#0D9488")):
                    fev = sel_pres["foot_events"].get(fc)
                    if fev:
                        ch = fev["channel"]
                        fig_p.add_trace(go.Scatter(x=t_p, y=pd.to_numeric(sel_pdf[ch], errors="coerce"), mode="lines", name=fc, line=dict(color=color, width=1.4)), row=2, col=1)
                        for ic_t in fev["ic_s"]:
                            fig_p.add_vline(x=ic_t, line_color=color, line_width=0.9, opacity=0.45, row=2, col=1)
                if not p_steps.empty:
                    fig_p.add_trace(go.Scatter(x=p_steps["mid_s"], y=p_steps["step_time_s"], mode="lines+markers", name="步时 (s)", line=dict(color="#E11D48", width=2)), row=3, col=1)
                if turn_info.get("available") and not turn_info["turns"].empty:
                    for _, tr in turn_info["turns"].iterrows():
                        for r_i in (1, 2, 3):
                            fig_p.add_vrect(x0=float(tr["起始时间(s)"]), x1=float(tr["结束时间(s)"]), fillcolor="rgba(217,119,6,0.16)", line_width=0, row=r_i, col=1)
                _style_fig(fig_p, height=620)
                fig_p.update_xaxes(title_text="时间 (s)", row=3, col=1)
                st.plotly_chart(fig_p, width="stretch", config=PLOT_CFG, key="t6_proto_chart")

                ps = sel_pres["summary"]
                md_report = (
                    f"# 三 IMU 步态与转身分析说明（{sel_pname}）\n\n"
                    f"- **步行节律与对称性**：有效步数 {ps['检出步数']}，步频 {ps['平均步频(步/分)']} 步/分，直行步时 {ps['直行步时均值(s)']} s，CV = {ps['步时变异CV(%)']}%，Step SI = {ps['左右步时对称SI(%)']}%。\n"
                    f"- **转身与躯干运动**：转身用时 {ps['转身用时(s)']} s（偏航转角 {ps['偏航转角(deg)']}°），躯干 Acc RMS = {ps['躯干Acc_RMS(m/s²)']} m/s²，Gyr RMS = {ps['躯干Gyr_RMS(rad/s)']} rad/s。\n"
                    f"- **节律关联**：转身段相对直行基线的步时变化为 {ps['转身节律变化(%)']}%。\n"
                )
                st.download_button("导出分析报告 (Markdown)", md_report.encode("utf-8"), f"{Path(sel_pname).stem}_report.md", "text/markdown")


# ==============================================================================
# TAB 7: 数据明细与导出
# ==============================================================================
with tab7:
    with _card("t7_export"):
        _card_head("试次分析主表")
        filter_coh = st.multiselect("队列筛选", sorted(df_master["cohort"].unique().tolist()), default=sorted(df_master["cohort"].unique().tolist()))
        view_master = df_master[df_master["cohort"].isin(filter_coh)]
        st.dataframe(view_master, width="stretch", height=420)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button("导出试次分析主表 (CSV)", view_master.to_csv(index=False).encode("utf-8-sig"), "gait_master_analysis.csv", "text/csv", type="primary", width="stretch")
        with d2:
            if not df_steps.empty:
                abn_col_ex = "pdrkf_is_anomaly" if "pdrkf_is_anomaly" in df_steps.columns else "is_step_anomaly"
                abn_export = df_steps[df_steps[abn_col_ex]]
                st.download_button(f"导出异常步态片段 ({len(abn_export):,} 条)", abn_export.to_csv(index=False).encode("utf-8-sig"), "gait_step_anomalies.csv", "text/csv", width="stretch")

        if not bundle["subject"].empty:
            with st.expander("受试者汇总表"):
                st.dataframe(bundle["subject"], width="stretch", hide_index=True)

        if not df_qlabels.empty:
            with st.expander(f"质量事件明细表（前 500 / {len(df_qlabels):,} 条）"):
                qtype_f = st.multiselect("事件类型", sorted(df_qlabels["event_type"].unique().tolist()), default=sorted(df_qlabels["event_type"].unique().tolist()))
                st.dataframe(df_qlabels[df_qlabels["event_type"].isin(qtype_f)].head(500), width="stretch", hide_index=True)
