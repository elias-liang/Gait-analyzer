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
    load_base_bundle,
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

/* ---------- 单行极简色标条 ---------- */
.legend-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.42rem 0.9rem;
    background: #F8FAFC;
    border: 1px solid #E6ECF4;
    border-radius: 10px;
    padding: 0.48rem 0.88rem;
    margin-top: 0.25rem;
    margin-bottom: 0.35rem;
    font-size: 0.79rem;
    color: #475569;
    line-height: 1.4;
}
.legend-strip .ls-sep { color: #CBD5E1; user-select: none; }
.legend-strip .ls-item { display: inline-flex; align-items: center; gap: 0.3rem; white-space: nowrap; }
.vz-line { display: inline-block; width: 13px; height: 2.5px; border-radius: 2px; }
.vz-dash { display: inline-block; width: 13px; height: 0; border-top: 2px dashed; }
.vz-swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2.5px; border: 1px solid rgba(15, 23, 42, 0.08); }
.vz-diamond { display: inline-block; width: 7.5px; height: 7.5px; transform: rotate(45deg); margin: 0 2px; }

/* ---------- 折叠式简明数学原理面板 ---------- */
.mp-grid {
    display: grid;
    grid-template-columns: 1fr 1.25fr;
    gap: 0.85rem;
    margin-top: 0.15rem;
}
.mp-col {
    border-radius: 12px;
    padding: 0.82rem 1.0rem;
    font-size: 0.82rem;
    color: #334155;
    line-height: 1.62;
}
.mp-old { background: #F8FAFC; border: 1px solid #E2E8F0; border-top: 3px solid #94A3B8; }
.mp-new { background: #F6FAFF; border: 1px solid #CFE0FA; border-top: 3px solid #0F52BA; }
.mp-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.45rem; }
.mp-title { font-size: 0.9rem; font-weight: 650; color: #0B1324; }
.mp-tag { font-size: 0.7rem; font-weight: 600; padding: 0.12rem 0.5rem; border-radius: 999px; white-space: nowrap; }
.mp-tag-old { background: #E2E8F0; color: #475569; }
.mp-tag-new { background: #DBEAFE; color: #1D4ED8; }
.mp-eq {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.46rem 0.72rem;
    margin: 0.25rem 0 0.48rem 0;
    font-family: "STIX Two Math", "Cambria Math", "Times New Roman", Georgia, serif;
    font-size: 0.9rem;
    color: #0B1324;
    text-align: center;
    line-height: 1.68;
}
.mp-new .mp-eq { border-color: #D6E4FA; }
.mp-eq sub, .mp-eq sup { font-size: 0.72em; line-height: 0; }
.mp-frac { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; margin: 0 0.14rem; line-height: 1.22; }
.mp-num { padding: 0 0.22rem 0.06rem 0.22rem; border-bottom: 1.1px solid #1E293B; }
.mp-den { padding: 0.08rem 0.22rem 0 0.22rem; }
.mp-vec { display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; padding: 0.02rem 0.2rem; margin: 0 0.1rem; border-left: 1.4px solid #0B1324; border-right: 1.4px solid #0B1324; border-radius: 3px; line-height: 1.18; font-size: 0.86em; }
.mp-col ul { margin: 0.2rem 0 0 1.05rem; padding: 0; }
.mp-col li { margin-bottom: 0.22rem; }
.mp-col strong { color: #0B1324; }
@media (max-width: 960px) {
    .mp-grid { grid-template-columns: 1fr; }
}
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
    "poincare_sd1_ms": "短期节律离散度 (ms)",
    "poincare_sd2_ms": "长期节律离散度 (ms)",
    "pdrkf_innov_rms_ms": "动态节律预测残差 (ms)",
    "pdrkf_dyn_si_std": "动态不对称度波动 (%)",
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
    """Render clean multi-channel IMU waveform with coupled Viterbi event overlays and single-line legend."""
    _ = (trial_id, df_ref_events, df_events)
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

    coupled_ev = detect_coupled_gait_events(
        df_sig,
        t_sec,
        fs=insp["fs"],
        pl_mask=pl_mask,
        sensor_groups=sg,
        force_positive_swing=insp["is_official_processed"],
    )

    def _get_foot_det(fc: str) -> dict[str, np.ndarray]:
        if coupled_ev.get("available") and fc in coupled_ev:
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

            st.markdown(
                '<div class="legend-strip">'
                '<span class="ls-item"><span class="vz-line" style="background:#1D4ED8"></span>X 轴</span>'
                '<span class="ls-item"><span class="vz-line" style="background:#0D9488"></span>Y 轴（摆动主轴）</span>'
                '<span class="ls-item"><span class="vz-line" style="background:#D97706"></span>Z 轴</span>'
                '<span class="ls-sep">|</span>'
                '<span class="ls-item"><span class="vz-line" style="background:#0D9488"></span>着地 IC</span>'
                '<span class="ls-item"><span class="vz-dash" style="border-color:#E11D48"></span>离地 TC</span>'
                '<span class="ls-sep">|</span>'
                '<span class="ls-item"><span class="vz-swatch" style="background:rgba(217,119,6,0.28)"></span>180° 转身</span>'
                '<span class="ls-item"><span class="vz-swatch" style="background:rgba(148,163,184,0.32)"></span>静止段</span>'
                '<span class="ls-item"><span class="vz-swatch" style="background:rgba(225,29,72,0.26)"></span>丢包 / 缺失</span>'
                '</div>',
                unsafe_allow_html=True,
            )


# ================= 4. 数据预加载与中心化参数/数据源面板 =================
# 参数默认值在 session_state 中统一管理，不再占用左侧栏空间
mad_slider = float(st.session_state.get("cfg_mad", 2.5))
split_slider = float(st.session_state.get("cfg_split", 0.20))
seed_input = int(st.session_state.get("cfg_seed", 42))
data_mode = str(st.session_state.get("cfg_mode", "内置数据集"))

file_trial = file_events = file_raw_upload = None

# 顶部占位先渲染 Hero（拿到动态数字后再填），参数配置折叠条整合在中间板块
hero_slot = st.empty()

with st.expander("参数配置与外部数据", expanded=False):
    cfg_l, cfg_r = st.columns([1.65, 1.35], gap="large")
    with cfg_l:
        p1, p2, p3 = st.columns([1.25, 1.25, 0.9])
        with p1:
            mad_slider = st.slider("异常判定灵敏度阈值", 1.5, 4.5, mad_slider, 0.1, key="cfg_mad")
        with p2:
            split_slider = st.slider("测试集受试者比例", 0.10, 0.40, split_slider, 0.05, key="cfg_split")
        with p3:
            seed_input = int(st.number_input("随机划分种子", min_value=0, max_value=9999, value=seed_input, step=1, key="cfg_seed"))
    with cfg_r:
        data_mode = st.segmented_control(
            "数据源", ["内置数据集", "导入外部 CSV"], default=data_mode, required=True, key="cfg_mode"
        ) or "内置数据集"
        if data_mode == "导入外部 CSV":
            u1, u2 = st.columns(2)
            with u1:
                file_trial = st.file_uploader("Trial 指标表 (CSV)", type=["csv", "txt"], key="up_trial")
            with u2:
                file_events = st.file_uploader("步态事件表 (可选)", type=["csv", "txt"], key="up_ev")
        else:
            file_raw_upload = st.file_uploader("自定义多通道 IMU (TXT/CSV)", type=["txt", "csv"], key="up_raw")

# ================= 5. 加载与预处理 =================
if data_mode == "导入外部 CSV":
    if file_trial is None:
        with hero_slot:
            _render_hero()
        st.info("请展开上方「参数配置与外部数据」上传 Trial 指标表，或切换回内置数据集。")
        st.stop()
    bundle = load_base_bundle(file_trial=file_trial, file_events=file_events)
else:
    bundle = _cached_default_bundle()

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
sample_trials: dict[str, dict[str, Path]] = bundle.get("sample_trials", {})
cohort_order = [c for c in ("HS", "ACL", "HOA", "KOA", "CIPN", "PD", "RIL", "CVA") if c in set(df_master["cohort"])]
cohort_group = df_master.groupby("cohort")["group"].first().to_dict() if "group" in df_master.columns else {}

n_step_abn = int(df_steps["pdrkf_is_anomaly"].sum()) if ("pdrkf_is_anomaly" in df_steps.columns and not df_steps.empty) else (
    int(df_steps["is_step_anomaly"].sum()) if not df_steps.empty else 0
)


def _run_cls(task_key: str) -> dict[str, Any]:
    """Shared cached GBDT entry so overview and multi-sensor evaluation hit the exact same cache slot."""
    return _cached_classification(
        df_master,
        task_key,
        "gbdt",
        int(seed_input),
        float(split_slider),
        include_ablation=True,
        include_holdout=True,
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

# ================= 7. 分段式全宽导航（7 项精简展示页） =================
tab0, tab_alg, tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["项目总览", "算法对比", "信号回看", "节律异常", "步态参数", "特殊片段", "多传感器与评估"]
)


# ==============================================================================
# TAB 0: 项目总览
# ==============================================================================
with tab0:
    ov_l, ov_r = st.columns(2, gap="medium")

    with ov_l:
        with _card("ov_gain"):
            ov_ab = _run_cls("healthy_vs_pd")
            if ov_ab.get("available") and not ov_ab["ablation_df"].empty:
                ab0 = ov_ab["ablation_df"].copy()
                ab0["简称"] = ab0["传感器配置"].map(lambda x: ABLATION_SHORT.get(x, x))
                last = ab0.iloc[-1]
                d_auc = float(last.get("相对单脚 ΔAUC", np.nan))
                d_f1 = float(last.get("相对单脚 ΔF1", np.nan))
                _card_head(
                    "多传感器组合收益",
                    f"健康对照 vs 帕金森 · 梯度提升树 · 受试者多试次聚合（ΔF1 {d_f1:+.3f}）",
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
                        hovertemplate="%{y} · 受试者聚合 AUC %{x:.3f}<extra></extra>",
                    )
                )
                _style_fig(fig_g, height=305, show_legend=False)
                lo = max(0.4, float(ab0["ROC-AUC (均值)"].min()) - 0.12)
                fig_g.update_xaxes(range=[lo, 1.0], showgrid=True, gridcolor="#EEF2F6", title_text="受试者聚合 ROC-AUC")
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
                    f"健康均值 {hs_si0:.1f}% · 脑卒中偏瘫步态显著升高",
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
            _card_head("临床队列步态画像", "格内为队列均值 · 颜色越红代表偏离健康对照越明显")
            prof_specs = [
                ("cadence_spm", "步频 (步/分)", "{:.0f}"),
                ("step_time_cv_pct", "步时变异 CV (%)", "{:.1f}"),
                ("step_si_pct", "左右不对称 SI (%)", "{:.1f}"),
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
                        hovertemplate="%{x} · %{y}<br>均值 %{text}<extra></extra>",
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
            _card_head("核心算法优化效果", "详见「算法对比」页")
            gain_items = []
            if ev_bm.get("available"):
                s_ev = ev_bm["summary"]
                gain_items.append(
                    (
                        "着地事件识别准确度 (F1)",
                        "双足与腰背多通道协同定位",
                        f"{s_ev['ic_f1_base']:.3f} → {s_ev['ic_f1_opt']:.3f}",
                        f"+{s_ev['ic_f1_opt'] - s_ev['ic_f1_base']:.3f} F1",
                    )
                )
                gain_items.append(
                    (
                        "着地时间定位误差",
                        "平均绝对误差大幅降低",
                        f"{s_ev['ic_mae_base']:.1f} → {s_ev['ic_mae_opt']:.1f} ms",
                        f"误差降 {(1 - s_ev['ic_mae_opt'] / max(s_ev['ic_mae_base'], 1e-6)) * 100:.0f}%",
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
                            "重度脑卒中异常步检出",
                            "拆解左右脚节奏，避免偏瘫漏检",
                            f"{old_cva:.1f}% → {new_cva:.1f}%",
                            f"提升 {new_cva / max(old_cva, 0.1):.1f}×",
                        )
                    )
                    gain_items.append(
                        (
                            "健康对照误报率",
                            "过滤缓慢漂移与丢包干扰",
                            f"{old_hs:.1f}% → {new_hs:.1f}%",
                            f"误报降 {(1 - new_hs / max(old_hs, 0.1)) * 100:.0f}%",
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
# TAB ALG: 算法对比（精简高反差演示版）
# ==============================================================================
with tab_alg:
    # ---------- 方向一：步态事件检测对比 ----------
    with _card("alg_d1"):
        ev_bm = _cached_sample_event_benchmark(sample_trials, df_ref_events, tol_s=0.10, data_sig=data_sig)
        if ev_bm.get("available"):
            s_ev = ev_bm["summary"]
            _card_head(
                "步态事件检测算法对比（原方法 vs 优化方法）",
                "联合双足与腰背信号协同定位，在病理拖步与低幅信号下显著减少漏检与定位偏移",
                f"{s_ev['ic_f1_opt']:.3f}",
                f"着地准确度 F1 · 原方法 {s_ev['ic_f1_base']:.3f}",
            )
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("着地准确度 (IC F1)", f"{s_ev['ic_f1_opt']:.3f}", delta=f"原方法 {s_ev['ic_f1_base']:.3f} (+{s_ev['ic_f1_opt'] - s_ev['ic_f1_base']:.3f})", delta_color="off")
            a2.metric("离地准确度 (TC F1)", f"{s_ev['tc_f1_opt']:.3f}", delta=f"原方法 {s_ev['tc_f1_base']:.3f} (+{s_ev['tc_f1_opt'] - s_ev['tc_f1_base']:.3f})", delta_color="off")
            a3.metric("着地时间误差", f"{s_ev['ic_mae_opt']:.1f} ms", delta=f"原方法 {s_ev['ic_mae_base']:.1f} ms (−{(1 - s_ev['ic_mae_opt']/max(s_ev['ic_mae_base'],1e-6))*100:.0f}%)", delta_color="off")
            a4.metric("离地时间误差", f"{s_ev['tc_mae_opt']:.1f} ms", delta=f"原方法 {s_ev['tc_mae_base']:.1f} ms (−{(1 - s_ev['tc_mae_opt']/max(s_ev['tc_mae_base'],1e-6))*100:.0f}%)", delta_color="off")

            _gap(0.35)
            d1_l, d1_r = st.columns([1.05, 1.2], gap="medium")
            with d1_l:
                det_df = ev_bm["detail_df"].copy()
                ic_only = det_df[det_df["事件"] == "IC 着地"].copy()
                ic_only["对象"] = ic_only["试次"] + " " + ic_only["足别"].str.slice(-2)
                ic_melt = ic_only.melt(id_vars="对象", value_vars=["基线 F1", "优化 F1"], var_name="方法", value_name="F1")
                ic_melt["方法"] = ic_melt["方法"].replace({"基线 F1": "原方法", "优化 F1": "优化方法"})
                fig_d1_bar = px.bar(
                    ic_melt,
                    x="对象",
                    y="F1",
                    color="方法",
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
                    if tr.name == "优化方法"
                    else tr.update(text=None)
                )
                _style_fig(fig_d1_bar, height=365, title="6 试次 × 双足着地准确度对比")
                fig_d1_bar.update_xaxes(title_text="", tickangle=-28, tickfont=dict(size=11))
                st.plotly_chart(fig_d1_bar, width="stretch", config=PLOT_CFG, key="alg_d1_bar")

            with d1_r:
                pref_tids = [t for t in ("CVA_1_1", "RIL_12_1", "KOA_17_4", "PD_23_3", "HS_1_1", "HS_28_2") if t in sample_trials and "processed" in sample_trials[t]]
                wc1, wc2 = st.columns([1.7, 1.0], vertical_alignment="bottom")
                with wc1:
                    sel_d1_tid = st.selectbox("典型病例波形对照", pref_tids, index=0, format_func=lambda x: SAMPLE_LABELS.get(x, x), key="alg_d1_tid")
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

                t_start = max(0.0, float(ref_ic[0]) - 0.6) if ref_ic.size else 2.0
                t_end = min(float(t_d1[-1]), t_start + 8.5)
                wm = (t_d1 >= t_start) & (t_d1 <= t_end)
                fig_d1_w = go.Figure()
                fig_d1_w.add_trace(
                    go.Scatter(x=t_d1[wm], y=gy_d1[wm], mode="lines", name=f"{sel_d1_foot} 角速度波形", line=dict(color="#64748B", width=1.6))
                )
                for r_t in ref_ic[(ref_ic >= t_start) & (ref_ic <= t_end)]:
                    fig_d1_w.add_vline(x=float(r_t), line_color="#94A3B8", line_dash="dash", line_width=1.1, opacity=0.75)

                b_in = base_d1["ic_s"][(base_d1["ic_s"] >= t_start) & (base_d1["ic_s"] <= t_end)]
                c_in = coup_d1[sel_d1_foot]["ic_s"][(coup_d1[sel_d1_foot]["ic_s"] >= t_start) & (coup_d1[sel_d1_foot]["ic_s"] <= t_end)]
                if b_in.size:
                    fig_d1_w.add_trace(
                        go.Scatter(x=b_in, y=np.interp(b_in, t_d1, gy_d1), mode="markers", name="原方法检出", marker=dict(symbol="x", size=10, color="#EA580C", line=dict(width=2)))
                    )
                if c_in.size:
                    fig_d1_w.add_trace(
                        go.Scatter(x=c_in, y=np.interp(c_in, t_d1, gy_d1), mode="markers", name="优化方法检出", marker=dict(symbol="circle", size=9.5, color="#0D9488", line=dict(width=1.4, color="#FFFFFF")))
                    )
                rb_1 = evaluate_event_timestamps(base_d1["ic_s"], ref_ic, tol_s=0.10)
                rc_1 = evaluate_event_timestamps(coup_d1[sel_d1_foot]["ic_s"], ref_ic, tol_s=0.10)
                _style_fig(fig_d1_w, height=320, title=f"{sel_d1_tid} {sel_d1_foot} · 灰虚线为参考着地（F1: {rb_1['f1']:.2f} → {rc_1['f1']:.2f}）")
                fig_d1_w.update_xaxes(title_text="时间 (s)")
                fig_d1_w.update_yaxes(title_text="rad/s")
                fig_d1_w.update_layout(
                    legend=dict(orientation="h", yanchor="top", y=-0.32, xanchor="center", x=0.5),
                    margin=dict(l=48, r=16, t=44, b=88),
                )
                st.plotly_chart(fig_d1_w, width="stretch", config=PLOT_CFG, key="alg_d1_wave")

            with st.expander("查看算法数学原理说明", expanded=False):
                st.markdown(
                    '<div class="mp-grid">'
                    '<div class="mp-col mp-old">'
                    '<div class="mp-head"><span class="mp-title">原方法 · 单足单轴寻峰</span><span class="mp-tag mp-tag-old">基线</span></div>'
                    '<div class="mp-eq">'
                    '<i>t̂</i><sub>TC / IC</sub> = arg min<sub>固定窗 ±[0.03, 0.45] s</sub> <i>ω<sub>y</sub></i>(<i>t</i>)'
                    '</div>'
                    '<ul>'
                    '<li><strong>依赖单一负谷</strong>：仅盯单足一条角速度曲线，脑卒中拖步患足波谷变平时极易漏检或偏移。</li>'
                    '<li><strong>固定窗且单足孤立</strong>：无法随步速自适应，左右足互不参考，丢包处易误触发假谷值。</li>'
                    '</ul></div>'
                    '<div class="mp-col mp-new">'
                    '<div class="mp-head"><span class="mp-title">优化方法 · 多模态双足+腰背耦合 Viterbi</span><span class="mp-tag mp-tag-new">优化</span></div>'
                    '<div class="mp-eq">'
                    '<div><i>ℓ</i><sub>IC</sub>(<i>t</i>) = (1 − <i>m<sub>t</sub></i>)&thinsp;[0.95&thinsp;<i>z</i>(−<i>ω̇<sub>y</sub></i>) + 1.15&thinsp;<i>z</i><sub>ZUPT↓</sub> + 0.80&thinsp;<i>z</i>(‖<b>a</b><sub>free</sub>‖) + 0.30&thinsp;<i>z</i>(‖<b>a</b><sub>LB</sub>‖)]</div>'
                    '<div><i>V</i>(<i>i</i>) = <i>e<sub>i</sub></i> + max<sub><i>j</i>&lt;<i>i</i></sub>&thinsp;[<i>V</i>(<i>j</i>) − 1.6&thinsp;(<span class="mp-frac"><span class="mp-num">Δ<i>t<sub>ij</sub></i> − <i>T</i><sub>0</sub></span><span class="mp-den">0.40&thinsp;<i>T</i><sub>0</sub></span></span>)<sup>2</sup> + <i>ψ</i><sub>左右交替</sub>(<i>i</i>, <i>j</i>)]</div>'
                    '</div>'
                    '<ul>'
                    f'<li><strong>多物理量联合锚定</strong>：融合角加速度刹停、动能跌落与足部/腰背着地冲击，低幅拖步也能精准定位（MAE 降 {(1 - s_ev["ic_mae_opt"] / max(s_ev["ic_mae_base"], 1e-6)) * 100:.0f}%）。</li>'
                    '<li><strong>自适应周期 + 双足协同</strong>：自相关估计专属周期 <i>T</i><sub>0</sub>，Viterbi 强制左右交替并补回弱幅患足，丢包掩码 <i>m<sub>t</sub></i>=1 自动清零防误检。</li>'
                    '</ul></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
        else:
            _card_head("步态事件检测算法对比", "当前模式未包含内置参考事件与原始样例。")

    _gap(0.65)

    # ---------- 节律异常检测算法对比 ----------
    with _card("alg_d2"):
        if not df_steps.empty and "pdrkf_is_anomaly" in df_steps.columns:
            sc_d2 = df_steps[df_steps["bout"] != "转身段"].merge(
                df_master[["trial_id", "cohort", "step_si_pct"]], on="trial_id", how="left"
            )
            hi_cva = sc_d2[(sc_d2["cohort"] == "CVA") & (sc_d2["step_si_pct"] > 20)]
            hs_d2 = sc_d2[sc_d2["cohort"] == "HS"]

            old_cva_r = float(hi_cva["is_step_anomaly"].mean() * 100) if not hi_cva.empty else np.nan
            new_cva_r = float(hi_cva["pdrkf_is_anomaly"].mean() * 100) if not hi_cva.empty else np.nan
            old_hs_r = float(hs_d2["is_step_anomaly"].mean() * 100) if not hs_d2.empty else np.nan
            new_hs_r = float(hs_d2["pdrkf_is_anomaly"].mean() * 100) if not hs_d2.empty else np.nan
            ratio_vs_hs = new_cva_r / max(new_hs_r, 0.1) if (pd.notna(new_cva_r) and pd.notna(new_hs_r)) else np.nan

            _card_head(
                "节律异常检测算法对比（原方法 vs 优化方法）",
                "区分左右脚各自步时节奏，不再被偏瘫不对称掩盖异常，同时降低健康对照误报",
                f"{new_cva_r:.1f}% vs {old_cva_r:.1f}%" if pd.notna(new_cva_r) else None,
                "重度脑卒中检出率",
            )

            k_d1, k_d2, k_d3 = st.columns(3)
            k_d1.metric("重度脑卒中检出率", f"{new_cva_r:.2f}%" if pd.notna(new_cva_r) else "-", delta=f"原方法 {old_cva_r:.2f}%（解决偏瘫漏检）" if pd.notna(old_cva_r) else None, delta_color="off")
            k_d2.metric("健康对照异常率", f"{new_hs_r:.2f}%" if pd.notna(new_hs_r) else "-", delta=f"原方法 {old_hs_r:.2f}%（降低噪点误报）" if pd.notna(old_hs_r) else None, delta_color="off")
            k_d3.metric("重度脑卒中 / 健康倍数", f"{ratio_vs_hs:.2f}×" if pd.notna(ratio_vs_hs) else "-", delta=f"原方法 {old_cva_r / max(old_hs_r, 0.1):.2f}×（原方法低于健康组）" if pd.notna(old_cva_r) else None, delta_color="off")

            _gap(0.35)
            c2_l, c2_r = st.columns([1.05, 1.2], gap="medium")
            with c2_l:
                coh_rows = []
                for coh in cohort_order:
                    sub = sc_d2[sc_d2["cohort"] == coh]
                    coh_rows.append({"队列": coh, "原方法": sub["is_step_anomaly"].mean() * 100, "优化方法": sub["pdrkf_is_anomaly"].mean() * 100})
                if not hi_cva.empty:
                    coh_rows.append({"队列": "重度 CVA", "原方法": old_cva_r, "优化方法": new_cva_r})
                coh_cmp = pd.DataFrame(coh_rows).melt(id_vars="队列", var_name="方法", value_name="异常步占比 (%)")
                fig_d2_coh = px.bar(
                    coh_cmp,
                    x="队列",
                    y="异常步占比 (%)",
                    color="方法",
                    barmode="group",
                    text_auto=".1f",
                    color_discrete_sequence=["#CBD5E1", "#0F52BA"],
                )
                fig_d2_coh.update_traces(textposition="outside", textfont=dict(size=10.5, color="#334155"), cliponaxis=False)
                _style_fig(fig_d2_coh, height=370, title="各队列异常步占比对比（重度脑卒中显著提升）")
                fig_d2_coh.update_xaxes(title_text="")
                fig_d2_coh.update_yaxes(range=[0, float(coh_cmp["异常步占比 (%)"].max()) * 1.25])
                st.plotly_chart(fig_d2_coh, width="stretch", config=PLOT_CFG, key="alg_d2_coh")

            with c2_r:
                demo_opts = [t for t in ("CVA_1_1", "PD_23_3", "KOA_17_4", "HS_1_1") if t in set(df_steps["trial_id"])]
                sel_d2_tid = st.segmented_control(
                    "典型病例异常定位对照",
                    demo_opts,
                    default=demo_opts[0] if demo_opts else None,
                    required=True,
                    format_func=lambda x: SAMPLE_LABELS.get(x, x),
                    key="alg_d2_tid",
                ) or (demo_opts[0] if demo_opts else str(df_steps["trial_id"].iloc[0]))

                ts_d2 = df_steps[df_steps["trial_id"] == sel_d2_tid].sort_values("start_s")
                ts_str = ts_d2[ts_d2["bout"] != "转身段"]

                fig_trk = go.Figure()
                fig_trk.add_trace(
                    go.Scatter(x=ts_d2["mid_s"], y=ts_d2["step_time_s"], mode="lines+markers", name="实测步时", line=dict(color="#94A3B8", width=1.4), marker=dict(size=5.5, color="#64748B"))
                )
                fig_trk.add_trace(
                    go.Scatter(x=ts_str["mid_s"], y=ts_str["pdrkf_pred_s"], mode="lines", name="优化基准线", line=dict(color="#0F52BA", width=2.0))
                )
                old_pts = ts_str[ts_str["is_step_anomaly"]]
                new_pts = ts_str[ts_str["pdrkf_point_abn"]]
                new_seg = ts_str[ts_str["pdrkf_seg_abn"] & ~ts_str["pdrkf_point_abn"]]
                if not old_pts.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=old_pts["mid_s"], y=old_pts["step_time_s"], mode="markers", name="原方法报警", marker=dict(symbol="x", size=10, color="#EA580C", line=dict(width=2)))
                    )
                if not new_pts.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=new_pts["mid_s"], y=new_pts["step_time_s"], mode="markers", name="优化检出突变", marker=dict(symbol="diamond", size=10, color="#E11D48", line=dict(width=1.2, color="#FFFFFF")))
                    )
                if not new_seg.empty:
                    fig_trk.add_trace(
                        go.Scatter(x=new_seg["mid_s"], y=new_seg["step_time_s"], mode="markers", name="优化检出失稳段", marker=dict(symbol="square", size=9, color="#7C3AED", line=dict(width=1.2, color="#FFFFFF")))
                    )
                _style_fig(fig_trk, height=320, title=f"{sel_d2_tid} · 逐周期步时与异常标定对比")
                fig_trk.update_xaxes(title_text="时间 (s)")
                fig_trk.update_yaxes(title_text="步时 (s)")
                fig_trk.update_layout(
                    legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5),
                    margin=dict(l=48, r=16, t=44, b=84),
                )
                st.plotly_chart(fig_trk, width="stretch", config=PLOT_CFG, key="alg_d2_track")

            with st.expander("查看算法数学原理说明", expanded=False):
                cva_note = f"（{old_cva_r:.1f}% → {new_cva_r:.1f}%）" if (pd.notna(old_cva_r) and pd.notna(new_cva_r)) else ""
                hs_note = f"健康误报降 {(1 - new_hs_r / max(old_hs_r, 0.1)) * 100:.0f}%" if (pd.notna(old_hs_r) and pd.notna(new_hs_r)) else "显著压低健康误报"
                st.markdown(
                    '<div class="mp-grid">'
                    '<div class="mp-col mp-old">'
                    '<div class="mp-head"><span class="mp-title">原方法 · 试次单峰 MAD 阈值</span><span class="mp-tag mp-tag-old">基线</span></div>'
                    '<div class="mp-eq">'
                    '<div><i>Z<sub>k</sub></i> = <span class="mp-frac"><span class="mp-num">|<i>t<sub>k</sub></i> − med(<b>t</b>)|</span><span class="mp-den">1.4826 · MAD(<b>t</b>)</span></span> &gt; <i>τ</i></div>'
                    '<div>偏瘫双峰：MAD(<b>t</b>) ≈ <span class="mp-frac"><span class="mp-num">|<i>T</i><sub>L→R</sub> − <i>T</i><sub>R→L</sub>|</span><span class="mp-den">2</span></span> ≫ <i>σ</i><sub>noise</sub></div>'
                    '</div>'
                    '<ul>'
                    '<li><strong>双峰方差掩蔽</strong>：左右步混池算波动，偏瘫“长短脚”撑宽报警红线，反而掩盖真实卡顿（重度脑卒中检出率反低于健康组）。</li>'
                    '<li><strong>静态逐点、忽视丢包</strong>：易误报缓慢疲劳减速，漏检连续多步轻微失稳，且易把丢包计时抖动误判为异常。</li>'
                    '</ul></div>'
                    '<div class="mp-col mp-new">'
                    '<div class="mp-head"><span class="mp-title">优化方法 · 相位解耦鲁棒卡尔曼 + 持续片段检测</span><span class="mp-tag mp-tag-new">优化</span></div>'
                    '<div class="mp-eq">'
                    '<div><b>x</b><sub><i>k</i></sub> = <span class="mp-vec"><span><i>μ<sub>k</sub></i></span><span><i>δ<sub>k</sub></i></span></span>,&nbsp;&nbsp;<i>t<sub>k</sub></i> = <i>μ<sub>k</sub></i> + <i>s<sub>k</sub></i>&thinsp;<i>δ<sub>k</sub></i> + <i>ε<sub>k</sub></i>,&nbsp;&nbsp;Step SI(<i>k</i>) = <span class="mp-frac"><span class="mp-num">2|<i>δ<sub>k</sub></i>|</span><span class="mp-den"><i>μ<sub>k</sub></i></span></span> × 100%</div>'
                    '<div><i>R<sub>k</sub></i> = <i>σ</i><sub>0</sub><sup>2</sup>(1 + <i>γ</i>&thinsp;<i>p<sub>k</sub></i>),&nbsp;&nbsp;<i>w</i>(<i>z<sub>k</sub></i>) = (<i>c</i> / |<i>z<sub>k</sub></i>|)<sup>2</sup>&nbsp;(强离群降权) + 双边累积片段检测</div>'
                    '</div>'
                    '<ul>'
                    f'<li><strong>拆分步速与偏瘫偏置</strong>：独立追踪平均步时 <i>μ<sub>k</sub></i> 与左右半差 <i>δ<sub>k</sub></i>（<i>s<sub>k</sub></i> = ±1），破解偏瘫掩蔽{cva_note}，并输出动态 Step SI 曲线。</li>'
                    f'<li><strong>丢包容错 + 双层捕捉</strong>：丢包处 <i>p<sub>k</sub></i>=1 自动放宽方差，离群脉冲降权防拖偏基线，双边累积捕捉连续多步失稳，{hs_note}。</li>'
                    '</ul></div>'
                    '</div>',
                    unsafe_allow_html=True,
                )
        else:
            _card_head("节律异常检测算法对比", "当前数据缺少逐周期步态序列。")


# ==============================================================================
# TAB 1: 信号回看
# ==============================================================================
with tab1:
    with _card("t1_wave"):
        _card_head("多通道 IMU 波形回看", "切换典型病例，交互浏览多部位波形与自动标注的着地 / 离地事件")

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
            layer_labels = {
                "processed": "标准化对齐",
                "raw_LF": "左足原始",
                "raw_RF": "右足原始",
                "raw_LB": "腰背原始",
                "raw_HE": "头部原始",
            }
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
            _render_interactive_waveform(live_df, live_name, live_tid, df_ref_events, df_events, key_prefix="t1")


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
        st.info("当前数据缺少逐周期步态序列，请在上方「参数配置与外部数据」中切换内置数据集或上传步态事件表。")
    else:
        with _card("t2_rhythm"):
            _card_head("单次试次逐周期节律分析", "逐周期追踪步时与左右不对称变化，自动定位突发卡顿与持续失稳片段")

            all_tids = set(df_master["trial_id"])
            quick_opts = [t for t in ("CVA_1_1", "PD_23_3", "KOA_17_4", "HS_1_1") if t in all_tids]
            if quick_opts:
                st.segmented_control(
                    "典型试次快速定位",
                    quick_opts,
                    format_func=lambda x: SAMPLE_LABELS.get(x, x),
                    key="t2_quick",
                    on_change=_apply_quick_pick,
                )
            use_pdrkf = "pdrkf_is_anomaly" in df_steps.columns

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
            abn_col = "pdrkf_is_anomaly" if use_pdrkf else "is_step_anomaly"
            ctx_col = "pdrkf_context" if use_pdrkf else "anomaly_context"
            score_col = "pdrkf_z" if use_pdrkf else "mad_z"
            abn_steps = t_steps[t_steps[abn_col]] if not t_steps.empty else pd.DataFrame()

            tm1, tm2, tm3, tm4, tm5 = st.columns(5)
            tm1.metric("队列", str(t_info.get("cohort", "-")))
            tm2.metric("平均步频", f"{t_info.get('cadence_spm', np.nan):.1f} 步/分" if pd.notna(t_info.get("cadence_spm")) else "-")
            tm3.metric("步时变异 CV", f"{t_info.get('step_time_cv_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_time_cv_pct")) else "-")
            tm4.metric("左右不对称 SI", f"{t_info.get('step_si_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_si_pct")) else "-")
            tm5.metric("检出异常步", f"{len(abn_steps)} 步")

            if not t_steps.empty:
                sub2_title = "逐周期动态左右不对称度 Step SI (%)" if use_pdrkf else "瞬时步频 (步/分)"
                top_title = f"{sel_trial} · 逐周期步时与异常定位"
                fig_step = make_subplots(
                    rows=2,
                    cols=1,
                    shared_xaxes=True,
                    row_heights=[0.64, 0.36],
                    vertical_spacing=0.11,
                    subplot_titles=(top_title, sub2_title),
                )

                fig_step.add_trace(
                    go.Scatter(
                        x=t_steps["mid_s"],
                        y=t_steps["step_time_s"],
                        mode="lines+markers",
                        name="实测步时",
                        line=dict(color="#64748B", width=1.6),
                        marker=dict(size=6, color="#475569"),
                        customdata=np.stack([t_steps["pair"], t_steps["bout"], t_steps[score_col], t_steps[ctx_col]], axis=-1),
                        hovertemplate="t=%{x:.2f}s · 步时 %{y:.3f}s (%{customdata[0]})<br>阶段: %{customdata[1]} · %{customdata[3]}<extra></extra>",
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
                            name="预测基准",
                            line=dict(color="#0F52BA", width=2.2),
                        ),
                        row=1, col=1,
                    )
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
                fig_step.update_yaxes(title_text="步时 (s)", row=1, col=1)
                fig_step.update_yaxes(title_text="动态 SI (%)" if use_pdrkf else "步频 (步/分)", row=2, col=1)
                fig_step.update_xaxes(title_text="时间 (s)", row=2, col=1)
                for ann in fig_step.layout.annotations:
                    ann.font = dict(size=13, color="#1E293B")
                st.plotly_chart(fig_step, width="stretch", config=PLOT_CFG, key="t2_step_chart")

                st.markdown(
                    '<div class="legend-strip">'
                    '<span class="ls-item"><span class="vz-line" style="background:#64748B"></span>实测步时</span>'
                    '<span class="ls-item"><span class="vz-line" style="background:#0F52BA"></span>预测基准</span>'
                    '<span class="ls-sep">|</span>'
                    '<span class="ls-item"><span class="vz-diamond" style="background:#E11D48"></span>节律突变</span>'
                    '<span class="ls-item"><span class="vz-diamond" style="background:#7C3AED"></span>持续失稳</span>'
                    '<span class="ls-item"><span class="vz-diamond" style="background:#D97706"></span>转身边界</span>'
                    '<span class="ls-item"><span class="vz-diamond" style="background:#0284C7"></span>起止加减速</span>'
                    '<span class="ls-sep">|</span>'
                    '<span class="ls-item"><span class="vz-swatch" style="background:rgba(124,58,237,0.22)"></span>失稳段</span>'
                    '<span class="ls-item"><span class="vz-swatch" style="background:rgba(217,119,6,0.26)"></span>转身区</span>'
                    '<span class="ls-item"><span class="vz-swatch" style="background:rgba(148,163,184,0.30)"></span>静止区</span>'
                    '<span class="ls-sep">|</span>'
                    '<span class="ls-item"><span class="vz-line" style="background:#0D9488"></span>下图: 动态不对称度（越低越对称）</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

                if not abn_steps.empty:
                    if use_pdrkf:
                        show_cols = ["step_idx", "start_s", "end_s", "bout", "step_time_s", "pdrkf_pred_s", "pdrkf_anomaly_type", "pdrkf_context"]
                        rename_m = {
                            "step_idx": "步序号", "start_s": "起始 (s)", "end_s": "结束 (s)", "bout": "阶段",
                            "step_time_s": "步时 (s)", "pdrkf_pred_s": "预测基准 (s)",
                            "pdrkf_anomaly_type": "异常形态", "pdrkf_context": "异常归因",
                        }
                    else:
                        show_cols = ["step_idx", "start_s", "end_s", "bout", "step_time_s", "trial_step_median_s", "anomaly_context"]
                        rename_m = {
                            "step_idx": "步序号", "start_s": "起始 (s)", "end_s": "结束 (s)", "bout": "阶段",
                            "step_time_s": "步时 (s)", "trial_step_median_s": "中位数 (s)", "anomaly_context": "异常归因",
                        }
                    with st.expander(f"异常步明细（{len(abn_steps)} 步）", expanded=False):
                        st.dataframe(abn_steps[show_cols].rename(columns=rename_m), width="stretch", hide_index=True)

                if sel_trial in sample_trials and "processed" in sample_trials[sel_trial]:
                    with st.expander(f"展开 {sel_trial} 原始多通道波形", expanded=False):
                        sig_df = _cached_read_signal(str(sample_trials[sel_trial]["processed"]))
                        _render_interactive_waveform(sig_df, sample_trials[sel_trial]["processed"].name, sel_trial, df_ref_events, df_events, key_prefix="t2")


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

    if {"step_si_pct", "stride_si_pct"}.issubset(df_master.columns):
        _gap(0.6)
        with _card("t3_si"):
            cva_si = float(df_master[df_master["cohort"] == "CVA"]["step_si_pct"].mean()) if "CVA" in set(df_master["cohort"]) else np.nan
            hs_si = float(df_master[df_master["cohort"] == "HS"]["step_si_pct"].mean()) if "HS" in set(df_master["cohort"]) else np.nan
            _card_head(
                "左右步态对称性对比",
                "Step SI 反映左右脚交替步时差异，对偏瘫等单侧步态障碍最敏感",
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
                si_comp["指标"] = si_comp["指标"].map({"step_si_pct": "Step SI (左右步时)", "stride_si_pct": "Stride SI (同侧跨步)"})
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
                r2.metric("脑卒中 Step SI", f"{cva_si:.2f}%")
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
                                    "clinical_deficit_side": "受累侧",
                                    "step_si_pct": "Step SI (%)",
                                    "step_si_signed_pct": "有符号 SI (%)",
                                    "step_lr_mean_s": "L→R (s)",
                                    "step_rl_mean_s": "R→L (s)",
                                }
                            )
                        )
                        def_tbl["受累侧"] = def_tbl["受累侧"].map({"left": "左侧", "right": "右侧"}).fillna(def_tbl["受累侧"])
                        _sub("按临床受累侧拆分")
                        st.dataframe(def_tbl, width="stretch", hide_index=True)


# ==============================================================================
# TAB 4: 特殊片段分析
# ==============================================================================
with tab4:
    if df_qsum.empty or df_qlabels.empty:
        st.info("未检测到质量标记数据。")
    else:
        with _card("t4_seg"):
            st_miss, st_pl, st_turn, st_stat = st.tabs(["缺失异常", "丢包", "转身", "静止"])

            with st_miss:
                zero_rows = df_qlabels[df_qlabels["event_type"] == "sensor_zero"]
                part_sub = df_qsum[df_qsum["processed_partial_rows"] > 0].sort_values("processed_partial_rows", ascending=False)
                part_labels = df_qlabels[df_qlabels["event_type"] == "processed_partial"]

                mv1, mv2 = st.columns([1.15, 1.0], gap="medium")
                with mv1:
                    if not part_sub.empty:
                        coh_miss = (
                            part_sub.groupby("cohort", as_index=False)
                            .agg(
                                受影响试次数=("trial_id", "count"),
                                尾部空行总数=("processed_partial_rows", "sum"),
                                平均空行数=("processed_partial_rows", "mean"),
                            )
                        )
                        coh_miss["平均空行数"] = coh_miss["平均空行数"].round(1)
                        coh_miss["分组"] = coh_miss["cohort"].map(cohort_group).map(GROUP_ZH).fillna("其他")
                        fig_mc = px.bar(
                            coh_miss,
                            x="cohort",
                            y="受影响试次数",
                            color="分组",
                            text="受影响试次数",
                            category_orders={"cohort": cohort_order},
                            color_discrete_map=GROUP_ZH_COLORS,
                            hover_data={"尾部空行总数": ":,", "平均空行数": ":.1f", "分组": True},
                            labels={"cohort": "队列", "受影响试次数": "受影响试次数"},
                        )
                        fig_mc.update_traces(
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=12, color="#1E293B"),
                        )
                        _style_fig(fig_mc, height=370, title="各队列尾部部分缺失试次数（0 步态事件受影响）")
                        ymax_mc = max(10, int(coh_miss["受影响试次数"].max()))
                        fig_mc.update_yaxes(range=[0, ymax_mc * 1.18])
                        st.plotly_chart(fig_mc, width="stretch", config=PLOT_CFG, key="t4_miss_cohort")

                with mv2:
                    sensor_order = ["LF", "RF", "HE", "LB"]
                    sensor_names = {"LF": "左足 LF", "RF": "右足 RF", "HE": "头部 HE", "LB": "腰背 LB"}
                    part_sensor_cnt = {s: 0 for s in sensor_order}
                    if not part_labels.empty and "note" in part_labels.columns:
                        for note in part_labels["note"].dropna():
                            raw_blks = str(note).replace("missing blocks:", "").strip()
                            for blk in (b.strip() for b in raw_blks.split(",") if b.strip()):
                                if blk in part_sensor_cnt:
                                    part_sensor_cnt[blk] += 1
                    zero_sensor_cnt = {s: 0 for s in sensor_order}
                    if not zero_rows.empty and "sensor" in zero_rows.columns:
                        for s_code, cnt in zero_rows["sensor"].value_counts().items():
                            if str(s_code) in zero_sensor_cnt:
                                zero_sensor_cnt[str(s_code)] = int(cnt)

                    s_rows = []
                    for s in sensor_order:
                        s_rows.append({"传感器": sensor_names[s], "缺失类型": "尾部部分空列", "涉及试次数": part_sensor_cnt[s]})
                        s_rows.append({"传感器": sensor_names[s], "缺失类型": "全零断连", "涉及试次数": zero_sensor_cnt[s]})
                    df_ms = pd.DataFrame(s_rows)
                    fig_ms = px.bar(
                        df_ms,
                        x="传感器",
                        y="涉及试次数",
                        color="缺失类型",
                        barmode="group",
                        text="涉及试次数",
                        color_discrete_map={"尾部部分空列": "#1D4ED8", "全零断连": "#E11D48"},
                    )
                    fig_ms.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=12, color="#1E293B"),
                    )
                    _style_fig(fig_ms, height=370, title="缺失异常涉及传感器位置分布（尾部空列 vs 全零断连）")
                    ymax_ms = max(10, int(df_ms["涉及试次数"].max()))
                    fig_ms.update_yaxes(range=[0, ymax_ms * 1.18])
                    fig_ms.update_xaxes(title_text="")
                    st.plotly_chart(fig_ms, width="stretch", config=PLOT_CFG, key="t4_miss_sensor")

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
                            category_orders={"cohort": cohort_order},
                            color_discrete_sequence=["#1D4ED8", "#0D9488"],
                            labels={"cohort": "队列", "missing_samples": "缺失样本数", "device": "设备"},
                        )
                        _style_fig(fig_pl, height=350, title="各队列 × 设备丢包缺失样本数")
                        st.plotly_chart(fig_pl, width="stretch", config=PLOT_CFG, key="t4_pl_chart")
                with p2:
                    _sub("不同丢包等级下的步态指标")
                    abn_flag_col = "pdrkf_has_anomaly" if "pdrkf_has_anomaly" in df_master.columns else "has_step_anomaly"
                    pl_order = ["无丢包 (0)", "轻度 (1–50)", "中度 (51–300)", "重度 (>300)"]
                    pl_impact = (
                        df_master.groupby("packet_loss_level", observed=False)
                        .agg(
                            试次数=("trial_id", "count"),
                            步时CV均值=("step_time_cv_pct", "mean"),
                            Step_SI均值=("step_si_pct", "mean"),
                            异常步试次比=(abn_flag_col, lambda s: s.mean() * 100.0),
                        )
                    )
                    pl_idx = [lvl for lvl in pl_order if lvl in pl_impact.index] + [
                        lvl for lvl in pl_impact.index if lvl not in pl_order
                    ]
                    pl_impact = (
                        pl_impact.reindex(pl_idx)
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
                fig_st = px.histogram(
                    stat_rows,
                    x="duration_s",
                    nbins=40,
                    color="分组",
                    color_discrete_map=GROUP_ZH_COLORS,
                    labels={"duration_s": "静止时长 (s)"},
                )
                fig_st.add_vline(x=1.0, line_dash="dash", line_color="#94A3B8")
                _style_fig(fig_st, height=360, title="静止区间时长分布")
                fig_st.update_layout(barcornerradius=2, bargap=0.06)
                st.plotly_chart(fig_st, width="stretch", config=PLOT_CFG, key="t4_stat_hist")


# ==============================================================================
# TAB 5: 多传感器组合收益与识别评估
# ==============================================================================
with tab5:
    with _card("t5_unified"):
        ec1, _ec2 = st.columns([1.3, 1.7])
        with ec1:
            sel_task_label = st.selectbox("识别任务", list(TASK_MAP.keys()), index=2, key="t5_task")

        task_key = TASK_MAP[sel_task_label]
        cls_res = _run_cls(task_key)

        if cls_res.get("available"):
            ab_df = cls_res.get("ablation_df", pd.DataFrame())
            ho = cls_res.get("holdout", {})
            best_auc = float(ab_df["ROC-AUC (均值)"].iloc[-1]) if not ab_df.empty else np.nan
            d_auc5 = float(ab_df["相对单脚 ΔAUC"].iloc[-1]) if (not ab_df.empty and "相对单脚 ΔAUC" in ab_df.columns) else np.nan
            _card_head(
                "多传感器组合收益与受试者级识别评估",
                "梯度提升树（GBDT）融合动态节律特征 · 按受试者严格隔离，多试次概率聚合判别",
                stat=f"{best_auc:.3f}" if pd.notna(best_auc) else None,
                stat_label=f"5 折交叉验证聚合 AUC · {d_auc5:+.3f}" if pd.notna(d_auc5) else "5 折交叉验证聚合 AUC",
            )

            if ho.get("available"):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("留出测试聚合 AUC", f"{ho['auc']:.3f}")
                m2.metric("留出测试单试次 AUC", f"{ho['trial_auc']:.3f}")
                m3.metric("留出测试 F1", f"{ho['f1']:.3f}")
                m4.metric("留出测试准确率", f"{ho['accuracy']:.3f}")

            if not ab_df.empty:
                _gap(0.25)
                ab_plot = ab_df.copy()
                ab_plot["配置简称"] = ab_plot["传感器配置"].map(lambda x: ABLATION_SHORT.get(x, x))
                ab_plot = ab_plot.rename(
                    columns={"ROC-AUC (均值)": "受试者聚合 AUC", "F1-Score": "受试者 F1", "Accuracy": "受试者准确率"}
                )
                ab_melt = ab_plot.melt(
                    id_vars="配置简称",
                    value_vars=["受试者聚合 AUC", "受试者 F1", "受试者准确率"],
                    var_name="指标",
                    value_name="得分",
                )
                fig_ab = px.bar(
                    ab_melt,
                    x="配置简称",
                    y="得分",
                    color="指标",
                    barmode="group",
                    text_auto=".3f",
                    color_discrete_sequence=["#0F52BA", "#0D9488", "#A3B3C9"],
                    range_y=[max(0.4, float(ab_melt["得分"].min()) - 0.08), min(1.05, float(ab_melt["得分"].max()) + 0.06)],
                )
                fig_ab.update_traces(textposition="outside", textfont=dict(size=11.5, color="#334155"), cliponaxis=False)
                _style_fig(fig_ab, height=345, title="不同传感器配置识别性能对比（梯度提升树 · 5 折受试者聚合）")
                fig_ab.update_xaxes(title_text="", tickangle=0, tickfont=dict(size=13, color="#1E293B"))
                st.plotly_chart(fig_ab, width="stretch", config=PLOT_CFG, key="t5_ab_chart")

            if ho.get("available"):
                _gap(0.25)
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
                    _style_fig(fig_cm, height=330, title=f"测试集受试者混淆矩阵（共 {ho['test_subjects']} 人）", show_legend=False)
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
                                name=f"受试者聚合 ({ho['roc']['auc']:.3f})",
                                line=dict(color="#0F52BA", width=2.6, shape="hv"),
                                fill="tozeroy",
                                fillcolor="rgba(15, 82, 186, 0.08)",
                            )
                        )
                        if ho.get("trial_roc") is not None:
                            fig_roc.add_trace(
                                go.Scatter(
                                    x=ho["trial_roc"]["fpr"],
                                    y=ho["trial_roc"]["tpr"],
                                    mode="lines",
                                    name=f"单试次 ({ho['trial_roc']['auc']:.3f})",
                                    line=dict(color="#0D9488", width=1.8, dash="dot", shape="hv"),
                                )
                            )
                        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机基线", line=dict(dash="dash", color="#CBD5E1")))
                        _style_fig(fig_roc, height=330, title="ROC 曲线（受试者聚合 vs 单试次）")
                        fig_roc.update_xaxes(title_text="假阳性率 FPR")
                        fig_roc.update_yaxes(title_text="真阳性率 TPR")
                        fig_roc.update_layout(
                            legend=dict(x=0.97, y=0.05, xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.88)", font=dict(size=11)),
                            margin=dict(l=56, r=16, t=46, b=48),
                        )
                        st.plotly_chart(fig_roc, width="stretch", config=PLOT_CFG, key="t5_roc_chart")
                    elif ho.get("ovr_roc"):
                        fig_roc = go.Figure()
                        ovr_colors = ["#0D9488", "#2563EB", "#E11D48"]
                        for idx_c, item in enumerate(ho["ovr_roc"]):
                            fig_roc.add_trace(
                                go.Scatter(
                                    x=item["fpr"],
                                    y=item["tpr"],
                                    mode="lines",
                                    name=f"{item['label']} ({item['auc']:.3f})",
                                    line=dict(color=ovr_colors[idx_c % len(ovr_colors)], width=2.3, shape="hv"),
                                )
                            )
                        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机基线", line=dict(dash="dash", color="#CBD5E1")))
                        _style_fig(fig_roc, height=330, title="ROC 曲线（三分类 OvR 受试者聚合）")
                        fig_roc.update_xaxes(title_text="假阳性率 FPR")
                        fig_roc.update_yaxes(title_text="真阳性率 TPR")
                        fig_roc.update_layout(
                            legend=dict(x=0.97, y=0.05, xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.88)", font=dict(size=11)),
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
                    _style_fig(fig_imp, height=330, title="Top 10 关键步态特征", show_legend=False)
                    fig_imp.update_yaxes(title_text="")
                    fig_imp.update_xaxes(showgrid=True, gridcolor="#EEF2F6")
                    st.plotly_chart(fig_imp, width="stretch", config=PLOT_CFG, key="t5_imp_chart")

    _gap(0.55)
    with st.expander("双脚 + 腰背三 IMU 现场上传分析演示", expanded=False):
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
                else:
                    st.warning(f"{pf.name} 解析失败：{res.get('message', '格式不符合三 IMU 模板要求')}")

            if summary_rows:
                sum_df = pd.DataFrame(summary_rows)
                st.dataframe(sum_df, width="stretch", hide_index=True)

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
                    subplot_titles=(f"{sel_pname} · 腰背偏航角速度", "双足角速度与着地事件", "逐周期步时变化"),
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
                _style_fig(fig_p, height=580)
                fig_p.update_xaxes(title_text="时间 (s)", row=3, col=1)
                st.plotly_chart(fig_p, width="stretch", config=PLOT_CFG, key="t5_proto_chart")
