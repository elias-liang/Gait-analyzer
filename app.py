"""Multi-IMU Clinical Gait Visualization, Rhythm Anomaly & Evaluation System.

Streamlit web application integrating:
- Role A data audit, coordinate/unit checks, and 26,521 quality segment labels (`handoff_roleA/`).
- Role B gait event detection & temporal metrics (`gait_events.csv`, `trial_metrics.csv`, `subject_metrics.csv`).
- Step-level rhythm anomaly detection, bilateral Step/Stride SI, subject-wise evaluation,
  nested multi-sensor ablation, live raw/processed IMU inspection, and 3-IMU prototype workflow.
"""

from __future__ import annotations

import json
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

# ================= 1. 页面基础配置 =================
st.set_page_config(
    page_title="Multi-IMU 步态可视化与异常片段提示系统",
    page_icon="🦶",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetricValue"] {font-size: 1.55rem;}
    .banner-note {
        background: #f0f6ff;
        border-left: 4px solid #2563eb;
        padding: 0.7rem 1rem;
        border-radius: 0.35rem;
        margin-bottom: 0.8rem;
        font-size: 0.92rem;
        color: #1e293b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🦶 Multi-IMU 步态可视化、异常片段提示与多传感器评估系统")
st.caption(
    "基于公开多 IMU 临床步态数据集（Clinical Gait Signals, 260 名受试者 / 1,356 次试次 / 100 Hz），"
    "完整覆盖数据审计与单位对齐、步态事件与双脚对称性、试次内节律异常片段提示、受试者级评估、特殊片段分析与多传感器收益对比。"
)


# ================= 2. 缓存加载与计算封装 =================
@st.cache_data(show_spinner="正在加载 Clinical Gait Signals 全量审计、质量标记与步态事件数据...")
def _cached_default_bundle() -> dict[str, Any]:
    return load_base_bundle()


@st.cache_data(show_spinner="正在执行受试者级划分交叉验证与多传感器消融评估...")
def _cached_classification(
    df_master: pd.DataFrame,
    task: str,
    model_type: str,
    split_seed: int,
    test_split: float,
) -> dict[str, Any]:
    _ = (split_seed, test_split)  # included in cache key to sync with holdout split column
    return run_subject_split_classification(df_master, task=task, model_type=model_type, n_splits=5)


@st.cache_data(show_spinner="正在计算步态事件一致性与误差统计...")
def _cached_event_eval(
    df_master: pd.DataFrame,
    df_events: pd.DataFrame,
    df_ref_events: pd.DataFrame,
    tol_s: float,
) -> dict[str, Any]:
    return evaluate_event_detection_consistency(df_master, df_events, df_ref_events, tol_s=tol_s)


# ================= 3. 侧边栏：数据来源与全局参数 =================
st.sidebar.header("📂 数据来源与扩展上传")
data_mode = st.sidebar.radio(
    "主数据集模式",
    ["项目内置完整数据（Role A + Role B）", "自定义外部 CSV 导入"],
)

file_trial = file_events = file_compare = file_ref_events = file_lb_features = None
file_raw_upload = None

if data_mode == "自定义外部 CSV 导入":
    st.sidebar.info("上传外部步态表即可直接运行分析（自动适配 UTF-8 / GBK 与逗号/制表符）。")
    file_trial = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv", "txt"])
    file_events = st.sidebar.file_uploader("2. 步态事件表 Events (CSV, 可选)", type=["csv", "txt"])
    file_compare = st.sidebar.file_uploader("3. 传感器组合对比表 (CSV, 可选)", type=["csv", "txt"])
else:
    with st.sidebar.expander("➕ 可选：上传补充信号/参考文件", expanded=False):
        file_raw_upload = st.file_uploader(
            "原始/预处理 IMU 波形 (*_processed_data.txt / *_raw_data_*.txt / CSV)",
            type=["txt", "csv"],
            key="sidebar_raw_imu",
        )
        file_ref_events = st.file_uploader(
            "参考事件表 reference_events.csv（用于毫秒级 MAE/RMSE/F1）",
            type=["csv"],
            key="sidebar_ref_ev",
        )
        file_lb_features = st.file_uploader(
            "腰背特征表 lb_trunk_features.csv（解锁完整 LF+RF+LB 消融）",
            type=["csv"],
            key="sidebar_lb_feat",
        )
        file_compare = st.file_uploader(
            "外部传感器对比表 (CSV)",
            type=["csv"],
            key="sidebar_compare",
        )

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 异常检测与划分参数")
mad_slider = st.sidebar.slider(
    "节律异常阈值 (MAD 倍数)",
    min_value=1.5,
    max_value=4.5,
    value=2.5,
    step=0.1,
    help="用于试次内逐周期步时异常片段检测及受试者内跨试次异常判定（下限保护 0.03s 避免 10ms 量化噪声误报）。",
)
split_slider = st.sidebar.slider(
    "按受试者划分测试集比例",
    min_value=0.10,
    max_value=0.40,
    value=0.20,
    step=0.05,
    help="严格按 subject_id 整组划分训练/测试受试者，确保同一受试者的所有试次不同时出现在训练集与测试集。",
)
seed_input = st.sidebar.number_input("随机划分种子 (Seed)", min_value=0, max_value=9999, value=42, step=1)

# ================= 4. 加载主数据包 =================
if data_mode == "自定义外部 CSV 导入":
    if file_trial is None:
        st.warning("⚠️ 请先在左侧上传“1. Trial 步态指标表 (CSV)”以启动分析，或切回“项目内置完整数据”。")
        st.stop()
    bundle = load_base_bundle(
        file_trial=file_trial,
        file_events=file_events,
        file_compare=file_compare,
    )
else:
    if any(x is not None for x in (file_compare, file_ref_events, file_lb_features)):
        bundle = load_base_bundle(
            file_compare=file_compare,
            file_ref_events=file_ref_events,
            file_lb_features=file_lb_features,
        )
    else:
        bundle = _cached_default_bundle()

if bundle.get("status") != "success":
    st.error(f"❌ 数据加载失败：{bundle.get('message', '未知错误')}")
    st.stop()

dyn = apply_anomaly_and_split(bundle, mad_threshold=mad_slider, test_split=split_slider, seed=int(seed_input))
df_master: pd.DataFrame = dyn["master"]
df_steps: pd.DataFrame = dyn["steps"]
df_events: pd.DataFrame = bundle["events"]
df_qlabels: pd.DataFrame = bundle["quality_labels"]
df_qsum: pd.DataFrame = bundle["quality_summary"]
df_qcohort: pd.DataFrame = bundle["quality_by_cohort"]
reports: dict[str, Any] = bundle["reports"]

# ================= 5. 顶部参考标注声明 + 核心 KPI =================
st.markdown(
    """
    <div class="banner-note">
    <b>📌 数据与参考标注来源声明：</b>
    本系统主数据来自公开多 IMU 数据集 <b>Clinical Gait Signals</b>（Voisard et al., <i>Scientific Data</i> 2025；4 传感器 HE/LB/LF/RF，100 Hz）。
    其中官方 <code>meta.json</code> 的步态事件/转身边界及 <code>gaitmap</code>（<code>filtered_rampp</code>, Küderle et al., 2024）输出均属于<b>算法参考标注（非光学动捕/测力台金标准）</b>，所有事件评估指标均表示为“与算法参考标注的一致性”。
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("独立 Trial 数", f"{len(df_master):,}", help="已修正左右脚长表合并口径，每行对应 1 次独立步行试次")
k2.metric("受试者总数", f"{df_master['subject_id'].nunique():,} 人", help="覆盖 8 个队列：HS / HOA / KOA / ACL / CVA / PD / CIPN / RIL")
n_step_abn = int(df_steps["is_step_anomaly"].sum()) if not df_steps.empty else 0
n_steady_abn = int((df_steps["anomaly_context"] == "稳态直行节律突变").sum()) if not df_steps.empty else 0
k3.metric(
    "检出节律突变步数",
    f"{n_step_abn:,} 步",
    delta=f"其中稳态直行 {n_steady_abn:,} 步",
    delta_color="off",
    help=f"在 {len(df_steps):,} 个直行步态周期中，按 MAD > {mad_slider:.1f}× 检出",
)
k4.metric(
    "训练集受试者",
    f"{len(dyn['train_subjects'])} 人",
    help=f"包含 {dyn['train_trials']} 次独立 Trial（严格按 subject_id 分组，零泄漏）",
)
k5.metric(
    "测试集受试者",
    f"{len(dyn['test_subjects'])} 人",
    help=f"包含 {dyn['test_trials']} 次独立 Trial（测试集受试者与训练集交集为 0）",
)

# ================= 6. 七大核心功能标签页 =================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "📡 数据审计与原始信号回看",
        "🔍 试次内节律与异常片段",
        "📊 步态参数与双脚对称性",
        "🧪 特殊片段分析（四类）",
        "🎯 受试者级模型与事件评估",
        "⚖️ 多传感器收益与三IMU原型",
        "📋 数据明细与导出",
    ]
)


# ==============================================================================
# TAB 1: 数据审计、单位检查、时间对齐与原始多通道 IMU 波形回看（基础 1 + 基础 3）
# ==============================================================================
with tab1:
    st.subheader("1. 全数据集完整性审计、单位检查与多传感器坐标系校验（Role A 实测）")

    audit_sum = reports.get("audit", {}).get("summary", {})
    empty_proc = reports.get("empty", {}).get("processed_summary", {})
    unit_rep = reports.get("unit", {})
    zero_rep = reports.get("zero", {})

    if audit_sum:
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("数据文件总数", f"{audit_sum.get('file_count', 9492):,}", help="5424 raw + 1356 processed + 1356 meta + 1356 plot")
        a2.metric("统一采样率", "100.0 Hz", help="全部 1356 个 trial 均已验证 freq = 100.0 Hz")
        a3.metric("加速度 / 角速度单位", "m/s² · rad/s", help="raw 与 processed 均已核验；注意角速度是 rad/s 而非 deg/s")
        a4.metric(
            "raw 静立偏置异常",
            f"{unit_rep.get('abnormal_count', 106)} / 5424",
            help="raw 前 2s 加速度模长超出 8.5–11.5 m/s²（HE 12、RF 85、LF 9）；processed FreeAcc/Gyr 均已校正近 0",
        )
        a5.metric(
            "全零传感器 / 尾部空值",
            f"{len(zero_rep.get('hits', []))} / {empty_proc.get('files_with_bad_rows', 419)}",
            help="RIL_12_1..5 头部 HE 全零；419 个 processed 文件末尾存在官方合并尾部空列（全部在末次事件之后）",
        )

        with st.expander("📐 单位、时间对齐与 raw vs processed 坐标系核查要点（点击展开）", expanded=False):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown(
                    """
                    **关键时间对齐与同步发现（`docs/dataset_audit.md` & `units_and_frames.md`）：**
                    - **XSens（569 trial）**：`PacketCounter` 为 16 位整数且起点任意，**11 个 trial（44 个文件）在 65535 处发生回绕**（如 `HS_28_2` 约 8.8 s 回绕）；去回绕后 23 个 trial 的 4 传感器起点相差 1–31 样本（最大 0.31 s），154 个 trial 终点相差 >10 样本 → **不能直接按行号对齐，必须用 `align_raw_sensors()` 去回绕对齐或使用官方 processed 网格**。
                    - **TechnoConcept（787 trial）**：浮点计数从 0 开始、无丢包（0%）、无回绕。
                    - **processed 网格**：统一重排至 0 基 100 Hz 规则网格，8 阶 14 Hz Butterworth 低通滤波 + 去重力/零偏校正；419 个文件末尾存在 6,507 行部分传感器 NaN（占 0.16%，**0 个事件落入空值尾部**）。
                    """
                )
            with c_right:
                frame_tbl = pd.DataFrame(
                    [
                        {"层级": "raw (`*_raw_data_{S}.txt`)", "坐标系": "设备/佩戴原始坐标系（随设备/trial 变化）", "适用场景": "单位审计、丢包检测、全零检测、静立检测"},
                        {"层级": "processed (`*_processed_data.txt`)", "坐标系": "官方每试次轴交换标准化（头/腰 X 向下 +9.6 m/s²，足部 Z 向上 +8.0 m/s²）", "适用场景": "步态事件检测（LF/RF Gyr_Y）、腰背转身 yaw（LB Gyr_X）、左右对称性"},
                    ]
                )
                st.dataframe(frame_tbl, width="stretch", hide_index=True)
                if unit_rep.get("abnormal"):
                    ab_df = pd.DataFrame(unit_rep["abnormal"])
                    st.caption(f"raw 前 2s 静立模长异常抽样（共 {len(ab_df)} 条，主要集中于 RF=85、HE=12、LF=9，已在 processed FreeAcc 校正）：")
                    st.dataframe(ab_df[["trial_id", "cohort", "sensor", "acc_norm_mean", "acc_norm_std"]].head(6), width="stretch", hide_index=True)
    else:
        st.info("当前为外部 CSV 模式；上传原始/预处理 IMU 波形文件后，下方将自动执行实时单位检查、时间对齐与多通道显示。")

    st.markdown("---")
    st.subheader("2. 多通道原始 / 预处理 IMU 信号交互回看与实时检测")

    # Determine available live IMU signal sources (uploaded file or local sample_trials/)
    sample_trials: dict[str, dict[str, Path]] = bundle.get("sample_trials", {})
    live_df = pd.DataFrame()
    live_name = ""
    live_trial_id = None
    live_meta: dict[str, Any] = {}

    src_col1, src_col2 = st.columns([2, 3])
    with src_col1:
        local_upload = st.file_uploader(
            "上传单个 IMU 文件立即交互回看（支持 `*_processed_data.txt`、`*_raw_data_*.txt` 或任意多通道 CSV）",
            type=["txt", "csv"],
            key="tab1_live_imu_uploader",
        )
    active_upload = local_upload or file_raw_upload

    with src_col2:
        if active_upload is not None:
            live_df = read_tabular_flexible(active_upload)
            live_name = getattr(active_upload, "name", "uploaded_imu.csv")
            # Try inferring trial_id from filename (e.g. HS_1_1_processed_data.txt)
            for suf in ("_processed_data.txt", "_processed_data.csv", "_raw_data_LF.txt", "_raw_data_RF.txt", "_raw_data_LB.txt", "_raw_data_HE.txt"):
                if live_name.endswith(suf):
                    live_trial_id = live_name.removesuffix(suf)
                    break
            st.success(f"已载入实时上传信号：`{live_name}`（{len(live_df):,} 行 × {len(live_df.columns)} 列）")
        elif sample_trials:
            sel_sample = st.selectbox("或选择仓库内置的样例试次波形（`sample_trials/`）：", sorted(sample_trials.keys()))
            sfiles = sample_trials[sel_sample]
            file_choices = [k for k in sfiles.keys() if k != "meta"]
            sel_layer = st.radio("选择信号层级", file_choices, horizontal=True)
            live_df = read_tabular_flexible(sfiles[sel_layer])
            live_name = sfiles[sel_layer].name
            live_trial_id = sel_sample
            if "meta" in sfiles:
                try:
                    live_meta = json.loads(sfiles["meta"].read_text(encoding="utf-8"))
                except Exception:
                    live_meta = {}
        else:
            st.info(
                "当前仓库暂未打包体积较大的原始 `.txt` 波形文件（可在上方直接拖拽上传任意 Clinical Gait Signals 的 "
                "`*_processed_data.txt` / `*_raw_data_*.txt` 或自采 CSV 立即交互回看；或运行 `scripts/extract_dataset_extras.py` "
                "自动拷贝 6 个代表性样例至 `sample_trials/`）。下方已内嵌展示 Role A 实测生成的 8 张多通道实景图。"
            )

    if not live_df.empty:
        insp = inspect_imu_signal(live_df, default_fs=100.0, filename=live_name)
        st.markdown(f"**时间轴与对齐诊断：** {insp['time_note']}")

        u_col, s_col = st.columns([1.2, 1.0])
        with u_col:
            st.markdown("**自动单位与标定检查表**")
            if not insp["unit_checks"].empty:
                st.dataframe(insp["unit_checks"], width="stretch", hide_index=True)
        with s_col:
            st.markdown("**自动检出的特殊片段（丢包 / 缺失 / 全零 / 静止 / 腰背转身）**")
            if not insp["segments"].empty:
                st.dataframe(insp["segments"], width="stretch", hide_index=True)
            else:
                st.success("未检出丢包、缺失或全零异常片段。")

        # Interactive multi-channel Plotly waveform with zoom window & overlays
        sg = insp["sensor_groups"]
        avail_sensors = list(sg.keys())
        t_sec = insp["t_sec"]
        if avail_sensors:
            ctl1, ctl2, ctl3, ctl4 = st.columns([1.5, 1.2, 1.5, 1.2])
            with ctl1:
                chosen_sensors = st.multiselect("选择显示传感器", avail_sensors, default=avail_sensors[: min(4, len(avail_sensors))])
            with ctl2:
                sig_kind = st.selectbox("通道类型", ["Gyr", "Acc", "FreeAcc", "Mag"])
            with ctl3:
                t_max = float(t_sec[-1]) if len(t_sec) > 1 else 1.0
                t_win = st.slider("回看时间窗口 (s)", 0.0, max(0.5, round(t_max, 2)), (0.0, max(0.5, round(t_max, 2))), step=0.1)
            with ctl4:
                run_live_det = st.checkbox("叠加内置足部事件检测", value=True)

            if chosen_sensors:
                # Subsample only if extremely long (>15,000 points in window) to keep browser silky
                win_mask = (t_sec >= t_win[0]) & (t_sec <= t_win[1])
                t_sub = t_sec[win_mask]
                df_sub = live_df.loc[win_mask]

                fig_wave = make_subplots(
                    rows=len(chosen_sensors),
                    cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.06,
                    subplot_titles=[f"{s} — {sig_kind}" for s in chosen_sensors],
                )
                axis_colors = ["#2563eb", "#f97316", "#10b981", "#8b5cf6"]

                for r_idx, s in enumerate(chosen_sensors, 1):
                    cols_to_plot = sg[s].get(sig_kind, [])
                    if not cols_to_plot:
                        # Fallback to Gyr or Acc if selected kind missing on this sensor
                        cols_to_plot = sg[s].get("Gyr") or sg[s].get("Acc") or []
                    for c_i, col in enumerate(cols_to_plot):
                        y_vals = pd.to_numeric(df_sub[col], errors="coerce").to_numpy(dtype=float)
                        fig_wave.add_trace(
                            go.Scatter(
                                x=t_sub,
                                y=y_vals,
                                mode="lines",
                                name=col,
                                line=dict(color=axis_colors[c_i % len(axis_colors)], width=1.4),
                            ),
                            row=r_idx,
                            col=1,
                        )

                    # Overlay detected special segments as shaded rectangles
                    if not insp["segments"].empty:
                        seg_colors = {
                            "转身 (uturn_lumbar)": "rgba(245, 158, 11, 0.22)",
                            "静止 (stationary)": "rgba(148, 163, 184, 0.20)",
                            "丢包 (packet_loss)": "rgba(168, 85, 247, 0.25)",
                            "部分缺失 (missing/partial)": "rgba(239, 68, 68, 0.22)",
                        }
                        for _, srow in insp["segments"].iterrows():
                            s0, s1 = float(srow["起始时间(s)"]), float(srow["结束时间(s)"])
                            if s1 < t_win[0] or s0 > t_win[1]:
                                continue
                            col_rgba = seg_colors.get(srow["片段类型"], "rgba(100,116,139,0.15)")
                            fig_wave.add_vrect(
                                x0=max(s0, t_win[0]),
                                x1=min(s1, t_win[1]),
                                fillcolor=col_rgba,
                                line_width=0,
                                row=r_idx,
                                col=1,
                            )

                    # Overlay detected IC/TC on foot sensors
                    if run_live_det and s in ("LF", "RF") and sg[s].get("Gyr"):
                        gcols = sg[s]["Gyr"]
                        sag_col = next((c for c in gcols if c.lower().endswith("_y")), gcols[0])
                        det_ev = detect_foot_events_gyro(t_sec, pd.to_numeric(live_df[sag_col], errors="coerce").to_numpy(dtype=float), fs=insp["fs"])
                        for ic_t in det_ev["ic_s"]:
                            if t_win[0] <= ic_t <= t_win[1]:
                                fig_wave.add_vline(x=ic_t, line_color="#16a34a", line_width=1, opacity=0.55, row=r_idx, col=1)
                        for tc_t in det_ev["tc_s"]:
                            if t_win[0] <= tc_t <= t_win[1]:
                                fig_wave.add_vline(x=tc_t, line_color="#dc2626", line_width=1, line_dash="dot", opacity=0.45, row=r_idx, col=1)

                fig_wave.update_layout(
                    height=max(320, 230 * len(chosen_sensors)),
                    margin=dict(l=40, r=20, t=40, b=40),
                    xaxis_title="真实时间 t_sec (s)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_wave, width="stretch")

                # If live_trial_id matches gait_events.csv or meta.json, compute instant MAE/RMSE/F1!
                if run_live_det and live_trial_id and not df_events.empty:
                    ev_match = df_events[df_events["trial_id"] == live_trial_id]
                    if not ev_match.empty:
                        live_eval_rows = []
                        for foot_code, side_name in (("LF", "left"), ("RF", "right")):
                            if foot_code not in sg or not sg[foot_code].get("Gyr"):
                                continue
                            gcols = sg[foot_code]["Gyr"]
                            sag_col = next((c for c in gcols if c.lower().endswith("_y")), gcols[0])
                            det_ev = detect_foot_events_gyro(t_sec, pd.to_numeric(live_df[sag_col], errors="coerce").to_numpy(dtype=float), fs=insp["fs"])
                            for etype, key in (("initial_contact", "ic_s"), ("terminal_contact", "tc_s")):
                                ref_t = ev_match[(ev_match["foot"] == side_name) & (ev_match["event_type"] == etype)]["timestamp_s"].to_numpy(dtype=float)
                                if ref_t.size:
                                    res = evaluate_event_timestamps(det_ev[key], ref_t, tol_s=0.10)
                                    live_eval_rows.append(
                                        {
                                            "试次": live_trial_id,
                                            "足别": side_name,
                                            "事件": etype,
                                            "参考数": res["n_ref"],
                                            "检出数": res["n_pred"],
                                            "匹配数": res["n_matched"],
                                            "F1": res["f1"],
                                            "MAE (ms)": res["mae_ms"],
                                            "RMSE (ms)": res["rmse_ms"],
                                        }
                                    )
                        if live_eval_rows:
                            st.markdown(f"**实时足部陀螺事件检测 vs `gait_events.csv` 算法参考一致性（容差 ±100 ms）：**")
                            st.dataframe(pd.DataFrame(live_eval_rows), width="stretch", hide_index=True)

    # Role A verified multi-channel example figures gallery
    ex_figs = bundle.get("example_figures", [])
    if ex_figs:
        st.markdown("---")
        st.subheader("3. 典型场景多通道实测波形图库（Role A 原始/对齐验证）")
        fig_titles = [f["title"] for f in ex_figs]
        sel_fig_title = st.selectbox("选择典型实测案例查看多传感器波形：", fig_titles)
        chosen_fig = next(f for f in ex_figs if f["title"] == sel_fig_title)
        st.info(chosen_fig["description"])
        st.image(chosen_fig["path"], width="stretch")


# ==============================================================================
# TAB 2: 试次内步态节律与异常片段提示（基础 2 + 基础 3 核心）
# ==============================================================================
with tab2:
    st.subheader("1. 单次试次（Trial）步态节律时间序列与异常片段提示")

    if df_steps.empty:
        st.warning("当前数据缺少 `gait_events.csv`，仅能展示下方 Trial 汇总级趋势。")
    else:
        # Quick jump buttons for typical interesting cases
        st.caption("快捷跳转典型试次，或通过下方队列/受试者/试次下拉框定位任意 1,356 次试次：")
        qcol1, qcol2, qcol3, qcol4 = st.columns(4)
        quick_tid = None
        if qcol1.button("🟢 健康基准 (HS_1_1)", width="stretch"):
            quick_tid = "HS_1_1"
        if qcol2.button("🔴 稳态异常最多试次", width="stretch"):
            steady_cnt = df_steps[df_steps["anomaly_context"] == "稳态直行节律突变"].groupby("trial_id").size()
            if not steady_cnt.empty:
                quick_tid = str(steady_cnt.idxmax())
        if qcol3.button("🟣 重度丢包 (KOA_17_4)", width="stretch"):
            quick_tid = "KOA_17_4" if "KOA_17_4" in set(df_master["trial_id"]) else None
        if qcol4.button("🟠 高不对称脑卒中 (CVA)", width="stretch"):
            cva_sub = df_master[df_master["cohort"] == "CVA"].dropna(subset=["step_si_pct"])
            if not cva_sub.empty:
                quick_tid = str(cva_sub.sort_values("step_si_pct", ascending=False).iloc[0]["trial_id"])

        if quick_tid and quick_tid in set(df_master["trial_id"]):
            st.session_state["selected_trial_id"] = quick_tid

        # Cascading Cohort -> Subject -> Trial selectors
        cohorts_avail = sorted(df_master["cohort"].dropna().astype(str).unique().tolist())
        default_tid = st.session_state.get("selected_trial_id", "PD_23_3" if "PD_23_3" in set(df_master["trial_id"]) else str(df_master["trial_id"].iloc[0]))
        default_row = df_master[df_master["trial_id"] == default_tid].iloc[0]

        sel_c1, sel_c2, sel_c3 = st.columns(3)
        with sel_c1:
            def_coh_idx = cohorts_avail.index(str(default_row["cohort"])) if str(default_row["cohort"]) in cohorts_avail else 0
            sel_cohort = st.selectbox(
                "选择临床队列 (Cohort)",
                cohorts_avail,
                index=def_coh_idx,
                format_func=lambda c: COHORT_LABELS.get(c, c),
            )
        sub_options = sorted(df_master[df_master["cohort"] == sel_cohort]["subject_id"].unique().tolist())
        with sel_c2:
            def_sub_idx = sub_options.index(str(default_row["subject_id"])) if str(default_row["subject_id"]) in sub_options else 0
            sel_subject = st.selectbox("选择受试者 (Subject ID)", sub_options, index=def_sub_idx)
        trial_options = sorted(df_master[df_master["subject_id"] == sel_subject]["trial_id"].unique().tolist())
        with sel_c3:
            def_tid_idx = trial_options.index(default_tid) if default_tid in trial_options else 0
            sel_trial = st.selectbox("选择试次 (Trial ID)", trial_options, index=def_tid_idx)
        st.session_state["selected_trial_id"] = sel_trial

        t_info = df_master[df_master["trial_id"] == sel_trial].iloc[0]
        t_steps = df_steps[df_steps["trial_id"] == sel_trial].sort_values("start_s")
        t_qlabels = df_qlabels[df_qlabels["trial_id"] == sel_trial] if not df_qlabels.empty else pd.DataFrame()

        # Trial header metrics
        tm1, tm2, tm3, tm4, tm5 = st.columns(5)
        tm1.metric("队列 / 设备", f"{t_info.get('cohort', '-')}", help=f"设备：{t_info.get('device', '未知')} | 病理：{t_info.get('pathology', '-')}")
        tm2.metric("平均步频", f"{t_info.get('cadence_spm', np.nan):.1f} 步/分" if pd.notna(t_info.get("cadence_spm")) else "-")
        tm3.metric("步时 CV / Step SI", f"{t_info.get('step_time_cv_pct', np.nan):.1f}% / {t_info.get('step_si_pct', np.nan):.1f}%" if pd.notna(t_info.get("step_si_pct")) else "-")
        tm4.metric("转身用时", f"{t_info.get('uturn_duration_s', np.nan):.2f} s" if pd.notna(t_info.get("uturn_duration_s")) else "-")
        tm5.metric("丢包缺失样本", f"{int(t_info.get('missing_samples_total', 0))} 帧" if pd.notna(t_info.get("missing_samples_total")) else "0 帧")

        # Interactive step-time & cadence timeline with quality overlays
        if not t_steps.empty:
            fig_step = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                row_heights=[0.65, 0.35],
                vertical_spacing=0.07,
                subplot_titles=(
                    f"{sel_trial} 逐周期步时变化与异常片段高亮（MAD 阈值 = {mad_slider:.1f}×）",
                    "瞬时步频变化（steps/min）",
                ),
            )

            med_val = float(t_steps["trial_step_median_s"].iloc[0])
            eff_scale = max(float(t_steps["trial_step_mad_s"].iloc[0]), 0.03)
            upper_thr = med_val + mad_slider * eff_scale
            lower_thr = max(0.0, med_val - mad_slider * eff_scale)

            # Normal step series line
            fig_step.add_trace(
                go.Scatter(
                    x=t_steps["mid_s"],
                    y=t_steps["step_time_s"],
                    mode="lines+markers",
                    name="逐周期步时 (s)",
                    line=dict(color="#2563eb", width=2),
                    marker=dict(size=6, color="#2563eb"),
                    customdata=np.stack([t_steps["pair"], t_steps["bout"], t_steps["mad_z"], t_steps["anomaly_context"]], axis=-1),
                    hovertemplate="时刻 %{x:.2f}s<br>步时 %{y:.3f}s (%{customdata[0]})<br>阶段: %{customdata[1]}<br>MAD偏离: %{customdata[2]}×<br>状态: %{customdata[3]}<extra></extra>",
                ),
                row=1,
                col=1,
            )

            # Median & MAD threshold lines
            fig_step.add_hline(y=med_val, line_dash="dash", line_color="#64748b", annotation_text=f"直行中位数 {med_val:.3f}s", row=1, col=1)
            fig_step.add_hline(y=upper_thr, line_dash="dot", line_color="#ef4444", opacity=0.6, row=1, col=1)
            fig_step.add_hline(y=lower_thr, line_dash="dot", line_color="#ef4444", opacity=0.6, row=1, col=1)

            # Highlight anomalous steps by context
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
                        name=f"异常：{ctx_name}",
                        marker=dict(size=11, color=ctx_palette.get(ctx_name, "#ef4444"), symbol="diamond", line=dict(width=1, color="white")),
                    ),
                    row=1,
                    col=1,
                )

            # Instantaneous cadence
            fig_step.add_trace(
                go.Scatter(
                    x=t_steps["mid_s"],
                    y=t_steps["inst_cadence_spm"],
                    mode="lines+markers",
                    name="瞬时步频",
                    line=dict(color="#0d9488", width=1.8),
                    marker=dict(size=5),
                    showlegend=False,
                ),
                row=2,
                col=1,
            )

            # Overlay Role A quality segments (uturn, stationary, packet_loss) on BOTH subplots
            if not t_qlabels.empty:
                for etype, rgba, lbl in (
                    ("uturn", "rgba(245, 158, 11, 0.24)", "U-turn 转身"),
                    ("stationary", "rgba(148, 163, 184, 0.20)", "静止段"),
                ):
                    for _, qrow in t_qlabels[t_qlabels["event_type"] == etype].iterrows():
                        for r_i in (1, 2):
                            fig_step.add_vrect(
                                x0=float(qrow["start_time_s"]),
                                x1=float(qrow["end_time_s"]),
                                fillcolor=rgba,
                                line_width=0,
                                annotation_text=lbl if r_i == 1 else None,
                                annotation_position="top left",
                                row=r_i,
                                col=1,
                            )
                # Packet-loss markers along top if present (cap display to avoid clutter on extreme trials)
                pl_sub = t_qlabels[t_qlabels["event_type"] == "packet_loss"].head(80)
                for _, qrow in pl_sub.iterrows():
                    fig_step.add_vrect(
                        x0=float(qrow["start_time_s"]),
                        x1=max(float(qrow["end_time_s"]), float(qrow["start_time_s"]) + 0.04),
                        fillcolor="rgba(147, 51, 234, 0.14)",
                        line_width=0,
                        row=1,
                        col=1,
                    )

            fig_step.update_layout(
                height=520,
                margin=dict(l=40, r=20, t=45, b=40),
                xaxis2_title="真实时间 t_sec (s)",
                yaxis_title="步时 (s)",
                yaxis2_title="步频 (步/分)",
                legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
            )
            st.plotly_chart(fig_step, width="stretch")

            # Anomaly segment prompt table for this trial
            if not abn_steps.empty:
                st.markdown(f"**🚨 该试次检出 {len(abn_steps)} 个节律异常步态片段（支持对照时间窗回看原始波形）：**")
                show_cols = ["step_idx", "start_s", "end_s", "pair", "bout", "step_time_s", "trial_step_median_s", "mad_z", "anomaly_context"]
                st.dataframe(
                    abn_steps[show_cols].rename(
                        columns={
                            "step_idx": "步序号",
                            "start_s": "起始时间(s)",
                            "end_s": "结束时间(s)",
                            "pair": "交替方向",
                            "bout": "步行阶段",
                            "step_time_s": "步时(s)",
                            "trial_step_median_s": "直行中位数(s)",
                            "mad_z": "MAD偏离倍数",
                            "anomaly_context": "异常归因提示",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.success(f"当前阈值（MAD > {mad_slider:.1f}×）下，试次 `{sel_trial}` 直行步态节律平稳，未检出显著异常步。")

            # Auto-link matching Role A figure if this trial has one!
            matching_figs = [f for f in bundle.get("example_figures", []) if f["filename"].startswith(sel_trial + "_")]
            if matching_figs:
                with st.expander(f"🖼️ 直接回看 `{sel_trial}` 对应的多传感器原始/对齐波形图（{len(matching_figs)} 张）", expanded=False):
                    for mf in matching_figs:
                        st.markdown(f"**{mf['title']}** — {mf['description']}")
                        st.image(mf["path"], width="stretch")

    st.markdown("---")
    st.subheader("2. 受试者跨试次步态稳定性 & 全局异常归因分布")
    c_t1, c_t2 = st.columns([1.3, 1.0])
    with c_t1:
        sub_df = df_master[df_master["subject_id"] == sel_subject].sort_values("trial_id") if not df_steps.empty else df_master.head(60)
        target_col = bundle.get("target_col") or "step_time_mean_s"
        if target_col in sub_df.columns:
            fig_sub = go.Figure()
            fig_sub.add_trace(
                go.Scatter(
                    x=sub_df["trial_id"],
                    y=sub_df[target_col],
                    mode="lines+markers",
                    name="试次平均步时",
                    line=dict(color="#2563eb", width=2),
                    marker=dict(size=8),
                )
            )
            abn_tr = sub_df[sub_df["is_trial_anomaly"]]
            if not abn_tr.empty:
                fig_sub.add_trace(
                    go.Scatter(
                        x=abn_tr["trial_id"],
                        y=abn_tr[target_col],
                        mode="markers",
                        name="受试者内异常试次",
                        marker=dict(color="#ef4444", size=12, symbol="x"),
                    )
                )
            fig_sub.update_layout(
                title=f"受试者 {sel_subject if not df_steps.empty else 'ALL'} 跨试次平均步时趋势（已去重：1 点 = 1 独立 Trial）",
                xaxis_title="Trial ID",
                yaxis_title="平均步时 (s)",
                height=360,
            )
            st.plotly_chart(fig_sub, width="stretch")

    with c_t2:
        if not df_steps.empty:
            abn_all = df_steps[df_steps["is_step_anomaly"]]
            if not abn_all.empty:
                ctx_counts = abn_all["anomaly_context"].value_counts().reset_index()
                ctx_counts.columns = ["异常归因类型", "步数"]
                fig_ctx = px.bar(
                    ctx_counts,
                    x="步数",
                    y="异常归因类型",
                    orientation="h",
                    color="异常归因类型",
                    title=f"全量 1,356 试次异常步态归因分布（共 {len(abn_all):,} 步）",
                )
                fig_ctx.update_layout(height=360, showlegend=False)
                st.plotly_chart(fig_ctx, width="stretch")
                st.caption("区分“起止加减速/转身边界/丢包干扰”与“稳态直行节律突变”，避免将正常启停或传输缺口误报为临床异常。")


# ==============================================================================
# TAB 3: 步态时空参数与双脚时间对称性（基础 2 完整版）
# ==============================================================================
with tab3:
    st.subheader("1. 八大临床队列步态核心时空参数分布")

    metric_choices = {
        "步频 cadence_spm (步/分)": "cadence_spm",
        "平均步时 step_time_mean_s (s)": "step_time_mean_s",
        "步时变异性 step_time_cv_pct (%)": "step_time_cv_pct",
        "平均跨步时间 stride_time_mean_s (s)": "stride_time_mean_s",
        "跨步变异性 stride_time_cv_pct (%)": "stride_time_cv_pct",
        "双脚独立步时对称性 Step SI (%)": "step_si_pct",
        "跨步时间对称性 Stride SI (%)": "stride_si_pct",
    }
    avail_metrics = {k: v for k, v in metric_choices.items() if v in df_master.columns}
    sel_metric_label = st.selectbox("选择要对比的步态指标：", list(avail_metrics.keys()))
    sel_metric_col = avail_metrics[sel_metric_label]

    cohort_order = [c for c in ("HS", "ACL", "HOA", "KOA", "CIPN", "PD", "RIL", "CVA") if c in set(df_master["cohort"])]
    fig_box = px.box(
        df_master,
        x="cohort",
        y=sel_metric_col,
        color="group",
        category_orders={"cohort": cohort_order},
        points="outliers",
        title=f"各临床队列 {sel_metric_label} 分布对比（N = {len(df_master):,} 次独立 Trial）",
        labels={"cohort": "临床队列", sel_metric_col: sel_metric_label, "group": "分组"},
    )
    fig_box.update_layout(height=420)
    st.plotly_chart(fig_box, width="stretch")

    # Cohort summary table
    agg_cols = [c for c in ("cadence_spm", "step_time_mean_s", "step_time_cv_pct", "stride_time_mean_s", "stride_time_cv_pct", "step_si_pct", "stride_si_pct", "alternation_pct") if c in df_master.columns]
    coh_summary = (
        df_master.groupby("cohort")
        .agg(
            受试者数=("subject_id", "nunique"),
            试次数=("trial_id", "count"),
            **{c: (c, "mean") for c in agg_cols},
        )
        .reindex(cohort_order)
        .reset_index()
        .round(2)
    )
    st.dataframe(coh_summary, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("2. 左右脚时间对称性深度对比：为何 Step SI（L→R vs R→L）比 Stride SI 更敏感？")
    if {"step_si_pct", "stride_si_pct"}.issubset(df_master.columns):
        s_left, s_right = st.columns([1.3, 1.0])
        with s_left:
            si_comp = (
                df_master.groupby("cohort")[["step_si_pct", "stride_si_pct"]]
                .mean()
                .reindex(cohort_order)
                .reset_index()
                .melt(id_vars="cohort", var_name="指标类型", value_name="对称性指数 SI (%)")
            )
            si_comp["指标类型"] = si_comp["指标类型"].map(
                {"step_si_pct": "双脚独立步时对称性 Step SI (L→R vs R→L)", "stride_si_pct": "跨步时间对称性 Stride SI (左跨步 vs 右跨步)"}
            )
            fig_si = px.bar(
                si_comp,
                x="cohort",
                y="对称性指数 SI (%)",
                color="指标类型",
                barmode="group",
                title="Step SI vs Stride SI 跨队列均值对比（>10% 常提示明显步态不对称）",
                color_discrete_sequence=["#ef4444", "#3b82f6"],
            )
            fig_si.add_hline(y=10.0, line_dash="dash", line_color="#991b1b", annotation_text="10% 不对称参考线")
            fig_si.update_layout(height=390, legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_si, width="stretch")

        with s_right:
            n_step_gt10 = int((df_master["step_si_pct"] > 10.0).sum())
            n_stride_gt10 = int((df_master["stride_si_pct"] > 10.0).sum())
            cva_si = float(df_master[df_master["cohort"] == "CVA"]["step_si_pct"].mean()) if "CVA" in set(df_master["cohort"]) else np.nan
            hs_si = float(df_master[df_master["cohort"] == "HS"]["step_si_pct"].mean()) if "HS" in set(df_master["cohort"]) else np.nan
            st.markdown(
                f"""
                **生物力学机制与实测发现：**
                - 稳态步行中，左跨步时间 = $(L\\to R) + (R\\to L)$，右跨步时间 = $(R\\to L) + (L\\to R)$，两者数学上几乎抵消单侧跛行，导致全量 `Stride SI > 10%` 仅 **{n_stride_gt10}** 次试次（均值 ~1.3%）。
                - 从 `gait_events.csv` 直接拆解异侧步时计算的 **Step SI（L→R vs R→L）** 则灵敏暴露单侧不对称：全量 `Step SI > 10%` 达 **{n_step_gt10}** 次试次（{n_step_gt10 / len(df_master) * 100:.1f}%），其中脑卒中偏瘫队列 `CVA` 均值达 **{cva_si:.2f}%**（健康对照 `HS` 为 **{hs_si:.2f}%**，近 3 倍差距）。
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
                    st.caption("临床标注缺损侧（`clinical_deficit_side`）与有符号步时对称性对照：")
                    st.dataframe(def_tbl, width="stretch", hide_index=True)


# ==============================================================================
# TAB 4: 特殊片段分别分析（缺失 / 丢包 / 转身 / 静止，基础 4 后半）
# ==============================================================================
with tab4:
    st.subheader("四类特殊片段专题分析（基于 Role A 26,521 条全量质量标记）")

    if df_qsum.empty or df_qlabels.empty:
        st.warning("未检测到 `handoff_roleA/data/processed/quality/` 质量标记表。")
    else:
        ev_cnts = df_qlabels["event_type"].value_counts().to_dict()
        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("丢包区间 (packet_loss)", f"{ev_cnts.get('packet_loss', 0):,}", help="全部来自 XSens（569 试次，40,719 缺失样本，缺失率 0.703%）")
        q2.metric("静止区间 (stationary)", f"{ev_cnts.get('stationary', 0):,}", help="1,297 个试次检出，59 个试次无 ≥0.5s 静止段")
        q3.metric("转身区间 (uturn)", f"{ev_cnts.get('uturn', 0):,}", help="全部 1,356 次试次均有 180° 折返（0.76–17.99 s）")
        q4.metric("尾部部分缺失 (partial)", f"{ev_cnts.get('processed_partial', 0):,}", help="419 个 processed 文件末尾共 6,507 行（0.16%），0 事件落入")
        q5.metric("全零传感器 (sensor_zero)", f"{ev_cnts.get('sensor_zero', 0):,}", help="RIL_12_1..5 头部 HE 全零；脚/腰通道不受影响")

        st_miss, st_pl, st_turn, st_stat = st.tabs(["① 缺失与传感器异常", "② 丢包分析与影响", "③ 转身片段分析", "④ 静止片段分析"])

        with st_miss:
            m1, m2 = st.columns(2)
            with m1:
                st.markdown("**A. 全零断连传感器（`sensor_zero`）**")
                zero_rows = df_qlabels[df_qlabels["event_type"] == "sensor_zero"]
                st.dataframe(
                    zero_rows[["trial_id", "cohort", "sensor", "start_sample", "end_sample", "duration_s", "note"]],
                    width="stretch",
                    hide_index=True,
                )
                st.caption("处理规则：涉及头部稳定性/头-腰协调分析时必须排除 `RIL_12_1..5`；双脚/腰背分析可保留。")
            with m2:
                st.markdown("**B. processed 尾部部分传感器空值（`processed_partial`）**")
                part_sub = df_qsum[df_qsum["processed_partial_rows"] > 0].sort_values("processed_partial_rows", ascending=False)
                st.dataframe(
                    part_sub[["trial_id", "cohort", "device", "processed_partial_rows", "processed_rows"]].head(12),
                    width="stretch",
                    hide_index=True,
                )
                st.caption("全部 419 个试次的尾部空列均位于最后一次步态事件和 U-turn 之后（事件落入数 = 0），属官方合并对齐尾部留白而非下载损坏。")

        with st_pl:
            p1, p2 = st.columns([1.2, 1.0])
            with p1:
                if not df_qcohort.empty:
                    fig_pl_dev = px.bar(
                        df_qcohort,
                        x="cohort",
                        y="missing_samples",
                        color="device",
                        barmode="group",
                        title="各队列 × 设备丢包缺失样本总数（XSens 0.703% vs TechnoConcept 0%）",
                    )
                    fig_pl_dev.update_layout(height=360)
                    st.plotly_chart(fig_pl_dev, width="stretch")
            with p2:
                st.markdown("**丢包严重程度对步态变异性与事件检出的影响：**")
                pl_impact = (
                    df_master.groupby("packet_loss_level", observed=False)
                    .agg(
                        试次数=("trial_id", "count"),
                        步时CV均值=("step_time_cv_pct", "mean"),
                        步时SI均值=("step_si_pct", "mean"),
                        异常步比例=("has_step_anomaly", lambda s: s.mean() * 100.0),
                        TC_IC检出比=("left_tc_ic_ratio_pct", "mean"),
                    )
                    .round(2)
                    .reset_index()
                )
                st.dataframe(pl_impact, width="stretch", hide_index=True)
                st.caption("Top 10 高缺失试次（如 KOA_17_3=1195、KOA_17_4=936 帧）：建议在事件评估时对 `missing_samples_total > 300` 单独分层报告。")

            top_pl = df_qsum.sort_values("missing_samples_total", ascending=False).head(15)
            with st.expander("查看丢包最严重的 Top 15 试次清单"):
                st.dataframe(
                    top_pl[["trial_id", "cohort", "device", "missing_samples_total", "n_packet_loss_intervals", "processed_rows"]],
                    width="stretch",
                    hide_index=True,
                )

        with st_turn:
            t1, t2 = st.columns([1.15, 1.0])
            with t1:
                fig_turn = px.box(
                    df_master,
                    x="cohort",
                    y="uturn_duration_s",
                    color="group",
                    category_orders={"cohort": cohort_order},
                    title="各队列 180° 转身用时分布（HS 均值 2.09 s vs CVA 均值 4.32 s）",
                    labels={"uturn_duration_s": "转身用时 (s)", "cohort": "临床队列"},
                )
                fig_turn.update_layout(height=380)
                st.plotly_chart(fig_turn, width="stretch")
            with t2:
                fig_ts = px.scatter(
                    df_master,
                    x="uturn_duration_s",
                    y="step_time_cv_pct",
                    color="group",
                    opacity=0.6,
                    hover_data=["trial_id", "cohort", "cadence_spm", "step_si_pct"],
                    title="转身用时 vs 直行步时变异性 CV (%)（Spearman ρ = +0.474, p < 10⁻⁷⁶）",
                    labels={"uturn_duration_s": "转身用时 (s)", "step_time_cv_pct": "步时变异性 CV (%)"},
                )
                fig_ts.update_layout(height=380)
                st.plotly_chart(fig_ts, width="stretch")
            st.caption("注：Role B 在计算直行步频/步时/CV 时严格在 U-turn 边界处切分去程与返程，避免将转身段跨步错误混入直行节律指标。")

        with st_stat:
            stat_rows = df_qlabels[df_qlabels["event_type"] == "stationary"]
            s1, s2 = st.columns([1.2, 1.0])
            with s1:
                fig_st = px.histogram(
                    stat_rows,
                    x="duration_s",
                    nbins=40,
                    color="group",
                    title=f"静止区间时长分布（共 {len(stat_rows):,} 段；472 段 < 1.0 s）",
                    labels={"duration_s": "静止持续时长 (s)"},
                )
                fig_st.add_vline(x=1.0, line_dash="dash", line_color="#dc2626", annotation_text="1.0 s 站立段参考线")
                fig_st.update_layout(height=360)
                st.plotly_chart(fig_st, width="stretch")
            with s2:
                zero_stat = df_qsum[df_qsum["n_stationary_intervals"] == 0]
                st.markdown(
                    f"""
                    **静止片段检测规则与边界说明（`quality.py`）：**
                    - 基于 `LB / LF / RF`（排除易晃动的头部 `HE`）的 `FreeAcc < 1.0 m/s²` 且 `Gyr < 0.5 rad/s`（5 帧滚动 ≥ 80%，持续 ≥ 0.5 s）。
                    - **无静止段试次**：共 **{len(zero_stat)}** 个试次未检出 ≥0.5 s 静立段（占比 {len(zero_stat)/len(df_qsum)*100:.1f}%），主要原因包括记录开始即起步，或帕金森/卒中患者静立时伴随轻微震颤/晃动导致被切碎或漏检。
                    """
                )
                st.dataframe(
                    zero_stat.groupby("cohort").size().reset_index(name="无静止段试次数"),
                    width="stretch",
                    hide_index=True,
                )


# ==============================================================================
# TAB 5: 受试者级划分与模型 / 事件评估报告（基础 4 前半）
# ==============================================================================
with tab5:
    st.subheader("1. 按受试者严格划分的分类模型评估（零受试者数据泄漏）")

    ec1, ec2 = st.columns([1.5, 1.0])
    task_map = {
        "健康对照 (HS) vs 病理步态 (Ortho + Neuro)": "healthy_vs_pathological",
        "健康对照 (HS) vs 脑卒中 (CVA)": "healthy_vs_cva",
        "健康对照 (HS) vs 帕金森病 (PD)": "healthy_vs_pd",
        "三分类：健康 (healthy) vs 骨科 (ortho) vs 神经科 (neuro)": "three_group",
    }
    with ec1:
        sel_task_label = st.selectbox("选择评估分类任务：", list(task_map.keys()))
    with ec2:
        sel_model_label = st.radio("选择分类器：", ["RandomForest（随机森林）", "LogisticRegression（逻辑回归）"], horizontal=True)

    task_key = task_map[sel_task_label]
    model_key = "rf" if sel_model_label.startswith("Random") else "logreg"
    cls_res = _cached_classification(df_master, task_key, model_key, int(seed_input), float(split_slider))

    if not cls_res.get("available"):
        st.warning(cls_res.get("message", "当前数据不支持受试者级分类评估。"))
    else:
        ho = cls_res["holdout"]
        if ho.get("available"):
            st.caption(
                f"当前 Holdout 留出测试集（使用特征集：`{ho['config_used']}`）："
                f"训练集 **{ho['train_subjects']} 人（{ho['train_trials']} 试次）** → "
                f"测试集 **{ho['test_subjects']} 人（{ho['test_trials']} 试次）**，无任何受试者重叠。"
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("测试集 ROC-AUC", f"{ho['auc']:.4f}")
            m2.metric("测试集 F1-Score", f"{ho['f1']:.4f}")
            m3.metric("Precision", f"{ho['precision']:.4f}")
            m4.metric("Recall", f"{ho['recall']:.4f}")
            m5.metric("Accuracy", f"{ho['accuracy']:.4f}")

            p_left, p_mid, p_right = st.columns([1.0, 1.0, 1.1])
            with p_left:
                cm = ho["cm"]
                cnames = ho["class_names"]
                fig_cm = px.imshow(
                    cm,
                    x=cnames,
                    y=cnames,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    labels=dict(x="模型预测", y="真实标签", color="试次数"),
                    title="测试集混淆矩阵",
                )
                fig_cm.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_cm, width="stretch")

            with p_mid:
                if ho.get("roc") is not None:
                    fig_roc = go.Figure()
                    fig_roc.add_trace(
                        go.Scatter(
                            x=ho["roc"]["fpr"],
                            y=ho["roc"]["tpr"],
                            mode="lines",
                            name=f"ROC (AUC = {ho['roc']['auc']:.3f})",
                            line=dict(color="#2563eb", width=2.5),
                        )
                    )
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="随机基准", line=dict(dash="dash", color="#94a3b8")))
                    fig_roc.update_layout(
                        title="受试者级测试集 ROC 曲线",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        height=340,
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    st.plotly_chart(fig_roc, width="stretch")
                else:
                    st.markdown("**Top 特征重要性**")
                    st.dataframe(ho["feature_importance"].head(10), width="stretch", hide_index=True)

            with p_right:
                fig_imp = px.bar(
                    ho["feature_importance"].head(10).iloc[::-1],
                    x="重要性",
                    y="特征",
                    orientation="h",
                    title="Top 10 特征重要性",
                    color_discrete_sequence=["#0d9488"],
                )
                fig_imp.update_layout(height=340, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_imp, width="stretch")

            if not ho["subgroup_df"].empty:
                with st.expander("📊 按数据质量（丢包等级 / 静止段）与临床队列拆解测试集准确率", expanded=True):
                    st.dataframe(ho["subgroup_df"], width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("2. 步态事件检测一致性与误差评估（注明算法参考标注来源）")
    st.info(
        "**参考标注来源说明**：`gait_events.csv` 由 `gait_outputs_final/gait_events.py` 使用 `gaitmap`（`FilteredRamppEventDetection`）"
        "并以官方 `meta.json` 的 `heel_strike` 作为步周期种子生成（`source = gaitmap_reference_hs_seeded`）；"
        "`meta.json` 中的 `leftGaitEvents / rightGaitEvents` 亦为数据集官方算法生成标注，**均非光学动作捕捉/测力台金标准**。"
    )

    tol_ms = st.slider("时间戳匹配容差窗口 (ms)（载入 reference_events.csv 时生效）", 30, 200, 100, 10)
    ev_eval = _cached_event_eval(df_master, df_events, bundle.get("ref_events", pd.DataFrame()), tol_ms / 1000.0)

    if ev_eval.get("available"):
        es = ev_eval["summary"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("评估试次总量", f"{es['n_trials']:,}")
        e2.metric("IC 检出覆盖率（相对 N-1 步周期）", f"{es['ic_coverage_mean_pct']:.2f}%")
        e3.metric("TC / IC 平均检出比", f"{es['tc_ic_ratio_mean_pct']:.2f}%", help="受单位/坐标系差异影响，TC 检出率显著低于 IC")
        e4.metric("TC 严重漏检试次 (<25%)", f"{es['low_tc_trials']} 次", help="如 HS_1_1 仅检出 1 个 TC，暴露算法跨数据集边界")

        ec_l, ec_r = st.columns(2)
        with ec_l:
            st.markdown("**按采集设备分层（XSens vs TechnoConcept）**")
            st.dataframe(ev_eval["by_device"], width="stretch", hide_index=True)
        with ec_r:
            st.markdown("**按丢包严重程度分层**")
            st.dataframe(ev_eval["by_packet_loss"], width="stretch", hide_index=True)

        st.warning(
            "**关键工程发现（可穿戴算法迁移边界）**：尽管 `IC` 覆盖率高达 **99.83%**，但 `TC`（足趾离地）检出率在 XSens 仅 **65.2%**、"
            "在较快步速的 `HS` / `ACL` 队列仅 **56%–59%**。核查 `gait_events.py` 可知，Clinical Gait Signals 的角速度单位为 **rad/s** 且经每试次轴标准化，"
            "直接输入面向 `deg/s` 及 Nilspod 坐标系的 `gaitmap` `FilteredRamppEventDetection` 会引发 `TC` 阈值偏高漏检——这正是题目强调“单位检查与坐标系验证”的典型实证。"
        )

    if not ev_eval.get("timestamp_eval", pd.DataFrame()).empty:
        st.success("✅ 已载入 `reference_events.csv` —— 以下为全量毫秒级事件时间戳一致性误差（vs `meta.json` 算法参考）：")
        st.dataframe(ev_eval["timestamp_eval"], width="stretch", hide_index=True)
    else:
        st.caption(
            "💡 如需展示全量 1,356 试次的毫秒级 IC/TC MAE/RMSE/F1，请在本地原始数据集目录运行 "
            "`python scripts/extract_dataset_extras.py --data-root <DATASET_DIR>` 并在侧边栏上传生成的 `data_extras/reference_events.csv`（或直接提交到仓库）。"
        )


# ==============================================================================
# TAB 6: 多传感器组合收益对比（进阶 1） + 三 IMU 原型与转身-躯干-节律关联（进阶 2）
# ==============================================================================
with tab6:
    st.subheader("1. 【进阶要求 1】多传感器组合收益对比（5-Fold 受试者级 GroupKFold 消融实验）")

    if cls_res.get("available") and not cls_res["ablation_df"].empty:
        ab_df = cls_res["ablation_df"]
        col_ab1, col_ab2 = st.columns([1.25, 1.0])
        with col_ab1:
            st.dataframe(ab_df, width="stretch", hide_index=True)
        with col_ab2:
            ab_melt = ab_df.melt(
                id_vars="传感器配置",
                value_vars=["ROC-AUC (均值)", "F1-Score", "Accuracy"],
                var_name="指标",
                value_name="得分",
            )
            fig_ab = px.bar(
                ab_melt,
                x="传感器配置",
                y="得分",
                color="指标",
                barmode="group",
                title=f"严格 5-Fold GroupKFold 多传感器收益对比（{sel_task_label}）",
                range_y=[max(0.4, float(ab_melt["得分"].min()) - 0.08), min(1.0, float(ab_melt["得分"].max()) + 0.05)],
            )
            fig_ab.update_layout(height=360, legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig_ab, width="stretch")

        if not cls_res.get("has_lb_features"):
            st.info(
                "📌 当前消融实验已基于仓库实测数据完成 **单脚 (LF) vs 单脚 (RF) vs 双脚 (LF+RF) vs 双脚+转身/静立上下文** 4 档严格受试者交叉验证。"
                "在本地运行 `python scripts/extract_dataset_extras.py --data-root <DATASET_DIR>` 生成约 250 KB 的 `data_extras/lb_trunk_features.csv` 后，"
                "此处将自动解锁第 5 档 **双脚 + 腰背 IMU 运动学特征 (LF + RF + LB)** 完整对比！"
            )

        st.markdown(
            """
            **传感器增配收益与边界结论：**
            - **单脚 IMU 的能力与上限**：在固定距离（10m 折返）步行协议中，单脚跨步周期、变异性及总步数已能较好区分正常与显著偏慢的病理步态（5-Fold ROC-AUC ~0.82），但**完全无法观测双脚不对称性**，且在单侧受损患者身上佩戴于健侧 vs 患侧存在信息盲区。
            - **升级至双脚 IMU（LF + RF）的收益**：解锁了异侧步时对称指数 **Step SI（L→R vs R→L）** 与左右交替率，F1 与 ROC-AUC 均获提升，且在脑卒中（CVA）等单侧偏瘫步态识别中具备不可替代的临床解释力。
            - **加入转身/腰背信息（+ Turn / LB）的收益**：捕获了直行之外的**转身用时与躯干控制能力**（如 `CVA` 转身 4.32 s vs `HS` 2.09 s），进一步推高跨受试者泛化 AUC 与 F1；但对于仅表现为轻度节律波动、无明显转身障碍的队列，继续堆叠传感器（如头部 `HE`，还易受转头和断连影响）的边际收益会趋于收敛。
            """
        )

    if not bundle["compare"].empty:
        st.markdown("**已上传的外部传感器组合对比表：**")
        st.dataframe(bundle["compare"], width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("2. 【进阶要求 2】转身用时、躯干运动幅度与步态节律变化的定量关联")

    corr_df = compute_turning_rhythm_correlations(df_master)
    if not corr_df.empty:
        c_corr1, c_corr2 = st.columns([1.15, 1.0])
        with c_corr1:
            st.markdown("**全量 1,356 试次定量相关性检验（Spearman & Pearson）**")
            st.dataframe(corr_df, width="stretch", hide_index=True)
        with c_corr2:
            y_opt = st.selectbox(
                "选择节律关联散点 Y 轴：",
                [c for c in ("step_time_cv_pct", "cadence_spm", "step_si_pct", "pre_post_turn_shift_pct") if c in df_master.columns],
                key="tab6_corr_y",
            )
            x_opts = ["uturn_duration_s"] + [c for c in ("lb_acc_rms_m_s2", "lb_gyr_rms_rad_s", "lb_uturn_yaw_peak_rad_s") if c in df_master.columns]
            x_opt = st.selectbox("选择转身/躯干指标 X 轴：", x_opts, key="tab6_corr_x")
            fig_rel = px.scatter(
                df_master,
                x=x_opt,
                y=y_opt,
                color="cohort",
                opacity=0.6,
                hover_data=["trial_id", "subject_id"],
                title=f"{x_opt} vs {y_opt} 跨队列关联分布",
            )
            fig_rel.update_layout(height=360)
            st.plotly_chart(fig_rel, width="stretch")

    st.markdown("---")
    st.subheader("3. 【进阶要求 2】双脚 + 腰背三 IMU 自采原型分析与重复测量工作台")
    st.markdown(
        "上传自采的三 IMU（`LF` 左脚 + `RF` 右脚 + `LB` 腰背）平地步行与转身重复测量 CSV/TXT（可一次上传多次重复试次），"
        "系统将自动完成**单位与时间对齐检查 → 腰背偏航角速度转身检测 → 躯干运动幅度（Acc/Gyr RMS）与双足节律变化计算 → 重复测量一致性评估 → 生成带原始曲线支撑的分析报告**。"
    )

    p_c1, p_c2 = st.columns([1.8, 1.0])
    with p_c1:
        proto_files = st.file_uploader(
            "上传 1 个或多个三 IMU 自采原型试次文件（CSV / TXT）",
            type=["csv", "txt"],
            accept_multiple_files=True,
            key="prototype_uploader",
        )
    with p_c2:
        proto_fs = st.number_input("自采传感器名义采样率 (Hz)", min_value=20.0, max_value=500.0, value=100.0, step=10.0)
        st.download_button(
            "📥 下载三 IMU 标准字段模板 (CSV)",
            make_prototype_template_csv().encode("utf-8-sig"),
            "three_imu_prototype_template.csv",
            "text/csv",
            width="stretch",
        )

    if proto_files:
        proto_results = []
        summary_rows = []
        for pf in proto_files:
            pdf = read_tabular_flexible(pf)
            res = analyze_prototype_trial(pdf, trial_name=pf.name, default_fs=float(proto_fs))
            if res["status"] == "success":
                proto_results.append((pf.name, pdf, res))
                summary_rows.append(res["summary"])

        if summary_rows:
            sum_df = pd.DataFrame(summary_rows)
            st.markdown("**多次重复测量汇总表**")
            st.dataframe(sum_df, width="stretch", hide_index=True)

            if len(sum_df) >= 2:
                st.markdown("**重复测量一致性（均值 ± 标准差 & 试次间 CV%）**")
                rep_cols = [c for c in ("平均步频(步/分)", "直行步时均值(s)", "步时变异CV(%)", "左右步时对称SI(%)", "转身用时(s)", "躯干Acc_RMS(m/s²)", "躯干Gyr_RMS(rad/s)") if c in sum_df.columns]
                rep_rows = []
                for c in rep_cols:
                    vals = pd.to_numeric(sum_df[c], errors="coerce").dropna()
                    if len(vals) >= 2:
                        m, sd = float(vals.mean()), float(vals.std(ddof=1))
                        rep_rows.append({"指标": c, "试次数": len(vals), "均值": round(m, 3), "标准差 SD": round(sd, 3), "重复测量 CV(%)": round(sd / m * 100.0, 2) if m != 0 else np.nan})
                if rep_rows:
                    st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)

            # Inspect one selected prototype trial's raw curves + step rhythm + auto-generated report
            sel_pname = st.selectbox("选择单个自采试次查看原始曲线与自动说明：", [x[0] for x in proto_results])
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
                subplot_titles=(
                    f"{sel_pname} — 腰背 (LB) 偏航角速度与转身区间",
                    "双足 (LF / RF) 矢状面角速度与检出 IC 事件",
                    "逐周期步时变化（对比直行去程 / 转身段 / 直行返程）",
                ),
            )
            if turn_info.get("available"):
                fig_p.add_trace(
                    go.Scatter(x=t_p, y=turn_info["yaw_lp_rad_s"], mode="lines", name=f"LB 偏航角速度 ({turn_info['yaw_col']})", line=dict(color="#d97706", width=2)),
                    row=1,
                    col=1,
                )
            for foot_code, color in (("LF", "#2563eb"), ("RF", "#10b981")):
                fev = sel_pres["foot_events"].get(foot_code)
                if fev:
                    ch = fev["channel"]
                    fig_p.add_trace(
                        go.Scatter(x=t_p, y=pd.to_numeric(sel_pdf[ch], errors="coerce"), mode="lines", name=f"{foot_code} ({ch})", line=dict(color=color, width=1.4)),
                        row=2,
                        col=1,
                    )
                    for ic_t in fev["ic_s"]:
                        fig_p.add_vline(x=ic_t, line_color=color, line_width=0.9, opacity=0.45, row=2, col=1)
            if not p_steps.empty:
                fig_p.add_trace(
                    go.Scatter(x=p_steps["mid_s"], y=p_steps["step_time_s"], mode="lines+markers", name="步时 (s)", line=dict(color="#ef4444", width=2)),
                    row=3,
                    col=1,
                )
            if turn_info.get("available") and not turn_info["turns"].empty:
                for _, tr in turn_info["turns"].iterrows():
                    for r_i in (1, 2, 3):
                        fig_p.add_vrect(x0=float(tr["起始时间(s)"]), x1=float(tr["结束时间(s)"]), fillcolor="rgba(245,158,11,0.22)", line_width=0, row=r_i, col=1)
            fig_p.update_layout(height=680, xaxis3_title="时间 t_sec (s)", margin=dict(l=40, r=20, t=45, b=40))
            st.plotly_chart(fig_p, width="stretch")

            # Auto-generated curve-backed interpretation report
            ps = sel_pres["summary"]
            md_report = (
                f"# 三 IMU 自采原型步态与转身分析说明（{sel_pname}）\n\n"
                f"- **数据质控**：采样率 {ps['采样率(Hz)']} Hz，时长 {ps['时长(s)']} s；{insp['time_note']}\n"
                f"- **步行节律与对称性**：检出直行有效步数 {ps['检出步数']} 步，平均步频 {ps['平均步频(步/分)']} 步/分，"
                f"直行步时均值 {ps['直行步时均值(s)']} s，步时变异性 CV = {ps['步时变异CV(%)']}%，左右步时对称指数 Step SI = {ps['左右步时对称SI(%)']}%。\n"
                f"- **转身与躯干运动**：腰背偏航通道检出主转身用时 {ps['转身用时(s)']} s（累计偏航转角 {ps['偏航转角(deg)']}°），"
                f"躯干加速度幅度 RMS = {ps['躯干Acc_RMS(m/s²)']} m/s²、角速度幅度 RMS = {ps['躯干Gyr_RMS(rad/s)']} rad/s。\n"
                f"- **转身—节律关联结论**：转身段相对直行基线的步时节律变化为 {ps['转身节律变化(%)']}%，"
                f"结合上方三联原始曲线可直观验证腰背偏航峰值与足部步态周期展宽在时间轴上的同步对应关系。\n"
            )
            st.markdown(md_report)
            st.download_button(
                "📥 下载该试次分析说明 (Markdown)",
                md_report.encode("utf-8"),
                f"{Path(sel_pname).stem}_analysis_report.md",
                "text/markdown",
            )


# ==============================================================================
# TAB 7: 数据明细、解释边界与导出
# ==============================================================================
with tab7:
    st.subheader("1. 合并试次主表（1,356 次独立 Trial，已融合 Role A + Role B + Step SI + 异常统计）")
    filter_coh = st.multiselect("按队列筛选：", sorted(df_master["cohort"].unique().tolist()), default=sorted(df_master["cohort"].unique().tolist()))
    view_master = df_master[df_master["cohort"].isin(filter_coh)]
    st.dataframe(view_master, width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "📥 导出合并试次分析主表 (CSV)",
            view_master.to_csv(index=False).encode("utf-8-sig"),
            "gait_master_analysis_1356trials.csv",
            "text/csv",
            type="primary",
            width="stretch",
        )
    with d2:
        if not df_steps.empty:
            abn_export = df_steps[df_steps["is_step_anomaly"]]
            st.download_button(
                f"📥 导出检出的异常步态片段表 ({len(abn_export):,} 条, CSV)",
                abn_export.to_csv(index=False).encode("utf-8-sig"),
                "gait_step_anomalies.csv",
                "text/csv",
                width="stretch",
            )

    if not bundle["subject"].empty:
        with st.expander("查看受试者汇总表 (`subject_metrics.csv`, 520 行)"):
            st.dataframe(bundle["subject"], width="stretch", hide_index=True)

    if not df_qlabels.empty:
        with st.expander(f"查看 Role A 质量事件明细表 (`quality_labels.csv`, 前 500 / 共 {len(df_qlabels):,} 条)"):
            qtype_f = st.multiselect("筛选质量事件类型：", sorted(df_qlabels["event_type"].unique().tolist()), default=sorted(df_qlabels["event_type"].unique().tolist()))
            st.dataframe(df_qlabels[df_qlabels["event_type"].isin(qtype_f)].head(500), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("2. 可穿戴 IMU 数据的解释能力边界与数据引用规范")
    st.markdown(
        """
        1. **参考标注边界**：Clinical Gait Signals 的 `meta.json` 事件及本项目的 `gaitmap_reference_hs_seeded` 均来自算法生成，**不能等同于三维光学动捕或测力台金标准**；报告中的事件误差应表述为“算法间一致性”。
        2. **物理量与临床因果边界**：惯性传感器直接观测的是局部三轴加速度与角速度，适合描述**时间节律（步频、步时、变异性）、左右时间对称性（Step SI）和转身角速度/用时**，但**无法直接给出医学诊断**，也易受佩戴松动、轴向差异、磁干扰（医院铁磁环境不可用磁力计做航向真值）和 XSens 蓝牙丢包影响。
        3. **公开数据集获取口径规范**：
           - **直接下载**：Clinical Gait Signals（Figshare, Voisard et al. *Scientific Data* 2025）、部分 `gaitmap-datasets` 公开子集；
           - **需邮件/协议申请**：`gaitmap-datasets` 中部分临床 `eGait` 相关数据集需向数据方提交申请后获取，**不可将所有 eGait 数据一概描述为无需申请**。
        4. **核心参考文献**：
           - Voisard C, de l'Escalopier N, Ricard D, Oudre L. *Clinical Gait Signals* — *Scientific Data* 12:1674 (2025).
           - Küderle A, et al. *Gaitmap—An Open Ecosystem for IMU-Based Human Gait Analysis and Algorithm Benchmarking*. IEEE Open Journal of Engineering in Medicine and Biology (2024).
        """
    )
