import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analyzer import get_dashboard_data

# ================= 1. 页面基础配置 =================
st.set_page_config(page_title="Multi-IMU 步态分析系统", layout="wide", menu_items={})
st.title("MULTI-IMU 步态可视化与异常片段提示系统")
st.markdown("支持多通道 IMU 单位检查与时间对齐、受试者分组异常检测、原始信号回看、特殊片段分析与多传感器收益对比")
st.markdown("---")

# ================= 2. 侧边栏数据与参数设置 =================
st.sidebar.header("📂 数据来源设置")
data_mode = st.sidebar.radio("选择数据加载方式", ["本地默认数据", "导入外部数据 (CSV)"])

file_trial, file_events, file_raw, file_compare = None, None, None, None

if data_mode == "导入外部数据 (CSV)":
    st.sidebar.info("按类型直接上传（推荐，任意文件名均可）")
    file_trial = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv"])
    file_events = st.sidebar.file_uploader("2. 步态事件表 Events (CSV, 可选)", type=["csv"])
    file_raw = st.sidebar.file_uploader("3. 多通道原始 IMU 信号 (CSV, 可选)", type=["csv"])
    file_compare = st.sidebar.file_uploader("4. 传感器组合对比表 (CSV, 可选)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 异常检测与划分参数")
mad_slider = st.sidebar.slider("异常判断阈值 (MAD 倍数)", 1.0, 4.0, 2.5, 0.1)
split_slider = st.sidebar.slider("按受试者划分测试集比例", 0.1, 0.5, 0.2, 0.05)

# ================= 3. 获取数据 =================
if data_mode == "导入外部数据 (CSV)" and file_trial is None:
    st.warning("⚠️ 请先在左侧上传“1. Trial 步态指标表 (CSV)”以启动分析。")
    st.stop()

data = get_dashboard_data(
    mad_threshold=mad_slider,
    test_split=split_slider,
    file_trial=file_trial,
    file_events=file_events,
    file_raw=file_raw,
    file_compare=file_compare,
)

# ================= 4. 页面渲染 =================
if data["status"] == "error":
    st.error(f"❌ 数据加载失败：{data['message']}")
    st.info("请检查上传的文件格式，或切换为左侧的“本地默认数据”。")
else:
    df_trial = data["trial"]
    target = data["target_col"]

    # 顶部核心指标（已修正训练集/测试集人数口径）
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总 Trial 样本数", len(df_trial))
    col2.metric(
        "检测出异常数",
        int(df_trial["是否异常"].fillna(False).sum()) if "是否异常" in df_trial.columns else 0,
    )
    col3.metric(
        "训练集受试者 (人)",
        len(data["train_subjects"]),
        help=f"包含 {data['train_count']} 条 Trial 样本",
    )
    col4.metric(
        "测试集受试者 (人)",
        len(data["test_subjects"]),
        help=f"包含 {data['test_count']} 条 Trial 样本 | 抽中受试者ID: {data['test_subjects']}",
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 信号回看与异常高亮",
        "📊 步态参数与对称性",
        "🏃 特殊片段与转身分析",
        "⚖️ 传感器组合收益对比",
        "📋 数据明细与导出",
    ])

    # ----------- Tab 1: 信号回看与异常高亮 -----------
    with tab1:
        st.subheader("步时时间序列与异常高亮回看")
        if target:
            sub_list = ["全部受试者"] + sorted(df_trial["subject_id"].astype(str).unique().tolist())
            selected_sub = st.selectbox("筛选受试者查看：", sub_list)
            view_df = df_trial if selected_sub == "全部受试者" else df_trial[df_trial["subject_id"].astype(str) == selected_sub]

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=view_df.index,
                    y=view_df[target],
                    mode="lines",
                    name="步时序列",
                    line=dict(color="#2563eb"),
                )
            )
            if "是否异常" in view_df.columns:
                abn_mask = view_df["是否异常"].fillna(False).astype(bool).values
                fig.add_trace(
                    go.Scatter(
                        x=view_df.index[abn_mask],
                        y=view_df[target].values[abn_mask],
                        mode="markers",
                        marker=dict(color="#ef4444", size=9),
                        name="异常标记",
                    )
                )
            fig.update_layout(
                title="步时变化与异常片段提示（按受试者 MAD 阈值判定）",
                xaxis_title="采样帧 / Trial 序号",
                yaxis_title=target,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ 未在数据中找到包含 `step` 和 `time` 的步时列。")

    # ----------- Tab 2: 步态参数与对称性 -----------
    with tab2:
        st.subheader("左右协调性与特征分布")
        sym_summary = data.get("symmetry_summary")
        sym_src = data.get("symmetry_source_col")
        if sym_summary is not None and not sym_summary.empty:
            st.write(f"**左右脚时间对称性指数 (SI)**（>10% 通常提示步态不对称，基于左右脚 `{sym_src}` 自动配对计算）")
            st.bar_chart(sym_summary[["对称性指数(%)"]].head(50))
            with st.expander("查看左右脚配对对称性明细"):
                st.dataframe(sym_summary, use_container_width=True, hide_index=True)
        elif "对称性指数(%)" in df_trial.columns and not df_trial["对称性指数(%)"].dropna().empty:
            st.write("**左右脚时间对称性指数 (SI)**（>10% 通常提示步态不对称）")
            st.bar_chart(df_trial[["对称性指数(%)"]].dropna().head(50))
        else:
            st.info("未检测到明确的左右脚分离指标（如 `foot` 列或 `left`/`right` 步时列），暂无法计算对称性。")

        if target:
            color_col = "是否异常" if "是否异常" in df_trial.columns else None
            fig_hist = px.histogram(
                df_trial,
                x=target,
                color=color_col,
                color_discrete_map={True: "#ef4444", False: "#2563eb"} if color_col else None,
                nbins=50,
                title="步态指标分布直方图",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    # ----------- Tab 3: 特殊片段与转身分析 -----------
    with tab3:
        st.subheader("转身过程与特殊片段分析")
        turn_cols = [c for c in df_trial.columns if "turn" in c.lower() or "转身" in c]
        if turn_cols:
            turn_col = turn_cols[0]
            num_turn = pd.to_numeric(df_trial[turn_col], errors="coerce").dropna()
            if not num_turn.empty:
                st.write(f"**{turn_col} 变化趋势**")
                st.line_chart(num_turn)
            else:
                st.write(f"**{turn_col} 类别分布统计**")
                st.bar_chart(df_trial[turn_col].astype(str).value_counts())
        else:
            st.warning("⚠️ 当前数据缺乏转身 (Turn) 相关特征。")
            st.info("提示：进阶要求中，接入腰部 L5 传感器后，此处将展示躯干角速度在转身时的突变特征。")

    # ----------- Tab 4: 传感器组合收益对比 -----------
    with tab4:
        st.subheader("多传感器组合收益分析（单脚 vs 双脚 vs 腰背）")
        if not data["compare"].empty:
            st.dataframe(data["compare"], use_container_width=True)
        else:
            st.info("暂无“传感器组合对比表”。如果上传该表，将在此处展示加入更多传感器后对异常检测准确率的提升。")

    # ----------- Tab 5: 数据明细与导出 -----------
    with tab5:
        st.dataframe(df_trial, use_container_width=True)
        csv = df_trial.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 下载完整分析结果 (CSV)", csv, "gait_analysis_report.csv", "text/csv", type="primary")
