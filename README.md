# Multi-IMU 步态可视化、异常片段提示与多传感器评估系统

本项目基于多位置可穿戴惯性传感器（IMU：双足 `LF`/`RF`、腰背 `LB`、头部 `HE`）数据，构建了覆盖**数据完整性审计与单位对齐 → 步态事件与双脚协调性分析 → 试次内节律异常片段提示与原始信号回看 → 受试者级划分模型与事件评估 → 四类特殊片段专题分析 → 多传感器组合收益对比与三 IMU 原型分析**的完整步态分析平台（部署于 Streamlit）。

---

## 一、目录结构与团队分工整合

```text
Gait-analyzer/
├── app.py                              # Streamlit 七大功能标签页主界面
├── analyzer.py                         # 融合分析引擎（去重主表、步级异常、双脚 Step SI、受试者级评估与传感器消融）
├── signal_processor.py                 # 多通道 IMU 实时单位检查、去回绕对齐、足部陀螺事件检测、腰背转身检测与三 IMU 原型分析
├── requirements.txt                    # Python 运行依赖（streamlit / pandas / numpy / plotly / scipy / scikit-learn）
├── scripts/
│   └── extract_dataset_extras.py       # 从本地原始 Clinical Gait Signals 一键提取参考事件、腰背运动学特征与样例波形
├── gait_events.csv                     # Role B：92,816 条步态事件（gaitmap filtered_rampp）
├── trial_metrics.csv                   # Role B：1,356 次试次 × 左右脚汇总步态指标
├── subject_metrics.csv                 # Role B：260 名受试者 × 左右脚汇总指标
├── gait_outputs_final/                 # Role B：事件检测源码（gait_events.py）与导出产物
└── handoff_roleA/                      # Role A：全数据集审计、单位/坐标系文档、26,521 条质量标记与 8 张典型多通道波形图
    ├── src/gait/                       # data_loader.py（含 16 位计数器 unwrap 与对齐）、quality.py、plot.py
    ├── scripts/                        # 11 个数据集完整性/单位/全零/丢包审计脚本
    ├── docs/                           # dataset_audit.md / units_and_frames.md / data_dictionary.md / quality_handoff.md / glossary.md
    ├── data/metadata/                  # inventory.csv / manifest.csv / audit_report.json / unit_anomaly_report.json / zero_sensor_report.json
    ├── data/processed/quality/         # quality_labels.csv（26,521 条）/ quality_summary.csv（1,356 条）/ quality_by_cohort.csv / quality_report.txt
    └── examples/figures/               # HS_1_1、HS_28_2、KOA_17_4、PD_23_3 典型多通道实测图
```

---

## 二、核心实证结果摘要（Clinical Gait Signals, 260 人 / 1,356 试次）

1. **数据审计、单位与坐标系核验（基础要求 1）**
   - 完整核对 9,492 个文件（5,424 raw + 1,356 processed + 1,356 meta + 1,356 plot），采样率统一为 **100.0 Hz**，加速度 **m/s²**、角速度 **rad/s**（非 deg/s）。
   - 发现并记录 4 项关键工程边界：**raw 与 processed 物理坐标系不同**（processed 经每试次轴标准化）、**11 个 XSens 试次发生 16 位 `PacketCounter` 回绕**（`align_raw_sensors` 已自动 unwrap）、**106 个 raw 文件存在静立偏置异常**（已在 processed `FreeAcc` 校正）、**`RIL_12_1`–`RIL_12_5` 头部 `HE` 全零**，以及 **419 个 processed 文件末尾存在尾部部分空列**（全部位于末次事件之后，0 事件落入）。
2. **步态参数与双脚时间对称性（基础要求 2）**
   - 覆盖步频（`cadence_spm`）、步时/跨步时间及其变异性（CV%），并直接从 `gait_events.csv` 拆解异侧步时计算 **Step SI（L→R vs R→L）** 与左右交替率。
   - 实证表明 `Stride SI` 因左右跨步包含相同两步而抵消单侧跛行（各队列均值 0.9%–1.5%），而 **Step SI** 灵敏暴露偏瘫不对称：脑卒中 `CVA` 均值达 **19.99%**（健康对照 `HS` 为 **6.97%**，近 3 倍差距）。
3. **试次内步态节律异常片段提示与信号回看（基础要求 3）**
   - 展开全量 **47,864** 个独立直行步态周期，基于直行步时中位数与 MAD 规则（下限保护 0.03 s）实现**试次内逐周期节律突变片段检测**，并自动区分为**稳态直行节律突变 / 转身边界附近 / 起止加减速步 / 伴随丢包区间**，支持叠加 U-turn、静止与丢包背景区间及多通道波形交互回看。
4. **受试者级划分评估与四类特殊片段分析（基础要求 4）**
   - 严格按 `subject_id` 分组划分（`GroupKFold` / Holdout，训练与测试受试者零重叠）：健康 vs 病理步态 5-Fold 随机森林 **ROC-AUC = 0.845 / F1 = 0.822**（Holdout AUC = 0.912）；健康 vs 脑卒中 CVA 5-Fold **ROC-AUC = 0.946–0.955**。
   - 步态事件一致性审计揭示关键跨数据集边界：`IC` 覆盖率达 **99.83%**，但 `TC/IC` 检出比在 XSens 仅 **65.2%**、在 `HS` 仅 **59.1%**，反映出直接将 `rad/s` 标准化轴数据输入面向 `deg/s` 设计的 `gaitmap` 算法时必须严格校准单位与坐标系。
   - 对 **缺失（5 例全零 HE + 419 例尾部空列）**、**丢包（XSens 22,632 段 / 40,719 帧，0.703% 缺失率 vs 论文 0.72%；TechnoConcept 0%）**、**转身（1,356 段，0.76–17.99 s）**、**静止（2,109 段，59 试次无静立段）** 进行独立统计与影响拆解。
5. **多传感器收益对比与转身-躯干-节律关联（进阶要求 1 & 2）**
   - 5-Fold `GroupKFold` 嵌套消融验证（已接入真实腰背 `LB` 躯干运动学特征）：
     - **帕金森病（HS vs PD）**：单脚 LF（AUC 0.811, F1 0.543） / 单脚 RF（AUC 0.815, F1 0.585） → 双脚 LF+RF（AUC 0.844） → 双脚 + 转身/静立（AUC 0.882） → **双脚 + 腰背 IMU（AUC 0.902, +8.9%；F1 0.713, +14.9%）**；
     - **脑卒中（HS vs CVA）**：单脚（AUC 0.923–0.927） → 双脚（0.935） → **双脚 + 腰背 IMU（AUC 0.965, Holdout AUC 0.988）**；
     - **全队列病理筛查（HS vs Ortho+Neuro）**：单脚（AUC 0.817–0.824, F1 0.787–0.800） → **双脚 + 腰背 IMU（AUC 0.844, F1 0.829, Holdout AUC 0.915）**。
   - 转身用时、躯干运动幅度与步行节律高度相关（N = 1,356）：`lb_acc_rms_m_s2` vs `step_time_cv_pct` **Spearman ρ = −0.482（p = 5.94×10⁻⁸⁰）**，`uturn_duration_s` vs `step_time_cv_pct` **ρ = +0.474（p = 5.43×10⁻⁷⁷）**，`lb_uturn_yaw_peak_rad_s` vs `cadence_spm` **ρ = +0.427（p = 3.14×10⁻⁶¹）**。
   - 内置**三 IMU（LF + RF + LB）自采原型工作台**：支持上传多次重复测量文件，自动完成单位对齐检查、腰背偏航角速度转身检测、躯干运动幅度（Acc/Gyr RMS）与节律变化分析、重复测量一致性计算及带原始曲线支撑的 Markdown 报告导出。

---

## 三、本地运行与扩展数据说明

### 1. 启动 Streamlit 网页系统
```bash
pip install -r requirements.txt
streamlit run app.py
```

### 2. 已内置的补充特征与样例波形
仓库已内置由 `scripts/extract_dataset_extras.py` 提取的轻量补充产物，开箱即用：
- `data_extras/reference_events.csv`：官方 `meta.json` 全量 1,356 试次的 110,442 条 `[toe_off, heel_strike]` 时间戳；
- `data_extras/lb_trunk_features.csv`：全量 1,356 试次的腰背 `LB` 躯干运动幅度（FreeAcc/Gyr RMS）与转身偏航峰值/转角特征；
- `sample_trials/`：6 个代表性试次（`HS_1_1`、`HS_28_2`、`KOA_17_4`、`PD_23_3`、`CVA_1_1`、`RIL_12_1`）的 `processed` / `raw_LF` / `meta`。

---

## 四、参考标注边界、数据获取规范与文献引用

1. **参考标注非金标准**：Clinical Gait Signals 的 `meta.json` 步态事件/转身边界以及本仓库 `gait_events.csv`（`gaitmap_reference_hs_seeded / filtered_rampp`）均为**算法生成结果**，并非三维光学动捕或测力台金标准，评价指标统一解读为“算法参考标注一致性”。
2. **可穿戴 IMU 的解释能力边界**：可穿戴 IMU 擅长量化步行时间节律、左右时间对称性、转身用时与躯干动态稳定性，但不能直接替代临床诊断，且受佩戴位置、传感器轴向差异、铁磁环境干扰及蓝牙无线丢包制约。
3. **公开数据集获取方式区分**：
   - **可直接下载**：Clinical Gait Signals（Figshare）；`gaitmap-datasets` 中明确标注公开直链的部分基准集。
   - **需邮件/协议申请**：`gaitmap-datasets` 中部分临床 **eGait** 相关数据集需通过官方渠道申请审批后获取，不可将所有 eGait 数据统称为无需申请。
4. **参考文献**：
   - Voisard, C., de l'Escalopier, N., Ricard, D., & Oudre, L. (2025). *Clinical Gait Signals*. **Scientific Data**, 12:1674.
   - Küderle, A., et al. (2024). *Gaitmap—An Open Ecosystem for IMU-Based Human Gait Analysis and Algorithm Benchmarking*. **IEEE Open Journal of Engineering in Medicine and Biology**.
