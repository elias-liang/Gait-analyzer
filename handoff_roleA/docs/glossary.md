# 术语对照表 v0.1

- 日期：2026-11-01
- 规则：
  1. **字段名/文件名用英文官方名**；中文只用于文档、报告和界面显示。
  2. 指标定义以本表为准；如需修改，先改表再改代码。
  3. `meta.json` 的事件对顺序是 **`[toe_off, heel_strike]`**，不要反过来。

## 1. 数据组织

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| 数据集 | dataset | `dataset` | Clinical Gait Signals |
| 组 | group | `group` | `healthy` / `ortho` / `neuro` |
| 队列 | cohort | `cohort` | `HS` / `HOA` / `KOA` / `ACL` / `CVA` / `PD` / `CIPN` / `RIL` |
| 受试者/患者 | subject / patient | `subject_id` | 官方 ID，如 `HS_1` |
| 到访/场次 | visit / session | `session` | 同一受试者可有多次到访 |
| 试验 | trial | `trial_id` | 官方 ID，如 `HS_1_3` |
| 采样点 | sample | `sample_idx` | 0-based 行号；**不能当时间用** |
| 采样计数 | packet counter | `PacketCounter` / `packet_counter` | 设备计数；真实时间基准 |
| 时间（秒） | time (s) | `t_sec` | `PacketCounter / freq` |
| 采样率 | sampling rate | `freq` | 本数据集 100 Hz |

## 2. 传感器与信号

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| 惯性测量单元 | inertial measurement unit | `IMU` | 三轴加速度计 + 三轴陀螺仪（+ 磁力计） |
| 头部 | head | `HE` | 头带/头戴传感器 |
| 腰背/下背 | lower back | `LB` | L5 位置 |
| 左脚 | left foot | `LF` | 足背 |
| 右脚 | right foot | `RF` | 足背 |
| 加速度 | acceleration | `Acc` | 单位 m/s² |
| 自由加速度/去重力加速度 | free acceleration | `FreeAcc` | 单位 m/s²；仅 processed 有 |
| 角速度 | angular velocity | `Gyr` | 单位 rad/s |
| 磁力计 | magnetometer | `Mag` | 任意单位；医院环境不可靠 |
| 三轴 | tri-axial | `X` / `Y` / `Z` | 传感器坐标系 |
| 通道 | channel | `channel` | 如 `LF_Acc_X` |
| 传感器坐标系 | sensor frame | `sensor_frame` | 每个传感器独立；见 `units_and_frames.md` |
| 轴交换/标准化 | axis interchange / homogenization | `axis_mapping` | raw→processed 的映射随设备/trial 变化 |

## 3. 步态事件与相位

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| 步态 | gait | `gait` | 步行模式 |
| 步态周期 | gait cycle | `gait_cycle` | 同一足两次相同事件之间 |
| 步 | step | `step` | 一侧足事件到对侧足事件 |
| 跨步 | stride | `stride` | 同一足相邻两次 IC 之间 |
| 支撑相 | stance phase | `stance` | 足着地阶段 |
| 摆动相 | swing phase | `swing` | 足离地阶段 |
| 双支撑 | double support | `double_support` | 两足同时着地 |
| 足跟着地/初始接触 | heel strike / initial contact | `HS` / `IC` | `meta.json` 事件对中的**第 2 个** |
| 足趾离地/最终接触 | toe-off / final contact | `TO` / `FC` | `meta.json` 事件对中的**第 1 个** |
| 步态事件 | gait event | `gait_event` | HS/TO 等 |
| 步态事件检测 | gait event detection | `event_detection` | 从 IMU 信号估计事件时刻 |
| 步行片段 | gait bout / walking bout | `walk_bout` / `is_walking` | 连续步行区间 |
| 转身 | U-turn | `uturn` | 180° 折返；`meta.json` 有边界 |
| 直行段 | straight walking | `straight` | 转身前后各一段 |
| 等待/静止 | waiting / stationary | `stationary` | 起始/结束静立段 |

## 4. 指标与评估

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| 步频 | cadence | `cadence_spm` | 步/分；`60 / step_time_s` |
| 步时 | step time | `step_time_s` | 相邻**异侧** IC 的时间差 |
| 跨步时 | stride time | `stride_time_s` | **同侧**相邻 IC 的时间差 |
| 步时变异性 | step time variability | `step_time_cv_pct` | `SD/mean × 100%` |
| 跨步时变异性 | stride time variability | `stride_time_cv_pct` | `SD/mean × 100%` |
| 变异系数 | coefficient of variation | `CV` / `cv_pct` | `SD/mean × 100%` |
| 对称指数 | symmetry index | `SI` / `si_pct` | `(X_L − X_R) / (0.5(X_L+X_R)) × 100%` |
| 左右交替率 | alternation rate | `alternation_pct` | 左右事件交替的比例 |
| 事件检测一致性 | event agreement | `agreement_pct` | 与参考标注的一致率，不称“准确率/金标准误差” |
| 平均绝对误差 | mean absolute error | `MAE` / `mae_ms` | 事件时刻误差，单位 ms |
| 漏检率 | miss rate | `miss_rate_pct` | 参考事件未被检出 |
| 多检率 | false positive rate | `fp_rate_pct` | 检出了参考中没有的事件 |
| F1 分数 | F1 score | `f1` | 事件匹配的 F1 |
| 受试者级划分 | subject-wise split | `GroupKFold` | 分组键 = `subject_id` |
| 数据泄漏 | data leakage | — | 同一受试者同时出现在训练/测试集 |

## 5. 数据质量

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| 缺失 | missing | `missing` | 样本不存在 |
| 丢包 | packet loss | `packet_loss` | PacketCounter 不连续 |
| 缺口 | gap | `gap` | 连续缺失区间 |
| 插值 | interpolation | `interpolated` | 官方 processed 已线性插值 |
| 静止 | stationary | `stationary` | 低运动能量；起始/结束静立段 |
| 非步行 | non-walking | `non_walk` | 站立、调整、转身等 |
| 异常片段 | anomaly segment | `anomaly` | 节律明显变化的片段 |
| 质量标签 | quality label | `quality_flag` / `event_type` | 质量标记表的类型字段 |
| 全零传感器 | all-zero / disconnected sensor | `sensor_zero` | 如 RIL_12 的 HE |
| 尾部空值/部分空列 | partial rows / tail padding | `processed_partial` | processed 文件末尾或中途缺传感器块 |
| 时间基准 | time base | `time_base` | `raw:LF` 或 `processed`，决定 sample/秒数的参照 |
| 严重程度 | severity | `severity` | `info` / `warning` / `error` |
| 检测方法 | method | `method` | 标记来源（规则/人工/官方） |

## 6. 设备与文件

| 中文 | English | 代码/字段 | 说明 |
|---|---|---|---|
| XSens | XSens | `XSens` | 约 0.72% 样本缺失，最长 137 样本 |
| Technoconcept | Technoconcept | `Technoconcept` | 无缺失 |
| 原始文件 | raw data file | `*_raw_data_{sensor}.txt` | tab 分隔；每个传感器一个文件 |
| 预处理文件 | processed data file | `*_processed_data.txt` | 官方命名可能略有差异，用模糊匹配 |
| 元数据 | metadata | `*_meta.json` | 受试者、设备、事件、转身边界 |
| 事件分割图 | event plot | `*_plot.png` | 官方事件检测示意图 |
| 清单 | manifest | `manifest.csv` | 每个 trial 的文件列表/大小/校验和 |
| 数据清单汇总 | inventory | `inventory.csv` | 受试者/队列/设备/采样率汇总 |
| 中间产物 | interim | `data/interim/` | 对齐/合并结果，可重建 |
| 处理后产物 | processed | `data/processed/` | 特征表、质量标签 |

## 7. 队列与临床

| 中文 | English | 代码 | 说明 |
|---|---|---|---|
| 健康受试者 | healthy subjects | `HS` | 73 人 |
| 髋骨关节炎 | hip osteoarthritis | `HOA` | 骨科 |
| 膝骨关节炎 | knee osteoarthritis | `KOA` | 骨科 |
| 前交叉韧带损伤 | anterior cruciate ligament injury | `ACL` | 骨科 |
| 脑卒中 | cerebrovascular accident | `CVA` | 神经科 |
| 帕金森病 | Parkinson's disease | `PD` | 神经科 |
| 化疗致周围神经病 | chemotherapy-induced peripheral neuropathy | `CIPN` | 神经科 |
| 放射性脑白质病 | radiation-induced leukoencephalopathy | `RIL` | 神经科 |
| 临床评分 | clinical score | `evaluationScoreValue` | 各病理不同量表 |
| 视觉步态评估 | visual gait assessment | `visualGaitEvaluation` | 0–4 |
| 起立行走计时 | Timed Up and Go | `TUG` | 秒；骨科队列未做 |

## 8. 常用缩写速查

| 缩写 | 全称 | 中文 |
|---|---|---|
| IMU | inertial measurement unit | 惯性测量单元 |
| IC | initial contact | 初始接触（≈ 足跟着地） |
| FC | final contact | 最终接触（≈ 足趾离地） |
| HS | heel strike | 足跟着地 |
| TO | toe-off | 足趾离地 |
| CV | coefficient of variation | 变异系数 |
| SI | symmetry index | 对称指数 |
| GSD | gait sequence detection | 步行片段检测 |
| U-turn | 180° turn | 转身/折返 |
| TUG | Timed Up and Go | 起立行走计时 |
