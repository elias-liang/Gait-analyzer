# 字段字典 v0.2（已按实际数据核对）

- 日期：2026-11-01
- 状态：已对 1356 个 trial 做结构化核对；raw 表头、processed 表头、meta 键均已按实际文件确认。
- 配套：`docs/dataset_audit.md`、`docs/units_and_frames.md`、`docs/glossary.md`。

> ⚠️ **raw 与 processed 的同名通道不是同一物理轴**：raw 是设备/佩戴坐标系（未标准化），processed 已做 per-trial 轴交换/标准化。轴向相关分析（事件、矢状面角速度、yaw、对称性）优先用 processed；缺失/静止检测用 raw。详见 `units_and_frames.md` §6。

## 1. 原始文件（raw）

每个 trial 每个传感器一个文件：`{trial_id}_raw_data_{S}.txt`，tab 分隔。

| 列名 | 含义 | 单位 | 备注 |
|---|---|---|---|
| `PacketCounter` | 采样计数（原始） | sample | XSens 为整数、起点任意且在 65535 后回绕；TechnoConcept 为浮点、起点 0 |
| `packet_counter_unwrapped` | 去回绕后的计数（loader 新增） | sample | XSens 负跳变处 +65536；用它算 `t_sec`、缺口和对齐 |
| `Acc_X` / `Acc_Y` / `Acc_Z` | 三轴加速度 | m/s² | **设备/佩戴坐标系（未标准化）** |
| `Gyr_X` / `Gyr_Y` / `Gyr_Z` | 三轴角速度 | rad/s | **设备/佩戴坐标系（未标准化）** |
| `Mag_X` / `Mag_Y` / `Mag_Z` | 三轴磁力计 | a.u. | 医院环境不可靠 |

- 实测：5424 个 raw 文件表头完全一致，共 16,231,546 行数据，**0 个空字段**。
- 合并多传感器时统一加传感器前缀：`LF_Acc_X`、`LB_Gyr_Z` 等。
- XSens 的 `PacketCounter` 起点不是 0（如 36720）；TechnoConcept 起点为 0。
- 23 个 XSens trial 的 4 个传感器起点相差 1–31 样本；不要假设 raw 行号天然对齐。

## 2. 预处理文件（processed）

单个文件：`{trial_id}_processed_data.txt`（实测 1356 个文件全部使用这个命名）。

| 列名模式 | 含义 | 单位 |
|---|---|---|
| `PacketCounter` | 采样计数，re-base 到 0 | sample |
| `{S}_Acc_X/Y/Z` | 加速度 | m/s² |
| `{S}_FreeAcc_X/Y/Z` | 去重力加速度 | m/s² |
| `{S}_Gyr_X/Y/Z` | 角速度 | rad/s |

其中 `S ∈ {HE, LB, LF, RF}`，共 **37 列**（36 信号 + 1 PacketCounter）。

> **processed 的轴是官方标准化后的坐标系**（per-trial 轴交换）：`HE_Acc_X`/`LB_Acc_X` 静立时为正（约 +9.8 m/s²），`LF_Acc_Z`/`RF_Acc_Z` 静立时为正（约 +8.0 m/s²）。它与 raw 同名通道不是同一根物理轴；映射随设备/trial 变化，详见 `units_and_frames.md` §6.3。

**RIL_12 头部全零**：`RIL_12_1` ~ `RIL_12_5` 的 raw HE 和 processed HE 全部为 0；头部分析排除这 5 个 trial。

**尾部空值注意**：419 个 processed 文件末尾有部分传感器列为空（共 6,507 行，最多 332 行/文件）；空值全部在最后一次步态事件和 U-turn 之后。读取时：
- 空字段 → `NaN`；
- 对某传感器分析时，丢弃该传感器为 `NaN` 的行，不要整行删除；
- 时间轴用行号 `sample_idx / 100`，不要依赖尾部可能为空的 `PacketCounter`。

### 2.1 对齐后的 raw 宽表（`align_raw_sensors`）

`align_raw_sensors(trial)` 把 4 个 raw 传感器合并到一条 100 Hz 时间轴上，返回 **50 列**：

- `sample_idx`：0 基样本号；
- `t_sec`：相对**四个传感器中最早的第一个 PacketCounter**；
- 4 个传感器 × 9 个信号：`{S}_{Acc,Gyr,Mag}_{X,Y,Z}`；
- 每个传感器 3 个标志：
  - `{S}_is_interpolated`：该样本由相邻 raw 样本线性插值得到；
  - `{S}_is_long_gap`：该样本位于 > 1.5 s 的缺口内，值为 NaN（不插值）；
  - `{S}_is_outside`：该样本在该传感器覆盖范围之外（如传感器晚开始/早结束）。

> 注意：这里的 `t_sec` 与 `trial.raw[S]["t_sec"]` 不同；后者是相对**该传感器自己**的第一个 packet。做多传感器对齐/左右对称时用 `align_raw_sensors` 或官方 processed。

## 3. 元数据（`meta.json`）

实测 1356 个文件均有以下 **24 个键**（与论文 Table 5 有若干差异，已按实际数据修正）：

| 键 | 含义 | 实际类型/单位 | 备注 |
|---|---|---|---|
| `subject` | 受试者 ID | **str** | 如 `HS_1`，不是整数 |
| `age` | 年龄 | int / null | years；5 个 trial 为 null |
| `gender` | 性别 | str | `M` / `F`（不是 male/female） |
| `height` | 身高 | float，**米** | 1.45–1.98（不是厘米） |
| `weight` | 体重 | float，kg | 34–134 |
| `BMI` | 体质指数 | float，kg/m² | |
| `laterality` | 利侧 | str / null | `right` / `left` / `ambidextrous` / null（63 个 null） |
| `group` | 组 | str | `healthy` / `ortho` / `neuro` |
| `pathology` | 病理描述 | str | |
| `pathologyKey` | 病理队列 ID | str | `HS` / `HOA` / `KOA` / `ACL` / `CVA` / `PD` / `CIPN` / `RIL` |
| `clinicalDeficitSide` | 临床缺损侧 | str / null | `right` / `left` / null |
| `evaluationScoreName` | 临床评分名称 | str / null | `mSS (/30)`、`UPDRS III (/108)`、`WOMAC (/100)`、`FMA-LE (/34)`、`TNSc (/28)`、`IKDC (/100)` |
| `evaluationScoreValue` | 临床评分值 | float / str / null | 42 个为字符串 |
| `session` | 场次 | int | |
| `daysSinceFirstSession` | 距首次场次天数 | int，days | |
| `trial` | trial 编号 | int | |
| `freq` | 采样率 | float，Hz | 全部 100.0 |
| `sensor` | 设备品牌 | str | `MTw Awinda XSens` / `TechnoConcept` |
| `protocol` | 协议 | str | 如 `10.0m - uturn - 10.0m` |
| `TUG` | 起立行走计时 | float，s / str | 901 个为 `Not evaluated` |
| `visualGaitAssessment` | 视觉步态评估 | float 0–4 / str | **实际键名**；56 个为 `Not evaluated` |
| `uturnBoundaries` | 转身起止 | `[start_sample, end_sample]` | 算法生成；processed 网格索引 |
| `leftGaitEvents` | 左脚事件 | `[[toe_off, heel_strike], ...]` | 算法生成；processed 网格索引 |
| `rightGaitEvents` | 右脚事件 | `[[toe_off, heel_strike], ...]` | 算法生成；processed 网格索引 |

> 论文 Table 5 的 `visualGaitEvaluation` 与实际键名 `visualGaitAssessment` 不一致，代码以实际键名为准。

### 事件对顺序

`meta.json` 的每一对是 **`[toe_off, heel_strike]`**：

```python
toe_off, heel_strike = meta["leftGaitEvents"][0]
```

不要写成 `[heel_strike, toe_off]`。实测 55,221 个事件对全部满足 `toe_off < heel_strike` 且序列递增。

## 4. 派生特征表（`data/processed/features/`）

一行 = 一个跨步（或事件），至少包含：

| 列名 | 含义 | 单位 |
|---|---|---|
| `schema_version` | 表结构版本 | — |
| `trial_id` | trial ID | — |
| `subject_id` | 受试者 ID | — |
| `cohort` | 队列 | — |
| `foot` | `LF` / `RF` | — |
| `stride_idx` | 跨步序号 | — |
| `t_start_s` / `t_end_s` | 跨步起止时间 | s |
| `step_time_s` | 步时 | s |
| `stride_time_s` | 跨步时 | s |
| `cadence_spm` | 步频 | steps/min |
| `stride_cv_pct` | 跨步时 CV（按 trial/条件汇总时填） | % |
| `si_pct` | 对称指数（按 trial/条件汇总时填） | % |
| `is_uturn` | 是否位于转身段 | bool |
| `quality_flag` | 质量标签 | enum |

## 5. 质量标签表（`data/processed/quality/quality_labels.csv`）

一行 = 一个质量事件/区间：

| 列名 | 含义 | 示例 |
|---|---|---|
| `schema_version` | 版本 | `v1` |
| `trial_id` | trial ID | `HS_1_3` |
| `subject_id` | 受试者 ID | `HS_1` |
| `cohort` | 队列 | `HS` |
| `group` | 组 | `healthy` / `ortho` / `neuro` |
| `sensor` | 传感器 | `HE` / `LB` / `LF` / `RF` / `multiple` / `HE,LF,RF` |
| `event_type` | 类型 | `packet_loss` / `sensor_zero` / `stationary` / `uturn` / `processed_partial` |
| `start_sample` | 起始样本 | `1200` |
| `end_sample` | 结束样本 | `1370` |
| `start_time_s` | 起始时间 | `12.00` |
| `end_time_s` | 结束时间 | `13.70` |
| `duration_s` | 时长 | `1.70` |
| `time_base` | 时间基准 | `raw:LF` 或 `processed` |
| `method` | 检测方法 | `packet_counter_gap` / `all_zero` / `free_acc_gyro_threshold` / `meta_uturn` / `processed_nan` |
| `severity` | 严重程度 | `info` / `warning` / `error` |
| `note` | 备注 | 可选 |

**时间基准**：
- `time_base=raw:<sensor>`：`start_sample`/`end_sample` 是该传感器 raw 文件的行号；秒数相对该传感器第一个 `PacketCounter`。
- `time_base=processed`：样本索引和秒数相对 processed 的 0 基 100 Hz 网格。
- `uturn`、`stationary`、`processed_partial` 使用 processed；`packet_loss`、`sensor_zero` 使用 raw。
- `processed_partial` 的 `sensor` 列可能是逗号分隔的缺失块列表，例如 `HE,LF,RF`。

### 5.1 quality_summary.csv

一行 = 一个 trial，便于 D 快速筛选：

| 列名 | 含义 |
|---|---|
| `trial_id` / `subject_id` / `cohort` / `group` / `device` / `freq` | trial 基本信息 |
| `n_packet_loss_intervals` | 丢包区间数（四个 raw 传感器合计） |
| `missing_samples_total` | 缺失样本总数（四个 raw 传感器合计） |
| `n_zero_sensor_intervals` | 全零传感器区间数 |
| `zero_sensor_types` | 全零传感器列表，如 `HE` |
| `n_stationary_intervals` | 静止区间数 |
| `stationary_duration_s` | 静止总时长（秒） |
| `uturn_start_s` / `uturn_duration_s` | 转身起点/时长（processed 时间） |
| `n_processed_partial_intervals` | processed 部分空列区间数 |
| `processed_partial_rows` | processed 部分空列的总行数 |
| `processed_rows` | processed 总行数 |

## 6. 文件名与时间轴

- raw：`{trial_id}_raw_data_{S}.txt`（S = HE/LB/LF/RF）。
- processed：`{trial_id}_processed_data.txt`（实测统一）。
- meta：`{trial_id}_meta.json`。
- plot：`{trial_id}_plot.png`。
- raw 时间轴：`t_sec = (packet_counter_unwrapped - 第一个值) / freq`；保留丢包缺口。XSens 的 16 位计数器会在 65535 后回绕，loader 已 unwrap；`PacketCounter` 保留原始值。
- processed 时间轴：`sample_idx = 0..N-1`，`t_sec = sample_idx / freq`。
- meta 事件/U-turn：processed 网格上的样本索引。
