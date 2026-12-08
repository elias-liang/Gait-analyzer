# 单位、采样率与坐标系 v0.2（已对实际数据核对）

- 日期：2026-11-01
- 状态：基于论文 *Scientific Data* 12:1674 (2025) 的 Table 3/4 与 Methods，并已用实际数据核对单位、采样率、时间轴和轴向差异；raw 与 processed 的轴向差异见 §6。
- 适用：`HS` / `HOA` / `KOA` / `ACL` / `CVA` / `PD` / `CIPN` / `RIL` 全部队列。

## 1. 单位

| 量 | 官方列名（raw） | 单位 | 说明 |
|---|---|---|---|
| 加速度 | `Acc_X/Y/Z` | **m/s²** | 两套设备已统一 |
| 角速度 | `Gyr_X/Y/Z` | **rad/s** | 论文明确为 rad/s，不是 deg/s |
| 磁力计 | `Mag_X/Y/Z` | 任意单位（a.u.） | 医院环境受干扰；不用于航向真值 |
| 采样计数 | `PacketCounter` | sample | XSens 计数器在 65535 回绕 |
| 时间 | — | s | `PacketCounter / freq` |
| 采样率 | `freq`（meta） | Hz | 本数据集 100 Hz |

> ⚠️ 不要预设 deg/s。若角速度数值出现数百量级，才怀疑设备原始输出是 deg/s 并核查；论文声明列名和单位已统一为 rad/s。

## 2. 采样率与时间轴

- 官方：**100 Hz**，记录前已同步。
- 真实时间：`t_sec = (PacketCounter - PacketCounter.iloc[0]) / freq`（raw）或 `sample_idx / freq`（processed）。
- **不要用 DataFrame 行号当时间**：XSens 有约 0.72% 样本缺失（最长 137 样本 = 1.37 s），行号会被压缩。
- **实测 `PacketCounter` 类型**：
  - XSens：整数采样计数，起点是任意值（如 36720），不是从 0 开始；
  - TechnoConcept：浮点时间计数，起点 0，步长 1.0，存在 1e-12 级浮点噪声；比较前先 `round(..., 6)`。
- **PacketCounter 回绕**：XSens 是 16 位计数器，在 65535 后回绕到 0/1。由于起点是任意值（可能接近 65535），**部分 trial 会在记录中途回绕**：例如 `HS_28_2` 起点 64658，约 8.8 s 后回绕；`RIL_42_2` 起点 61944，约 143 s 的记录中途回绕。loader 会自动 unwrap，新增 `packet_counter_unwrapped`，并用它计算 `t_sec`、缺口和对齐；`PacketCounter` 保留原始值。
- 检查方法：
  - `median(diff(PacketCounter)) == 1` → 100 Hz；
  - `diff` 中大于 1 的位置就是丢包/缺口；
  - `diff < 0` 的位置是回绕（需 unwrap）。

## 3. 坐标系

所有通道都在**各传感器自身的参考系**中，不是统一的全局坐标系。

> ⚠️ **raw 与 processed 的参考系不同**：raw 是设备/佩戴坐标系（未标准化），processed 已做 per-trial 轴交换/标准化。不要把 raw `Acc_X` 和 processed `HE_Acc_X` 当成同一根物理轴。详见 §6。

### 3.1 论文给出的轴向约定

| 传感器 | 约定 | 论文验证结果 |
|---|---|---|
| `HE`（头） | 站立时加速度沿**头尾方向**（X 轴），向下为正 | 对齐率 90 ± 11% |
| `LB`（腰背 L5） | 站立时加速度沿**头尾方向**（X 轴），向下为正 | 对齐率 93 ± 8% |
| `LF` / `RF`（足背） | Y 轴沿**矢状面/足背倾斜方向**；运动时主要角速度在矢状面 | 73 ± 11% 的角速度范数在矢状面 |

- 论文为统一数据库做过**轴交换（axis interchanges）**；不要假设某个传感器一定是标准 X 前/Y 左/Z 上。
- 足部事件检测主要看 `Gyr_Y`（矢状面角速度），但具体正负号需用实际数据确认。
- 分析中如果要转到全局/人体坐标系，必须单独写转换函数并记录旋转矩阵/方法，不要隐式假设。

### 3.2 实测确认清单

拿到第一个 trial 后，按顺序做：

1. **列名**：打印 raw 与 processed 的表头，确认与 `data_dictionary.md` 一致。
2. **采样率**：`np.median(np.diff(df["PacketCounter"])) == 1`；`len(df) / 100` 与 trial 时长一致。
3. **静立段加速度模长**：`sqrt(Acc_X² + Acc_Y² + Acc_Z²)` 在起始静立段应 ≈ **9.81 m/s²**（论文总体均值 **9.95 ± 0.35**；Table 9 分设备：Technoconcept 9.89 ± 0.5，XSens 10.03 ± 0.11）。
4. **陀螺零偏**：静立段 `Gyr` 应接近 0；论文要求静立陀螺方差 < 运动段均值的 4%。
5. **单位量级**：步行时足部 `Gyr_Y` 峰值通常在个位数到十几 rad/s；若出现 100+，检查是否为 deg/s。
6. **缺口**：`diff(PacketCounter) > 1` 的区间数量/长度；XSens 应有约 0.7% 缺失，Technoconcept 应为 0。
7. **processed 对照**：processed 的 `PacketCounter` 是否连续；`Acc` 与 raw 的关系；`FreeAcc = Acc − 静立重力向量`（近似）。
8. **事件顺序**：`meta["leftGaitEvents"][i] == [toe_off, heel_strike]`；用官方 `plot_data.py` 画图对照。

## 4. 官方预处理（只作用于 processed 文件）

1. 缺失数据（连接中断 < 1.5 s）线性插值；
2. 假设前 2 s 静止：减去静立段平均加速度向量（去重力），并用静立段均值校正陀螺零偏；
3. 8 阶 14 Hz Butterworth 低通滤波（官方 `process_data/filter.py`，`filtfilt`）；
4. 必要时做**轴交换**，把各传感器统一到标准传感器坐标系（这就是 §6 的 raw→processed 差异）。

> 质量检测（缺失/丢包/静止）必须基于 **raw** 文件；processed 已经插值/滤波，看不出原始缺口。

## 5. 通道结构

- **raw**：每个传感器一个文件，主列 `PacketCounter`, `Acc_X/Y/Z`, `Gyr_X/Y/Z`，另有磁力计等列（以实际表头为准）。
- **processed**：单个文件，`PacketCounter` + 4 个传感器 × 9 通道：
  - `{S}_Acc_X/Y/Z`：加速度，m/s²
  - `{S}_FreeAcc_X/Y/Z`：去重力加速度，m/s²
  - `{S}_Gyr_X/Y/Z`：角速度，rad/s
  - `S ∈ {HE, LB, LF, RF}`
  - 合计 **37 列**（36 信号 + 1 PacketCounter）。

## 6. 实测结果与 raw/processed 轴向差异（2026-11-01）

### 6.1 单位与采样率

| 检查项 | 实测结果 | 结论 |
|---|---|---|
| 采样率 | 1356 个 trial 全部 `freq = 100.0`；raw `PacketCounter` 中位步长 1.0 | ✅ 100 Hz |
| 加速度单位 | 8 个队列抽样静立段模长 9.6–10.3 m/s²；论文总体 9.95 ± 0.35 | ✅ m/s² |
| 角速度单位 | 抽样足部 `Gyr` 峰值 1.5–17.5 rad/s；无 100+ 量级 | ✅ rad/s，不是 deg/s |
| raw 完整性 | 5424 个文件、16,231,546 行、0 个空字段 | ✅ |
| processed 完整性 | 1356 个文件、4,071,547 行；419 个文件尾部有部分空列 | ⚠️ 见 `docs/dataset_audit.md` §6 |
| raw 静立段幅度 | 106/5424 个文件超出 8.5–11.5 m/s²（HE 12、RF 85、LF 9）；processed `FreeAcc`/`Gyr` 前 2 s 近 0，已校正 | ⚠️ raw 层偏置，见 §6.5 |

### 6.2 时间轴实测

- XSens raw：`PacketCounter` 为整数，起点任意（如 36720）；**11 个 trial、44 个文件在 65535 后回绕**，loader 会 unwrap；unwrapped 后 23 个 trial 的 4 个传感器起点相差 1–31 样本，154 个 trial 的终点相差 >10 样本。
- TechnoConcept raw：`PacketCounter` 为 0 起始的浮点数，步长 1.0（1e-12 级噪声）；所有传感器长度一致，无缺失，不回绕。
- processed：统一 re-base 到 0，规则 100 Hz 网格；尾部可能有空值。
- **raw 多传感器对齐**：`align_raw_sensors(trial)` 以四个传感器中最早的第一个 `PacketCounter` 为共同起点，生成 100 Hz 网格；短缺口（≤1.5 s）线性插值并标记 `{S}_is_interpolated`，长缺口（>1.5 s）不插值、置 NaN 并标记 `{S}_is_long_gap`，传感器覆盖范围外标记 `{S}_is_outside`。需要多传感器/左右对称的 raw 分析时用这个函数，不要直接把各传感器的行号拼在一起。

### 6.3 轴向：raw 不等于 processed

对全部 1356 个 processed 文件取前 100 样本均值：

| 通道 | 最小值 | 中位数 | 最大值 | 负值文件数 |
|---|---:|---:|---:|---:|
| `HE_Acc_X` | 0.000 | 9.438 | 14.091 | 0 |
| `LB_Acc_X` | 6.825 | 9.626 | 10.109 | 0 |
| `LF_Acc_Z` | 2.420 | 7.972 | 9.854 | 0 |
| `RF_Acc_Z` | 3.198 | 7.994 | 10.517 | 0 |

说明 processed 的轴向已按传感器位置标准化：头/腰 X 轴为头尾方向，足部 Z 轴为背侧/垂直方向。

raw→processed 的近似映射（用静立段平均加速度做符号/轴置换拟合；近零分量可能有符号歧义）：

| 设备 | 传感器 | 观测到的映射（proc ← raw） |
|---|---|---|
| XSens | HE | `-Y+X+Z` 451、`+X+Y+Z` 91、`+Y-X+Z` 26、`+X-Y+Z` 1 |
| XSens | LB | `+X+Y+Z` 568 / 569 |
| XSens | LF | `+X+Y+Z` 551、`-X-Y+Z` 17、`+Z+Y+X` 1 |
| XSens | RF | `+X+Y+Z` 569 / 569 |
| TechnoConcept | HE | `-X-Y+Z` 767、`+X+Y+Z` 15、`-X-Y-Z` 5 |
| TechnoConcept | LB | `-X-Y+Z` 750、`+X+Y+Z` 37 |
| TechnoConcept | LF | `+X+Y+Z` 775、`-X-Y+Z` 12 |
| TechnoConcept | RF | `+X+Y+Z` 775、`-X-Y+Z` 12 |

**结论与规则**：

- **raw 的 `Acc_X` ≠ processed 的 `{S}_Acc_X`**；不能只加前缀就当成同一通道。
- 做步态事件、矢状面角速度、躯干 yaw、左右对称等**轴向相关**分析时，优先用 processed。
- 做缺失/丢包/静止检测时用 raw；加速度模长、陀螺能量对轴向不敏感。
- 如果必须在 raw 上做轴向相关分析，先对每个 trial 用静立段估计 raw→标准轴的映射，不要写死 `Gyr_Y`。
- 官方 `plot_data.py` 用 processed 的 `LF_Gyr_Y` / `RF_Gyr_Y`，事件检测应遵循同一约定。

### 6.4 RIL_12 头部传感器全零

- `RIL_12_1` ~ `RIL_12_5` 的 raw HE 文件整段所有信号列为 `0.0`（3215–3705 行），processed HE 也为 0。
- 建议：头部相关分析排除这 5 个 trial；质量标签增加 `sensor_zero`（`sensor=HE`，覆盖整段）。
- 其他 5424−5 个 raw 文件未发现全零区间。

### 6.5 raw 静立段异常与 processed 校正

全量扫描 5424 个 raw 文件的前 200 样本：

- 106 个文件静立段加速度模长不在 8.5–11.5 m/s²：HE 12、RF 85、LF 9。
- 典型：HS_4_6 的 RF raw `Acc` 模长约 15.2 m/s²、raw `Gyr` 约 14.5 rad/s；RIL_12 的 RF raw 模长约 6.5–7.0 m/s²。
- 对应 processed 文件前 2 s：`FreeAcc` 模长 0.02–0.05、`Gyr` 模长 0.01–0.03，说明官方预处理已去除静态加速度向量和陀螺零偏。

结论：这些是 **raw 层的传感器偏置/刻度问题**；processed 的 `FreeAcc`/`Gyr` 可用于步态分析，但 **raw `Acc` 的绝对幅度不能直接跨受试者比较**。需要幅度类特征时用 processed `FreeAcc`。报告见 `data/metadata/unit_anomaly_report.json`。

### 6.6 验证清单状态

| 检查项 | 状态 |
|---|---|
| raw 列名/列数 | ✅ 5424 个文件全部 10 列 |
| processed 列名/列数 | ✅ 1356 个文件全部 37 列 |
| 采样率 100 Hz | ✅ |
| 静立段加速度 ≈ 9.8 m/s² | ✅ |
| 陀螺单位 rad/s | ✅ |
| XSens 丢包/缺口 | ✅ 存在，符合论文约 0.72% |
| TechnoConcept 无缺失 | ✅ |
| processed 时间网格连续 | ✅ 抽样 8 个队列均为 0..N−1 |
| meta 事件顺序 `[toe_off, heel_strike]` | ✅ 55,221 对全部合法 |
| 事件/U-turn 越界 | ✅ 0 |
| raw/processed 轴向一致 | ❌ 不一致，见 §6.3 |
