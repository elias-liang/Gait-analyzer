# 数据集完整性检查报告

- 日期：2026-11-01
- 数据集：Clinical Gait Signals（Voisard et al., *Scientific Data* 2025）
- 路径：`data/raw/dataset/`
- 检查脚本：`scripts/audit_dataset.py`、`scripts/scan_empty_fields.py`、`scripts/check_alignment_bounds.py`、`scripts/scan_zero_sensors.py`、`scripts/scan_unit_anomalies.py`、`scripts/smoke_test_align_all.py`（wrap-aware 全量对齐）
- 机器可读报告：`data/metadata/audit_report.json`、`data/metadata/empty_field_report.json`、`data/metadata/zero_sensor_report.json`、`data/metadata/unit_anomaly_report.json`

## 1. 结论

**下载完整、结构正确，可以直接用于项目。** 1356 个 trial、260 名受试者、9492 个数据文件，与论文完全一致。

需要写进 loader 的三个数据质量注意点：

1. **processed 文件末尾可能有若干行部分传感器列为空**（419/1356 个文件，占 0.16% 的行），这是官方合并不同长度传感器流时留下的尾部空值，不是下载损坏；raw 文件完全干净。所有空值都出现在最后一次步态事件和 U-turn 之后，不影响事件分析。
2. **RIL_12 的前 5 个 trial（RIL_12_1 ~ RIL_12_5）头部传感器 raw 数据全为 0**（整段 3215–3705 行全部为零），processed 的 HE 通道也为 0。头部相关分析要排除这 5 个 trial；脚/腰数据不受影响。
3. **raw 静立段加速度异常**：5424 个 raw 文件中有 106 个的前 2 s 加速度模长不在 8.5–11.5 m/s²（HE 12、RF 85、LF 9），例如 HS_4_6 的 RF raw 模长约 15.2 m/s²、gyro 约 14.5 rad/s。**官方 processed 已去除这些静态偏置/零偏**：对应 processed 的 `FreeAcc` 前 2 s 模长约 0.02–0.05，`Gyr` 前 2 s 约 0.01–0.03。因此这些是 raw 层传感器偏置/刻度问题，不代表 processed 不可用；但**不要用 raw Acc 幅度做跨受试者比较**，轴向/幅度分析优先用 processed `FreeAcc`/`Gyr`。详见 `data/metadata/unit_anomaly_report.json`。

## 2. 总体核对

| 项目 | 实测 | 论文/预期 | 结果 |
|---|---|---|---|
| trial 数 | 1356 | 1356 | ✅ |
| 受试者数 | 260 | 260 | ✅ |
| 数据文件数 | 9492 | 9492 | ✅ |
| 解压后大小 | 5,018,792,930 B（约 4.67 GiB） | 压缩包约 2.19 GB | ✅ |
| 设备 | XSens 569 trial；TechnoConcept 787 trial | 569 / 787 | ✅ |
| 采样率 | 全部 100.0 Hz | 100 Hz | ✅ |
| trials/受试者 | 1–29，中位数 5 | 1–29 | ✅ |
| 每个 trial 文件数 | 全部 7 个 | 7 | ✅ |
| 缺失 raw 文件 | 0 | 0 | ✅ |

### 队列分布

| 队列 | 受试者 | trial | 论文 |
|---|---:|---:|---:|
| HS | 73 | 360 | 73 / 360 |
| HOA | 15 | 74 | 15 / 74 |
| KOA | 18 | 78 | 18 / 78 |
| ACL | 11 | 60 | 11 / 60 |
| CVA | 49 | 128 | 49 / 128 |
| PD | 24 | 160 | 24 / 160 |
| CIPN | 19 | 98 | 19 / 98 |
| RIL | 51 | 398 | 51 / 398 |

## 3. 文件与结构

| 检查项 | 结果 |
|---|---|
| raw 表头 | 全部 5424 个文件一致：`PacketCounter, Acc_X/Y/Z, Gyr_X/Y/Z, Mag_X/Y/Z`（10 列） |
| processed 表头 | 全部 1356 个文件一致：`PacketCounter` + 4 传感器 × 9 通道（37 列） |
| processed 文件名 | 全部为 `{trial_id}_processed_data.txt` |
| raw 空字段 | **0**（16,231,546 行数据全部完整） |
| PNG | 1356 个全部有效（PNG 签名正确，114 KB–261 KB） |
| meta JSON | 1356 个全部可解析 |
| `quick_start/load_data.py` | 与 GitHub `CyrilVoisard/dataset_gait_1` **SHA-256 完全一致** |
| `quick_start/plot_data.py` | 与 GitHub **SHA-256 完全一致** |
| 官方 loader 的 `base_path` | `data/raw/dataset/data` |

## 4. 时间轴与多传感器对齐

- **raw 的 `PacketCounter`**：
  - XSens：整数采样计数，起点是任意值（如 36720），不是从 0 开始。
  - **XSens 16 位计数器会在 65535 后回绕**：共 11 个 trial、44 个传感器文件发生回绕。例如 `HS_28_2` 起点 64658，约 8.8 s 后回绕；`RIL_42_2` 在 143 s 的记录中途回绕。loader 会自动 unwrap（`packet_counter_unwrapped`），`PacketCounter` 保留原始值。
  - TechnoConcept：浮点时间计数，起点 0，步长 1.0（有 1e-12 级浮点噪声，比较时先 round），不回绕。
- **processed 的 `PacketCounter`**：统一 re-base 到 0，按 100 Hz 规则网格排列。
- **起点不一致**：unwrapped 后，23 个 XSens trial 的 4 个 raw 文件起点不同，偏移 1–31 样本（最大约 0.31 s）；TechnoConcept 全部一致。
- **终点不一致**：unwrapped 后，154 个 XSens trial 的 4 个 raw 文件终点相差 >10 样本；TechnoConcept 全部一致。
- **结论**：
  - 做**多传感器/左右对称**分析时，不能假设 raw 行号天然对齐；必须按 unwrapped `PacketCounter` 对齐，或直接用官方 processed 网格。
  - meta 的步态事件和 U-turn 边界是 **processed 网格上的样本索引**，与官方 processed 对齐。
  - 单独做足部事件检测时，每个传感器可独立处理；但比较左右事件时刻前要先消除起点偏移。
  - `align_raw_sensors()` 已处理回绕/起点偏移/短缺口插值；长缺口（>1.5 s）不插值并标记。

### 4.1 raw 与 processed 的坐标轴不是同一套

这是本次检查最重要的发现之一：

- **raw**：列名 `Acc_X/Y/Z`、`Gyr_X/Y/Z` 是**设备/佩戴坐标系**，没有按传感器位置做统一。
- **processed**：官方对每个 trial 做了轴向标准化（axis interchanges），`{S}_Acc_X/Y/Z` 等是**标准化后的传感器坐标系**。
- 因此 **raw `Acc_X` 与 processed `HE_Acc_X` 不是同一根物理轴**，不能只加传感器前缀就当成同一通道。

实测证据：

- 对全部 1356 个 processed 文件取前 100 样本均值：
  - `HE_Acc_X` 全部为正（中位数 9.44 m/s²）；
  - `LB_Acc_X` 全部为正（中位数 9.63）；
  - `LF_Acc_Z`、`RF_Acc_Z` 全部为正（中位数约 8.0）。
  - 说明 processed 的轴向已被统一到“头/腰 X 轴朝下、足部 Z 轴朝上”的约定。
- raw→processed 的映射**随设备和 trial 变化**：
  - XSens HE：出现 `-Y+X+Z`（451）、`+X+Y+Z`（91）、`+Y-X+Z`（26）等多种映射；
  - XSens LB / LF / RF：绝大多数为 `+X+Y+Z`，但 XSens LF 有 17 个 trial 为 `-X-Y+Z`（绕 Z 轴 180°）；
  - TechnoConcept HE / LB：绝大多数为 `-X-Y+Z`，也有少量 `+X+Y+Z`；
  - TechnoConcept LF / RF：绝大多数为 `+X+Y+Z`，各有 12 个 trial 为 `-X-Y+Z`。
  - 上述映射是用静立段平均加速度做符号/轴置换拟合得到的，近零分量可能有符号歧义；但“映射不固定”这个结论是确定的。

**实践建议**：

- 做**轴向相关**的分析（步态事件、矢状面角速度、躯干 yaw、对称性）时，优先用 **processed**；它的轴已经标准化。
- 做**缺失/丢包/静立**检测时用 **raw**；加速度模长和陀螺能量对轴向不敏感。
- 如果必须在 raw 上做轴相关分析，先对每个 trial 用静立段估计 raw→标准轴的映射，不要写死 `Gyr_Y`。
- 官方 `plot_data.py` 用的是 processed 的 `LF_Gyr_Y` / `RF_Gyr_Y`，这也说明事件检测应在标准化轴上做。

## 5. 元数据

- 24 个键在 1356 个文件中**全部存在**。
- 事件：
  - 55,221 个 `[toe_off, heel_strike]` 事件对；
  - 0 个坏事件对（全部满足 `toe_off < heel_strike` 且序列递增）；
  - 0 个空事件列表；
  - 0 个事件样本越界。
- U-turn：0 个边界错误；全部满足 `0 <= start < end < processed 行数`。
- 最大事件样本：18,215（约 182 s），与最长 trial 相符。
- 实际 schema 与论文 Table 5 的差异：
  - `subject` 是字符串（如 `HS_1`），不是整数；
  - `height` 单位是 **米**（1.45–1.98），不是厘米；
  - `gender` 取值 `M` / `F`，不是 `male` / `female`；
  - 论文写 `visualGaitEvaluation`，实际键名是 **`visualGaitAssessment`**；
  - `TUG` 是 float 或字符串 `Not evaluated`（901 个 trial 未做）；
  - `visualGaitAssessment` 是 0–4 或 `Not evaluated`（56 个）；
  - `laterality` 有 `right` / `left` / `ambidextrous` / `None`（63 个 None）；
  - `age` 有 5 个 None；`evaluationScoreValue` 有 42 个字符串。

## 6. processed 文件尾部空值

| 指标 | 数值 |
|---|---:|
| 有尾部空值的 processed 文件 | 419 / 1356（30.9%） |
| 尾部空值行总数 | 6,507 / 4,071,547（0.16%） |
| 单文件最多空值行 | 332 行（约 3.3 s） |
| 完全空行 | 0 |
| 空值位置 | 全部在文件末尾；25 个文件的第一条坏行距末尾 >50 行 |
| 受影响的传感器块 | HE 277 个文件、LB 51 个、LF 316 个、RF 276 个（可重叠） |
| 事件/U-turn 落入空值尾部 | **0** |

**Loader 处理规则**：

1. raw：用 `PacketCounter` 作为时间轴；`t_sec = (PacketCounter - PacketCounter.iloc[0]) / freq`；丢包处保留缺口，不要用行号补时间。
2. processed：用**行号**作为规则网格时间轴：`sample_idx = 0..N-1`，`t_sec = sample_idx / freq`；不要依赖尾部可能为空的 `PacketCounter`。
3. 读 processed 时把空字段解析为 NaN；对某传感器做分析时，丢弃该传感器列为 NaN 的行；不要整行删除（其他传感器可能仍有数据）。
4. 质量标记（缺失/丢包/静止）必须用 raw；processed 已经插值/滤波，且尾部有空值。

### 6.1 RIL_12 头部传感器全零

- 涉及 trial：`RIL_12_1`、`RIL_12_2`、`RIL_12_3`、`RIL_12_4`、`RIL_12_5`。
- raw HE 文件：整段所有 9 个信号列（Acc/Gyr/Mag）全部为 `0.0`，行数 3215–3705。
- processed HE 通道：前 100 样本均值为 0，整段同样为 0。
- 其他 5424−5 个 raw 文件没有发现全零区间。
- 处理建议：涉及头部的分析（如头部稳定性、头-腰协调）排除这 5 个 trial；脚/腰分析不受影响。质量标签表中增加 `event_type=sensor_zero`，`sensor=HE`，区间覆盖整段。
- 对应脚本：`scripts/scan_zero_sensors.py`；报告：`data/metadata/zero_sensor_report.json`。

### 6.2 丢包比例与论文对照

- XSens：569 个 trial，raw 总行数 5,789,958；按 unwrapped `PacketCounter` 缺口统计缺失 **40,719** 样本 = **0.703%**，与论文的 **0.72%** 一致。
- TechnoConcept：787 个 trial，raw 总行数 10,441,588；缺失 **0**，与论文一致。
- 缺失样本最多的 trial：KOA_17_3（1,195）、KOA_17_4（936）、RIL_24_8（755）等；详见 `data/processed/quality/quality_report.txt`。

### 6.3 raw 静立段异常与 processed 校正

全量扫描 5424 个 raw 文件的前 200 样本（2 s）：

| 指标 | 数值 |
|---|---:|
| 静立段加速度模长不在 8.5–11.5 m/s² | 106 个文件 |
| 按传感器 | HE 12、RF 85、LF 9 |
| 典型异常 | HS_4_6 RF raw 模长 15.19、raw gyro 约 14.5 rad/s；RIL_12 RF raw 模长 6.5–7.0 |
| 对应 processed 前 2 s | `FreeAcc` 模长 0.02–0.05；`Gyr` 模长 0.01–0.03 |

解释：这些是 raw 层的**传感器静态偏置/刻度问题**，官方预处理在 processed 中做了去重力/去零偏；processed `FreeAcc`/`Gyr` 在静立段接近 0，说明可用于步态分析。但 raw `Acc` 的绝对幅度不可直接跨受试者比较；需要幅度类特征时用 processed `FreeAcc`。

- 对应脚本：`scripts/scan_unit_anomalies.py`；报告：`data/metadata/unit_anomaly_report.json`。
