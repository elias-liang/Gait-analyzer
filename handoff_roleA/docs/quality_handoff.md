# 数据质量标记交接给 D

- 日期：2026-11-01
- 生成脚本：`src/gait/quality.py`（`python -m gait.quality`）
- 汇总脚本：`scripts/summarize_quality.py`

## 1. 文件

| 文件 | 内容 |
|---|---|
| `data/processed/quality/quality_labels.csv` | 26,521 行，逐事件/区间 |
| `data/processed/quality/quality_summary.csv` | 1,356 行，逐 trial 汇总 |
| `data/processed/quality/quality_report.txt` | 可读汇总（事件数、按队列/设备、top 缺失） |
| `data/processed/quality/quality_by_cohort.csv` | 按 cohort × device 汇总 |

## 2. 事件类型与数量

| event_type | 数量 | 时间基准 | 含义 |
|---|---:|---|---|
| `packet_loss` | 22,632 | `raw:<sensor>` | unwrapped `PacketCounter` 跳号 |
| `stationary` | 2,109 | `processed` | 静止/站立区间 |
| `uturn` | 1,356 | `processed` | meta 的 U-turn 边界 |
| `processed_partial` | 419 | `processed` | processed 末尾/中途缺传感器块 |
| `sensor_zero` | 5 | `raw:HE` | RIL_12_1..5 头部全零 |

- 丢包全部来自 XSens（569 个 trial，40,719 个缺失样本；XSens raw 总行数 5,789,958，缺失率 **0.703%**，与论文 0.72% 一致）；TechnoConcept 为 0。
- 有丢包的 trial：564 个；top 缺失 trial 见 `quality_report.txt`（KOA_17_3 1,195、KOA_17_4 936 等）。
- 静止区间：59 个 trial 没有检出（多为没有足够长的站立段）；2,109 个区间中 472 个 < 1 s。
- U-turn：全部 1,356 个 trial 都有；时长为 0.76–17.99 s（meta 算法生成，不是金标准）。
- processed partial：419 个 trial，共 6,507 行；全部在最后一次事件/U-turn 之后（见 `docs/dataset_audit.md`）。

## 3. 检测规则（可复现）

### stationary
- 输入：processed 的 `FreeAcc` / `Gyr`。
- 使用传感器：`LB`、`LF`、`RF`（排除头部，头部站立时可能晃动）。
- 阈值：`FreeAcc` 模长 < 1.0 m/s²，`Gyr` 模长 < 0.5 rad/s。
- 平滑：5 样本滚动平均，≥80% 为静止。
- 最短：0.5 s。
- 含义：接近“站立/等待”；不等于“所有非步行片段”。

### packet_loss
- 输入：raw 的 `packet_counter_unwrapped`（XSens 的 16 位计数器在 65535 后回绕，loader 已 unwrap）。
- 差值 round 到 6 位后 > 1.5 视为缺口；缺失样本数 = 差值 − 1。
- 只标缺口，不改原始数据；processed 已线性插值。

### sensor_zero
- raw 的 9 个信号列（Acc/Gyr/Mag）全部恰好为 0。

### processed_partial
- processed 行中任一传感器块（9 列）出现 NaN。
- `sensor` 列给出缺失块，如 `HE,LF,RF`。

## 4. 给 D 的建议

1. **合并**：用 `trial_id` 把 `quality_summary.csv` 与 `inventory.csv` 合并；用 `subject_id` 做受试者级划分。
2. **头部分析**：排除 `RIL_12_1` ~ `RIL_12_5`（`sensor_zero`）。
3. **事件检测评估**：
   - 对 `missing_samples_total` 很高的 trial（如 > 300 样本）单独报告或排除；
   - 对 `processed_partial_rows > 0` 的 trial，评估时只用到最后一个有效样本，或把尾部区间 mask 掉；
   - 不要把 `meta.json` 的算法事件叫“金标准”，报告写“与算法参考标注的一致性”。
4. **静止分析**：如果只关心明确的站立段，建议再过滤 `duration_s >= 1.0`；59 个 trial 没有静止区间，可分场景说明。
5. **时间对齐**：`time_base` 决定 sample/秒数的参照；raw 标签不要直接和 processed 的事件索引混用。

## 5. 已知边界

- 静止检测是规则法，阈值固定；帕金森/卒中患者的“静止”可能伴随轻微晃动，可能被漏检或切碎。
- XSens 16 位 `PacketCounter` 在 11 个 trial（44 个传感器文件）中发生回绕；loader 已 unwrap，`packet_loss` 标签基于 `packet_counter_unwrapped`；raw `PacketCounter` 本身仍保留回绕值。
- processed partial 的空值不是下载损坏；raw 文件是干净的（0 空字段）。
- RIL_12 的 RF raw 加速度刻度偏低（约 6.5–7.0 m/s²），但 processed `FreeAcc`/`Gyr` 已做静态校正；需要幅度类特征时用 processed `FreeAcc`。
- 所有事件参考（`uturn`、`leftGaitEvents`/`rightGaitEvents`）均为算法生成，不是动作捕捉/测力台金标准。
