# 数据目录与命名规范 v0.1


## 1. 总原则

1. **官方数据原样保留**：raw 层不重命名、不修改、不覆盖。
2. **自有文件/目录一律 lowercase snake_case**；官方 ID、文件名原样使用。
3. **字段名用英文官方名**；中文只出现在文档、报告和 UI 显示层。
4. **所有派生产物必须可重建**：脚本 + 配置 + 输入路径可追溯。
5. **时间一律以 `PacketCounter / freq` 为准**，不得用 DataFrame 行号代替真实时间。

## 2. 目录树

```
gait_project/
├── data/
│   ├── raw/
│   │   └── dataset/                       # 官方压缩包根目录，保持原名
│   │       ├── data/
│   │       │   ├── healthy/HS/HS_1/HS_1_3/
│   │       │   │   ├── HS_1_3_raw_data_HE.txt
│   │       │   │   ├── HS_1_3_raw_data_LB.txt
│   │       │   │   ├── HS_1_3_raw_data_LF.txt
│   │       │   │   ├── HS_1_3_raw_data_RF.txt
│   │       │   │   ├── HS_1_3_processed_data.txt
│   │       │   │   ├── HS_1_3_meta.json
│   │       │   │   └── HS_1_3_plot.png
│   │       │   ├── ortho/
│   │       │   └── neuro/
│   │       ├── quick_start/
│   │       └── README.md
│   ├── interim/
│   │   ├── aligned/{trial_id}__aligned.parquet       # 按需由 align_raw_sensors 生成
│   │   └── processed/{trial_id}__processed.parquet   # 可选：官方 processed 转 parquet
│   ├── processed/
│   │   ├── features/{trial_id}__features.parquet     # B/C 生成；当前未生成
│   │   └── quality/
│   │       ├── quality_labels.csv                    # 已生成（给 D）
│   │       └── quality_summary.csv                   # 已生成
│   ├── metadata/
│   │   ├── manifest.csv                              # 每个 trial 的文件清单
│   │   ├── inventory.csv                             # 受试者/队列/设备/采样率汇总
│   │   └── checksums.sha256                          # 原始文件校验和
│   └── external/
│       └── gaitmap/                                  # 其他公开数据集（真值校验用）
├── src/gait/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── quality.py
│   └── plot.py
├── scripts/
├── notebooks/
├── docs/
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── reports/
├── tests/
├── configs/
├── pyproject.toml
└── README.md
```

## 3. 数据分层

| 层 | 路径 | 规则 |
|---|---|---|
| raw | `data/raw/dataset/` | 只读；官方结构与根目录名；不提交到 git |
| interim | `data/interim/` | 由 raw 生成；可随时删除重建 |
| processed | `data/processed/` | 特征/标签；可重建；交付物 |
| metadata | `data/metadata/` | 清单、校验和、数据字典导出 |
| external | `data/external/` | 其他数据集，单独目录，不与主数据混合 |

## 4. ID 与文件命名

### 4.1 官方 ID（原样保留）

| 对象 | 格式 | 示例 |
|---|---|---|
| 组 | `healthy` / `ortho` / `neuro` | `healthy` |
| 队列 | `HS` / `HOA` / `KOA` / `ACL` / `CVA` / `PD` / `CIPN` / `RIL` | `HS` |
| 受试者 | `{cohort}_{subject}` | `HS_1` |
| trial | `{cohort}_{subject}_{trial}` | `HS_1_3` |
| 传感器 | `HE` / `LB` / `LF` / `RF` | `LF` |

> 不要重新编号，不要用 `subject_001` 之类的新 ID；官方 ID 是跨队友、跨数据集连接的主键。

### 4.2 自有文件

- 派生 data 文件：`{trial_id}__{artifact}.{ext}`
  - `HS_1_3__aligned.parquet`
  - `HS_1_3__features.parquet`
  - 双下划线 `__` 是分隔符，因为 trial ID 本身含单下划线。
- 汇总表：`{name}_v{major}.{ext}`，例如 `quality_labels_v1.csv`。
- 带日期的导出：`YYYY-MM-DD_{name}.{ext}`，例如 `2026-11-01_dataset_inventory.csv`。
- 目录/模块：`data_loader.py`、`quality.py`、`plot.py`。

### 4.3 字段命名

| 类型 | 规则 | 示例 |
|---|---|---|
| 官方通道 | `{SENSOR}_{Signal}_{Axis}`（合并后加传感器前缀） | `LF_Acc_X`、`LB_FreeAcc_Z`、`RF_Gyr_Y` |
| 原始单文件列 | 官方列名，不加前缀 | `Acc_X`、`Gyr_Z`、`PacketCounter` |
| 时间 | `t_sec`（秒）、`sample_idx`（行号）、`packet_counter`（设备计数） | `t_sec` |
| 派生指标 | 小写 + 单位后缀 | `step_time_s`、`cadence_spm`、`stride_cv_pct`、`si_pct` |
| 质量标签 | 小写 snake_case | `event_type`、`severity`、`method` |
| 布尔/枚举 | 小写 snake_case | `is_walking`、`quality_flag` |

**单位后缀约定**：`_s` 秒、`_ms` 毫秒、`_spm` 步/分、`_pct` 百分比、`_m_s2` m/s²、`_rad_s` rad/s、`_hz` Hz。

> 官方通道名**不加**单位后缀（保持与官方代码一致）；单位写在 `docs/units_and_frames.md` 和 `docs/data_dictionary.md`。

## 5. 文件格式

| 内容 | 格式 | 理由 |
|---|---|---|
| 原始数据 | `.txt`（tab 分隔） | 官方格式，不改 |
| 对齐/中间表 | `.parquet` | 列式、快、保留 dtype |
| 特征表 | `.parquet` | 同上 |
| 质量标签/汇总表 | `.csv`（UTF-8） | 人可读、易交付 |
| 元数据 | `.json`（官方）/ `.yaml`（自有配置） | 结构化 |
| 图 | `.png`（300 dpi）+ `.pdf`（报告用） | 复用 |

## 6. 数据流

```
raw txt/json
   │  load + 单位/对齐校验
   ▼
interim/aligned/*.parquet
   │  事件检测 + 跨步分割 + 特征
   ▼
processed/features/*.parquet
   │  质量标记（来自 raw 的 PacketCounter / 静立段）
   ▼
processed/quality/quality_labels.csv  ──►  D（异常/分场景分析）
```

## 7. 禁止事项

- ❌ 不要重命名/覆盖 `data/raw/` 下的官方文件。
- ❌ 不要把 raw 数据提交到 git（体积大、许可/隐私）。
- ❌ 不要用 `df.index` 当时间；丢包时行号 ≠ 时间。
- ❌ 不要在字段名里混用中英文。
- ❌ 不要把 `meta.json` 的算法标注称作“金标准”。
- ❌ 不要在 processed 文件上做缺失/丢包检测（官方已插值）；质量检测必须回到 raw。

## 8. 版本与复现

- 每张派生表增加 `schema_version` 列（如 `v1`）。
- 每次批量生成记录：脚本路径、git commit（若有）、输入清单、运行日期。
- 原始数据生成 `checksums.sha256`；重新下载后可校验一致性。
