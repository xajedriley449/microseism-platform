# chazhi_1208_new6

石拉乌素 1208 的并行项目。与 `chazhi_6306_new6` 共用 A/B/C/D 能量阈值、C+D 目标、9 日历史窗口和结果文件命名。两个工作面各自持有事件、坐标、地层和进尺数据。

| 目录 | 内容 |
|---|---|
| `config/` | `domain.json` 记录坐标范围和格网口径，`methods.json` 记录第一轮探索窗口 |
| `data/raw/` | 源材料快照和 SHA-256，含原目录、续表、采掘图、报告逐日对账和 K47 依据 |
| `data/source/` | `events_local.csv` 为唯一事件入口。另有 `daily_catalog.csv`、`reports_raw.csv`、配准和地层索引 |
| `data/reference/figures/` | 1208 微震 CAD 叠图与 K47 原图局部 |
| `input/output/` | 可离线打开的多时间窗口微震六视图 |
| `src/`、`scripts/` | 对账、坐标转换和准备脚本，输出可复算 |
| `reports/data_preparation/` | 数据核查与全目录 XY 5 米格网的四能级整数计数 |
| `results/new6_daily_count_baseline_v1/` | 次日计数基线逐日预测、指标、核查和图件 |
| `results/new6_spatial_pilot_v1/` | 单、双、三视图与采动、K47 配对消融，共 15 次 CUDA 训练和留后评价 |
| `results/new6_count_heads_v1/` | 九日历史、滞后进尺和长记忆的 9 次次数训练、验证选型及固定空间联合评价 |
| `results/new6_energy_pilot_v1/` | 累能日总量的 6 次训练、自然对照和冻结空间能量分配 |
| `registries/` | 当前证据和模型状态 |

## 当前数据口径

- 合并目录有 7,437 条事件。A/B/C/D 分别为 4,129、3,010、295、3。原始 3,764 行保留原行号与事件 ID。续表经核实重合的 512 行，后段 3,679 行去掉 6 条完全重复，新增 3,673 条，保留原工作簿行号。
- 663 个日历日中，413 天有目录事件，186 个空白日由同日全日 SOS 日报核实为零，另外 64 个空白日的计数目标仍待核。日报累计进尺与早期资料分别保留，日报进尺记录延伸到 2023 年 9 月 26 日。
- 全目录 XY 5 米统计范围是 `config/domain.json` 的 `catalog_preview_xy`。正式 XYZ 域和计算域掩膜仍待核。K47 提取表有 49 个已配对岩性的绘图层段，SOS 与 K47 的高程基准仍待联测。

## 多时间窗口微震六视图

- [sixviews5_2](input/output/sixviews5_2.html) 可在 XY、XZ、YZ、TX、TY、TZ 六张图上查看事件点、频次、累积能量和二值占据，支持时窗与步长设置、播放、缩放和 PNG 导出。
- [sixviews5_3](input/output/sixviews5_3.html) 另支持 A/B/C/D、C+D 和 A+B 筛选。六张图及格网汇总使用同一批筛选结果。

两页可直接在浏览器里打开，内嵌截至 2023 年 11 月 9 日的 7,437 条目录事件。工程模式可分别开关工作面线和 K47 岩性色带。

- **工作面线**采用六张已配准 SOS 日图的采空区前缘作为控制。XY 上的实线为日图判读结果，虚线为累计进尺内插或外推。累计进尺回退、与日期控制点矛盾或缺测的日期留空。XZ 和 YZ 显示窗口起始日的轴向位置和横向跨度，TX 和 TY 按日显示。原始日进尺和累计进尺仍在图下方显示。来源、图像哈希、取点和换算系数见 [日图控制点](config/sixviews_face_anchors.json)。
- **岩性色带**在 XZ、YZ 和 TZ 中水平延伸 K47 单孔层序。色带保留 B–B′ 剖面标高，以数值和 SOS 原始 Z 同轴对照。双击色带可查看岩性、标高区间和证据，也可一键放大煤层附近。K47 单孔层序用作图件参照，精确垂向联测仍待核。

图件汇总采用描述性格网。目录缺记录的待核日和日报确认的零事件日分别显示。

在 `env2` 中运行 `python scripts/build_sixviews.py` 可从本项目数据重建两页。

## 第一轮计数基线

比较固定均值与前 9 日事件均值。固定均值取 2023 年 3–5 月，6 月用于验证，7 月用于评价。后两段 61 个目标日的 C+D 次数均与同日报告数值一致。比较采用全目录 C+D 次数，使用前一自然日及更早的记录，属于本矿早期探索性对照。

在 `env2` 环境的项目根目录运行以下命令即可从冻结源快照复算。

```powershell
python scripts/prepare_inputs.py
python scripts/run_daily_count_baseline.py
```

## 第一轮空间模型配对实验

[试验配置](config/spatial_pilot.json) 单独冻结描述性 XYZ 格网和训练、验证、留后评价日期。所有空间模型使用同一批 C+D 事件，历史输入取前 9 日 AB 和 C+D 的原始投影计数。比较 XY、XY+XZ、三视图、三视图加滞后日进尺、三视图再加 K47 静态层序，并保留原始 AB、C+D 历史计数热点。三个随机种子独立训练，检查点按验证期指标选择。

本轮已完成 15 次正式 CUDA 训练和 105 个留后事件的配对评价。各模型权重在 1208 上独立初始化训练。历史热点的同分格按固定索引顺序选入预算，空历史回退为均匀质量。见 [试验小结](results/new6_spatial_pilot_v1/阶段小结.md)、[训练记录](results/new6_spatial_pilot_v1/training/runs.csv) 和 [空间配对差值](results/new6_spatial_pilot_v1/evaluation/paired_deltas.csv)。

用 `env2` 运行以下命令。结果目录为 `results/new6_spatial_pilot_v1/`，训练历史和最优、末轮检查点存于 `training/`，独立的逐事件评价存于 `evaluation/`。

```powershell
python scripts/run_spatial_pilot.py --preflight
python scripts/run_spatial_pilot.py --stage all
```

## 同样本次日期望计数场基线

在空间试验同一批日期上，以训练期固定均值和前 9 日 C+D 均值估计日总量 `μ`，配合已选定的三视图概率场形成 `λ=μp`。按 3 月验证期日计数 Poisson NLL 选择前 9 日均值。在留后 120 日上，它的日 Poisson NLL 为 1.2886，固定均值为 1.5879。零事件日纳入联合体素 Poisson 计算。 [次数指标](results/new6_factorized_count_baseline_v1/count_summary.csv) · [联合指标](results/new6_factorized_count_baseline_v1/joint_summary.csv)

使用 `env2` 运行 `python scripts/run_factorized_count_baseline.py --verify-case` 可重算日指标和联合指标，并在 CUDA 上回放一个冻结空间场核对三视图总量守恒。批量联合得分由已存逐事件空间分值精确复算。

## 次日总次数配对试验

H0 用前 9 日 AB 和 C+D 次数，H 增加 D−8 至 D−2 的进尺，HM 再增加以 60 日为衰减尺度的 C+D 活动记忆。三组共用 29→32→1 的次数头，同种子初始化一致。长记忆按已知日归一化，已核实的零事件日保留为零。每组独立训练三个种子，3 月验证期按完整日 Poisson NLL 选型。

验证选中 H0。4–7 月同一批 120 日中，H0 的 Poisson NLL 为 1.2485，前 9 日均值为 1.2886。四个月配对区间跨零，现有样本给出小幅改善的点估计。固定纯三视图 XYZ 概率场后，用 H0 接入 `λ=μp`，逐种子平均的联合体素 Poisson NLL 为 12.5825/日。 [次数试验小结](results/new6_count_heads_v1/阶段小结.md) · [验证期选型](results/new6_count_heads_v1/selection_count.json) · [固定空间场守恒核查](results/new6_count_heads_v1/frozen_case_check.json)

在 `env2` 中运行 `python scripts/run_count_heads.py` 可在 CPU 上复跑九次次数模型训练并重算配对结果。

## 次日 C+D 累积能量小试

同一批日期上，日总能量按 3 月验证 RMSE 选中直接 Huber 预测，留后表现与两个自然基线接近。空间部分从验证选中冻结 XYZ 概率场，其留后 5% 和 10% 体积选区分别捕获 92.32% 和 96.07% 的目录 C+D 能量。验证和留后均无 D 级事件。 [能量小结](results/new6_energy_pilot_v1/阶段小结.md) · [东滩既有结果复核](results/new6_energy_pilot_v1/6306既有能量结果复核.md)

能量预测留作研发记录，本稿范围采用 C+D 频次计数场。能量分档和 HTML 中的目录累能回放作为数据口径及可视化功能记录。

在 `env2` 中运行 `python scripts/run_energy_pilot.py` 可复算日总量试验和空间回放。日总量训练使用 CPU，空间评价使用 CUDA 回放已冻结权重。
