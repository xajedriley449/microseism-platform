# chazhi_6306_new2

6306工作面研究的独立新起点。当前交付的是**第一阶段：原始资料迁移、工作面/微震空间核对、三维网格草案和地质资料接入接口**。

旧项目保持原样。本项目不依赖旧实验模块，不包含旧模型、权重或训练结果。本阶段不训练网络。

## 现在怎么用

将整个 `chazhi_6306_new2` 文件夹解压到旧项目旁边，例如：

- 旧项目：`E:\bye\code\chazhi_6306_new`
- 新项目：`E:\bye\code\chazhi_6306_new2`

不要解压到旧项目内部。压缩包已包含完整新代码、配置、说明、空白资料表和你提供的王子霖论文；你电脑上的原始微震、底图及地质文件由下面的脚本本地复制，未装入此压缩包。

在新项目的终端运行（Python 3.10及以上，已有 `env2` 可以继续用）：

```powershell
conda activate env2
cd E:\bye\code\chazhi_6306_new2
python -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\start.ps1 -OldProject "E:\bye\code\chazhi_6306_new"
```

脚本会复制资料、校验SHA256、运行测试，再生成真实数据的审计报告。大地质文档复制可能耗时数分钟。已复制且内容相同的文件会跳过；不同内容的同名文件不会被覆盖。

你无需先手动挑选和搬文件。完整迁移表在 [docs/MIGRATION.md](docs/MIGRATION.md)。原始目录是唯一的必需文件，底图与地质资料缺失会被明确记录，不会由程序编造。

如果希望把 `data/4.23东滩` 整个资料包一起保留：

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 -OldProject "E:\bye\code\chazhi_6306_new" -Materials all
```

修改配置或补充资料后只重新审计：

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 -SkipMigration
```

不用PowerShell也可逐步执行：

```text
python -m src6306.migrate --old "E:\bye\code\chazhi_6306_new" --materials core
python -m unittest discover -s tests -v
python -m src6306.audit --config config/project.json
```

## 跑完看什么、发回什么

终端会打印报告和反馈包路径。也可查看 `outputs/latest.json`。

| 文件 | 用途 |
|---|---|
| `outputs/stage01_时间戳/REPORT.html` | 双击查看四视图、三维图、越界数量和下一步待核事项 |
| 同目录 `feedback.zip` | 下一次发回这个包；无需再打包整个项目 |
| `events_local.csv` | 有效事件主表，包含原坐标、局部坐标、时间、能量、来源行及网格编号 |
| `rejected_rows.csv`、`duplicates.csv` | 异常记录与完全重复记录，留痕待复核 |
| `old_rotation_comparison.csv` | 有旧旋转目录时，逐事件核对新旧旋转结果 |
| `outside_study_domain.csv` | 网格外事件，仍保留在事件主表中 |
| `grid.json` | 边界、分辨率、体素数、体积、索引规则、坐标系及唯一网格ID |
| `daily_voxel_band_fields.csv` | 四个能级各自的计数、能量和、最大单事件能量，稀疏长表 |
| `voxel_collisions.csv` | 同日同体素同能级含多次事件的组，用于检查聚合造成的信息合并 |
| `geology_*.csv`、`borehole_intervals_local.csv` | 地质资料覆盖、问题和已核实钻孔分层 |
| `materials_inventory.csv` | 实际迁入的原始地质资料目录 |

即使审计失败，也会尽量生成 `ERROR.json` 和 `feedback.zip`，保留具体错误。若依赖安装或迁移阶段就失败，直接保留终端报错。

## 这一步已经实现、尚需落实的内容

| 内容 | 当前状态 |
|---|---|
| 新项目源代码、目录、自动迁移、报告生成 | 已实现并通过合成数据测试 |
| 原始目录内容识别 | 已实现；兼容实际是Excel却命名为CSV的旧目录 |
| 坐标旋转及逆变换 | 已实现；旧参数作为初值，仍待CAD控制点验证 |
| 真实工作面多边形 | 空白模板，需从CAD提取实测顶点 |
| 研究域与体素网格 | 可运行草案；默认50×50×25米，不能视为最终分辨率 |
| 地质资料复制、钻孔/分层/体素接口 | 已实现；没有坐标和高程依据的岩性仍为未知 |
| 完整6306三维地层模型 | 尚未建立，需完成空间化和地层相关对比 |
| 新预测模型 | 尚未开始，等空间基础确定后再做 |

完整步骤见 [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md)。本阶段先把空间基础做实，不叠加新的预测实验。

## 目录用途

| 目录 | 内容 |
|---|---|
| `src6306/` | 独立读取、迁移、空间、网格、地质、报告代码 |
| `config/` | 所有路径和坐标参数，避免散落在多个脚本里 |
| `data/raw/` | 原始目录、生产记录、地质资料；只读使用 |
| `data/reference/` | 旧旋转目录、底图、来源脚本文本；仅用于对照 |
| `data/geometry/` | 工作面顶点、CAD控制点 |
| `data/geology/` | 钻孔、分层、网格岩性记录模板 |
| `references/` | 已提供的参考论文及来源说明 |
| `outputs/` | 每次独立运行结果，不覆盖前一次 |
| `tests/` | 数据守恒、边界、坐标与迁移校验 |

使用VSCode打开包中的 `chazhi_6306_new2.code-workspace`。以后只在这个新工作区推进。
