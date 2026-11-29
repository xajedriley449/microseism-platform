# 从旧项目复制什么

迁移由 `python -m src6306.migrate` 执行。新旧目录必须独立。仅复制，不移动、不删除、不写入旧项目。所有复制项记录来源路径、目标路径、文件大小和SHA256；同内容跳过、不同内容报错。

## 直接文件

| 旧项目路径 | 新项目路径 | 目的/必要性 |
|---|---|---|
| `data/6306_all.csv` | `data/raw/6306_all.csv` | **必需**，唯一事件主来源；扩展名不代表真实文件类型 |
| `data/6306_xyzet_rotated.csv` | `data/reference/6306_xyzet_rotated.csv` | 建议，新旧坐标逐事件对照；不用作主来源 |
| `data/img/GongZuoMian6306.png` | `data/reference/GongZuoMian6306.png` | 建议，现有工作面底图；仍需控制点复核 |
| `data/data_trans copy-6306.py` | `data/reference/legacy_rotation_source.py.txt` | 旋转来源留档，作为文本，不导入执行 |
| `data/all2in2xyzet-6306.py` | `data/reference/legacy_conversion_source.py.txt` | 原始字段和时间处理来源留档，不导入执行 |
| `risk_6306_mining/source/reports_raw.csv` | `data/raw/production/reports_raw.csv` | 推进日报提取表；此阶段只保存，不自动决定推进方向 |
| `risk_6306_mining/source/source.json` | `data/raw/production/source.json` | 日报来源和SHA256 |

不迁移训练输出、checkpoint、旧risk模块、旧缓存或旧环境。已经清洗/插值的日图像不作为新项目基础。

## 地质资料：默认core模式

将下列旧 `data/4.23东滩` 内资料复制到新 `data/raw/materials`，保持相对目录。精确选择规则写在 `src6306/migrate.py` 的 `CORE_MATERIALS` 中；文件夹会完整复制，不只复制列表中的示例文件。

| 文件夹/资料 | 主要用途 |
|---|---|
| 地质和开采技术资料 → 矿井基本情况、采掘工程平面图 | 2024年4月采掘工程平面图DWG；工作面及附近构造配准 |
| 地质和开采技术资料 → 地质资料 | 含钻孔柱状图；6D2柱状图和6D2岩体参数图都在此范围 |
| 研究报告 → 地应力测试报告 | 三、六采区地应力资料 |
| 研究报告 → 矿井地质报告（含水文） | 矿井生产地质报告 |
| 研究报告 → 结合钻孔柱状的岩体力学测试报告… | 6D2地质孔测试报告等；该Word单文件约172MB |
| 研究报告 → 地震勘探及精细解释报告 | 6、7采区精细解释资料 |
| 防冲设计 → 冲击倾向性测试报告 | 煤岩冲击倾向性与试验依据 |
| 防冲设计 → … → 63上06工作面冲击危险性评价及防冲设计.doc | 本工作面地层、开采条件和风险背景 |

原始文件夹可能已经重命名；脚本会打印 `MISSING`，不会把缺失当成已迁入。需要时用 `--materials all` 复制整个 `data/4.23东滩`，包括规程、措施等后续核查资料；容量超过1GB属于正常情况。`--materials none` 可只跑几何首检，之后再补拷贝地质资料。

脚本不会自动从DWG构造地层，也不会把文档中出现的“砂岩”直接映射到某个体素。

## 预览与手动迁移

先预览复制计划而不生成目标文件：

```text
python -m src6306.migrate --old "E:\bye\code\chazhi_6306_new" --materials core --dry-run
```

如果手动复制，请严格采用上表目标路径，之后运行 `start.ps1 -SkipMigration`。不得把原始XYZ直接另存为“旋转后”文件放入raw目录。

生产日报原始Excel若仍在别处，可后续放到 `data/raw/production/original/`；当前只迁移已定位到的提取表及来源记录，未假定原始Excel已在旧项目。
