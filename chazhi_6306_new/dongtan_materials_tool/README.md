# 东滩煤矿资料清点与文本提取

用于读取 `data/4.23东滩` 的混合格式资料，为6306论文建立可追溯的阅读索引。程序只读原资料，在新输出目录保存清单与文字；不训练模型，不更改数据标签，不安装软件，不上传资料。

## 一次运行

将本文件夹 `dongtan_materials_tool` 放到项目根目录，与 `data` 同级。在原来的 env2 环境和项目根目录运行：

```powershell
.\dongtan_materials_tool\run_materials.ps1
```

也可以直接运行Python：

```powershell
python .\dongtan_materials_tool\extract_materials.py --root ".\data\4.23东滩" --out ".\output_6306_materials_v1"
```

每次创建新的session，不覆盖上次结果；异常退出的session保留 `progress.jsonl`。目前不做断点跳过，重跑会重新提取，并保留两次结果。

## 运行后

读取 `output_6306_materials_v1/LATEST.json` 可找到本次session。告诉助手“资料提取完成”，助手就可以通过VS Code读取：

- `SUMMARY.json`：格式统计、提取状态、失败原因。
- `index/files_*.json`：分块文件索引，含来源路径、SHA256、优先级和文字文件位置。
- `documents/<id>/part_*.txt`：每块不超过48KB的正文，保留来源和定位。
- `documents/<id>/metadata.json`：图像存在情况、工作表信息、限制。
- `index/keyword_hits_*.csv`：6306、六采区、微震、断层等关键词索引，仅用于定位。
- `inventory.csv`：总清单；按哈希识别完全相同的重复文件，原件不删除。
- `materials_text_index.zip`：可回传的提取结果，不含原始文档、CAD、波形。

`initial_inventory.json` 是2026年11月1日通过VS Code目录工具获得的初步清单：556个文件、44个目录，未展开RAR内容，也未读取正文。这不是本程序运行结果。

## 格式与覆盖边界

| 格式 | 处理方式 | 保留的定位与限制 |
| --- | --- | --- |
| DOCX | Python标准库解析OOXML | 正文段落、表格行、页眉脚注等；不是物理页码，图片/修订需复核 |
| PPTX | 按演示顺序提取幻灯片及备注 | 幻灯片号；图像、图表和排布尚未视觉核验 |
| XLSX | 读取保存值、公式及缓存，不重算 | 工作表、行号、单元格；日期可能为序列号，需结合原表样式解释 |
| DOC | Windows安装了Microsoft Word时只读提取 | 导出文字行；没有Word或转换失败会单独记录 |
| XLS | 优先xlrd；否则Windows Excel；伪装文本则直接解码 | 工作表/行列。Office后备读取可能重算公式，不能当成历史缓存核验 |
| PDF | 已安装pypdf、PyMuPDF或pdftotext之一时提取 | PDF页号；低文字页标记，未自动OCR或看图 |
| DWG/DXF及图片 | 清点、哈希、待看图登记 | 未解析几何、图层、比例或坐标，不假装已读懂 |
| W波形 | 清点、哈希 | 未解码波形；配套表默认仅前100行，明确标为部分提取 |
| RAR/ZIP/7Z | 登记压缩包 | ZIP可列成员，RAR可在装有rarfile时列成员；不解压，不把内部内容算已读 |

Python 3.9以上即可运行基础部分。可选依赖缺失时程序继续并明确报告，不会静默跳过或自动安装。若结果提示需要PDF/XLS解析器，可在原环境自行执行：

```powershell
python -m pip install pypdf xlrd rarfile
```

这不是首次运行的前置条件。没有Microsoft Word时，旧DOC仍需单独转换；WPS是否提供兼容COM未作保证。用 `-NoOffice` 可禁止Office自动化。Office打开设置只读、禁用VBA宏、禁止更新链接，不保存原文件；受保护、损坏或弹窗文件可能失败。默认单文件Office超时120秒，不会强制终止用户已有的Office进程。

源码中的Office参数依据：

- https://learn.microsoft.com/en-us/office/vba/api/word.documents.open
- https://learn.microsoft.com/en-us/office/vba/api/word.application.automationsecurity
- https://learn.microsoft.com/en-us/office/vba/api/excel.workbooks.open

## 阅读与写作约定

`text_extracted`只表示机器获得了文字，不表示已人工核实。清点优先级按路径推断，也不是内容结论。优先阅读6306/63上06防冲设计、防冲措施、六采区报告和微震培训；具体数值回原表和原图核对。只要出现失败、乱码、部分提取、扫描页、CAD或波形，就保留覆盖缺口。

2024年的测站移动记录不能自动证明2020—2023年的台站配置；2024年采掘图也不能直接作为所有历史时点的已知输入。其他工作面的资料只用于背景对照，不能并入6306标签。

本轮目的是补充论文工程依据，不自动开启地质特征实验、波形建模或新增训练。
