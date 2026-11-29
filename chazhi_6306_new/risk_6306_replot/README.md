# 6306 案例图物理坐标重绘包

这是独立后处理工具，支持 `risk_6306_total_energy` 与 `risk_6306_derived_grade` 的已完成实验。不训练、不运行模型推理、不重建训练数据，不覆盖原脚本、预测、结果图或协议文件。只需要 numpy、pandas、matplotlib；现有 env2 即可，无需 GPU。

## 最短运行步骤

把本包中的 `risk_6306_replot` 整个文件夹放到 `E:\bye\code\chazhi_6306_new`，与 `risk_6306_total_energy` 并列。在已激活 env2 的项目根目录运行：

```powershell
python .\risk_6306_replot\replot_cases.py
```

默认读取 `output_6306_total_energy_v1\full`，固定 seed42，输出全部高能事件日的计数图与能量图，每张含 XY/XZ/YZ 投影，以及基线、总能量辅助、实测三列。当前实际实验应为 10 个案例日、20 张 PNG 和 20 张 SVG。输出在 `output_6306_replot_v1` 下的新时间戳文件夹，最后显示确切位置，并自动生成 `replot_results.zip`。默认保留原案例集合，不挑表现好的日期。

PowerShell 包装入口也可用：

```powershell
.\risk_6306_replot\run_replot.ps1
```

## 具体改变

1. X/Y/Z 用保存的真实网格边界，单位为米，横纵等比例；Z 保留目录原坐标，不擅自改成深度。
2. 灰色表示研究域外；白色表示研究域内恰好为零；正值使用对数色标。
3. XY 按真实研究域多边形裁切边界单元；不把边界格按整格面积扩展到域外。
4. 同一投影行的各模型与实测共用色标，避免各自自动拉伸产生虚假的视觉优势。
5. 青色空心圆叠加案例日真实事件位置，属于事后评价信息；青色边线明确表示研究域。
6. 每列给出原始计数/能量总和。自动检查三个投影的总和均等于原三维场总和。
7. 输出 220 dpi PNG 和可编辑 SVG。计数图为期望事件数，能量图为 J/投影单元；不是每平方米密度图。不同日期允许不同色标，不能跨日只凭颜色比较大小。

原研究域在局部坐标下仍会倾斜，这是正确几何。此工具不会使它铺满外接矩形，也不会再次旋转事件、填充角落或平滑实测事件。它解决的是原图中坐标、比例、掩膜语义不清的问题。

当前没有自动叠加 `GongZuoMian6306.png`：未经核对的截图不能直接拉伸到整张网格。研究域也不能冒充工作面轮廓。叠加工作面需使用已核对的同坐标系边线或具有配准信息的图像。

## 可选命令

仅画当前讨论的两个日期：

```powershell
python .\risk_6306_replot\replot_cases.py --dates 2023-04-18 2023-09-10
```

重绘等级辅助实验：

```powershell
python .\risk_6306_replot\replot_cases.py --run .\output_6306_derived_grade_v1\full
```

其他随机种子、中能级、指定评价日或只输出能量图：

```powershell
python .\risk_6306_replot\replot_cases.py --seed 43
python .\risk_6306_replot\replot_cases.py --band 2 --dates 2023-04-18 2023-09-10
python .\risk_6306_replot\replot_cases.py --fields energy --formats png
```

纯检查：

```powershell
python .\risk_6306_replot\replot_cases.py --check-only
```

若完整实验文件夹被移动，使用 `--run` 指向它；旋转输入目录也被移动时另加 `--source-run`。原始输入文件的哈希必须匹配，不能拿另一次实验的同名文件替换。

## 输出与校验

- `figures/`：各日期的计数、能量 PNG/SVG。
- `projection_totals_check.csv`：原场总和和三个投影总和。
- `plot_scales.json`：每张图各行色标上下限。
- `replot_audit.json`：输入哈希、坐标审计、所画日期、种子及渲染规则。
- `replot_results.zip`：新图与上述检查记录。

程序核对原结果清单、预测哈希和协议标识、预测日期与顺序、三维形状、观测事件所在格、域外预测为零，避免读错实验或转置坐标。原结果包省略了 `predictions/*.npz`，所以不能仅凭上传聊天的 `total_energy_results.zip` 重绘预测；必须在保留完整实验的本机运行。

这些案例只用于展示，不替代全日历评价，也不重算或改变论文的统计结论。

已完成 5 项回归检查：非方形张量的投影方向与总和、全零/常量色标、完整重绘与原文件不变、预测文件损坏拦截、域外非零预测拦截。另外已用真实 A/B 事件表核对 14,153 个域内事件与实际 16×16×21 网格的索引；这不等于已经重绘本机的真实预测。自行运行测试可用：

```powershell
python -m unittest discover -s .\risk_6306_replot -p "test_replot.py" -v
```

## 研究目标建议

共同研究问题可以表述为：“分能级计数—能量耦合建模能否兼顾高能微震空间定位与能量规模估计？”

定位与能量都保留，分别报告。定位评价至少同时看固定物理体积预算覆盖率和空间概率评分；能量评价同时看误差与总量偏差。一次总能量辅助损失实验出现取舍，不等于共同目标不可行。反之，某项指标改善也不能自动称为联合性能提高。现有 A/B 已多次查看，应如实标明探索性，不重新挑选指标包装为独立确认。当前先完成图表规范化和已有三组对照整理，不自动追加辅助损失搜索。
