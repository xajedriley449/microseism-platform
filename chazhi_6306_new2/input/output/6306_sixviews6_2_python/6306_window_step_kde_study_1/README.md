# 东滩 6306 时窗、步长和六视图高斯场

将本目录解压，再把原始 6306_sixviews6_2_python.zip 放到同目录。分析直接读取原包 HTML 中的事件目录、空间边界和 CAD 轮廓，无需启动浏览器。

    python -m pip install numpy matplotlib
    python analyze_window.py 6306_sixviews6_2_python.zip
    python analyze_step.py 6306_sixviews6_2_python.zip
    python slice_and_smooth.py 6306_sixviews6_2_python.zip

第一脚本在前 70% 目录应用密度与空窗规则，后两段报告复核。时窗用相同起报日比较。用 --min-voxels 和 --max-empty 修改规则。第二脚本默认选择满足重叠不超过 2/3、高能事件覆盖至少 95% 的最短步长。用 --max-overlap 和 --min-high-coverage 修改规则。

第三脚本读取两个选择 JSON。默认直接读取原包的 XYZ 格边界（标称 5 m），T 箱 1 h，X/Y/Z/T 高斯标准差为 45/30/20 m 和 0 h。核计算与空间划分沿用原包。X 为 −50 至 1470 m（304 格），Y 为 0 至 535 m（107 格），Z 为 −659.61 至 −288.68 m（75 格，最上一格厚 0.93 m）。内部岩层界面未参与核权重。批量写网格使用约 2.2 GB 临时磁盘空间；只复算指标和图时可用 --no-grids。

调带宽时，把两份选择 JSON 复制到新结果目录，再用 --out 新目录 --sigma 35 35 35 0 --no-grids 重跑第三步。各组分别保存结果。正式选择带宽时先看校准或验证段，留出测试段评估。

## 输出与解释

- window_metrics.csv、step_metrics.csv 和两个 JSON 是窗口与步长选择依据。窗口比较限制在公共起报日，步长比较使用各步长下的全部完整窗口。
- windows.csv 给出时窗起止、分段和事件数。fidelity_by_window.csv 按六视图与两通道报告同窗保真度；future_by_window.csv 按三个空间视图与两通道报告未来窗诊断。逐窗结果以文件顺序的零基 window 编号连接。
- window_grids.npz 的数组名如 raw_XY、smooth_XY，排列为 [窗口, 通道, 纵轴格, 横轴格]，通道依次是计数和已知能量。网格边界及元数据同包保存。六图是同一个核场的边缘投影。
- fig1 至 fig4 各有 300 dpi PNG 和矢量 PDF。正文见 thesis_text.md。
- 同窗相对 L1、RMSE、JS 和分块 log-SSIM 衡量平滑对观测图的改动。极小带宽即可获得高保真，因此应结合未来窗诊断选参。
- 未来窗诊断取同一分段中首个起点不早于当前窗终点的完整目标窗。比较历史原图和平滑图的条件空间对数损失，两者均混入 1% 矩形均匀背景。增益为原图损失减平滑图损失，正值表示平滑基线位置评分较好。每个历史–目标对互不重叠，相邻对仍可能共享事件。
- highEvents 和 highEventGain 分别给出目标窗的高能事件数和位置得分增益。没有目标窗或评分分母为零时留空。空窗表示目录零记录，监测完整性未知。位置诊断未训练 ConvLSTM，也不衡量总次数预测。
