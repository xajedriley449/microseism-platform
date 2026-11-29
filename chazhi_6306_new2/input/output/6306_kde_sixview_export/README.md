# 东滩 6306 · 全时窗六视图与带宽搜索

把原来的 `6306_sixviews6_2_python.zip` 放到解压后的目录。这个原包提供目录、CAD 研究区和 XYZ 格边界。

```powershell
python -m pip install numpy matplotlib
python slice_and_smooth.py 6306_sixviews6_2_python.zip --bandwidth-json results/bandwidth_choice.json --compare-default --png --no-grids
```

保留默认 72 h 时窗、24 h 步长、1 h 时间箱和原包标称 5 m 空间格。命令为全部完整窗口分别输出频次和能量各一张六视图拼图，包含 XY、XZ、YZ、TX、TY、TZ。1429 窗共 2858 张 PNG，空窗也导出。PNG 在 `results/png/`。文件名包括零基窗口编号与起报时间。用 `--raw-png` 在同一张 PNG 加入原始格网，每个投影的原图和估计图共享色标。色标按窗、通道、投影自适应，用于看细节，跨窗数值比较请读色标或数组。去掉 `--no-grids` 会额外写出六投影 NPZ，临时数组约占 2.2 GB。`--png-limit 3` 只限制导图，用于预览，CSV 仍处理全期。

## 改参数

直接指定 `--sigma 45 30 20 0 --mix .75`，并省略 `--bandwidth-json`。前三个带宽单位 m，第四个单位 h。建议用不同的 `--out` 存放各次运行，并将两份时窗、步长选择 JSON 复制到相应目录。

重新搜索带宽运行

```powershell
python tune_bandwidth.py 6306_sixviews6_2_python.zip
```

默认在前 70% 的校准段比较候选，抽取相互不重叠的 72 h 目标窗。先用校准段平均相对 L1 限制同窗变化，默认上限是旧带宽的平均 L1。在合格配置中选择三个空间投影上的逐事件频次位置平均对数得分增益最高的一组。可用 `--max-l1` 收紧约束，用 `--objective high_gain` 改为按高能事件位置选参。可重复传 `--candidate X Y Z T` 指定搜索范围。冻结参数后再看验证段和测试段。若需要改时窗和步长，先依次运行 `analyze_window.py` 和 `analyze_step.py`，两个命令都接同一个原包路径。

## 核与指标

- 旧版采用 X/Y/Z 三维带宽，T 轴只落入事件本身的时间箱。T 带宽大于零时才沿四轴平滑。程序按格边界积分高斯核，在 XY 工程区掩膜和窗边界内重新归一化，从同一共同场计算六个边缘投影。内部岩层界面未进入核计算。
- `--mix` 是进入高斯场的比例，剩余质量保留在原始格。两通道均守恒。已知能量按事件加权，缺失能量只计入频次。
- `fidelity_by_window.csv` 给出六个投影、两个通道的相对 L1、JS、分块 SSIM 等。`l1ImprovementVsDefault` 为旧版 L1 减本次 L1，正值表示更贴近原始落格。完全保留原始落格会使 L1 为零。
- `future_by_window.csv` 取同分段内首个起点不早于当前窗终点的完整目标窗。评价 XY、XZ、YZ 条件位置，统一混入 1% 矩形均匀背景。正 `gain` 表示平滑比直接落格得分高，正 `gainImprovementVsDefault` 表示本次比旧带宽得分高。高能事件另列得分及分母。末端无配对或目标窗无可评分事件时留空。全期逐窗表的相邻配对可能共享事件，不适合当作独立样本。
- 校准搜索比较的是平均表现。逐窗指标可据实核查增减。未来位置诊断是历史场外推基线，未训练 ConvLSTM，也未检验事件总量或未来时刻。
