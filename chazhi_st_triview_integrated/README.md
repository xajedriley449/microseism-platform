# 逐震历史引导的高能矿震三视图预测

该入口在工作面的原体素网格上复算论文模型。逐震目录提供空间参考概率，三视图提供条件校正，单独的次数模型给出全天预计次数。输出的体素预计次数等于位置概率质量乘以全天预计次数。原模型、训练锁、地层与采动资料由兄弟项目提供。

## 复算两个论文工作面

在 `E:\bye\code\chazhi_st_triview_integrated` 打开 PowerShell。使用现有 `env2` 的 CUDA PyTorch 环境，1208 的原三视图权重采用 BF16 推理。

```powershell
$fusionPython = 'D:\ProgramData\miniconda3\envs\env2\python.exe'
& $fusionPython -X utf8 -B predict.py --site 6306 --date 2023-06-09
& $fusionPython -X utf8 -B predict.py --site 1208 --date 2023-04-01
```

输出位于 `cases`。默认使用 6306 的 D−2 HM 校准集合均值和 1208 的 H0 冻结集合均值。需要固定路线 3 的次数以单独比较空间时，增加 `--count-model route3`。需要提供外部的同日全天预计次数时，使用 `--mu-cd`。

`p_zyx`、`expected_count_zyx` 和 `reference_p_zyx` 分别保存校正概率、体素预计次数及逐震参考概率。三维数组按 Z/Y/X 排列，物理格边由 `x_edges`、`y_edges`、`z_edges` 给出。`budget_fractions` 对应 1%、2.5%、5% 和 10%，沿 `mask_zyx` 和 `reference_mask_zyx` 的首轴依次存储选区。案例 JSON 记录实际体积份额、事件命中、各投影总量和冻结输入摘要。

## 两种校正

- 6306 在逐震参考概率的对数上加用验证期选定的第 20 轮三视图校正量，再归一化。模型使用起报前九日目录，新增采动几何采用 D−2，地层以参考层序表示。6306 按物理体积累加至首次达到预算，包含顶部非标准格厚。
- 1208 将逐震参考场的垂向尺度调整为 3.5 m，将含采动和层位特征的三种子 XYZ_MS 集合概率以 0.10 权重与调整后的参考场作对数融合。再施加分档对数概率限制，使参考场原有 1% 和 2.5% 关注体素集合在校正后可精确复现。1208 等体积格按不超过预算的整格数处理。

## 完整空间复核

```powershell
& $fusionPython -X utf8 -B predict.py --site 6306 --verify
& $fusionPython -X utf8 -B predict.py --site 1208 --verify
```

`--verify` 复算两工作面已冻结评价队列的全部有目标事件日期，并逐条核对事件 ID、源行、体素索引、格概率 NLL 和紧预算命中。对于日次数为零的合格归档日期，可用 `--date` 复算空间场与当天预计次数。当前批次按冻结日历构建，现场连续发布还需要独立的入库时间与实时采动版本记录。

## 更新软件回放

复算上述两个论文案例后，在本目录运行下面的导出命令。导出器核对案例和来源摘要，再将两个版本同时写入软件回放的数据文件和可直接打开的单文件页面。

```powershell
& $fusionPython -X utf8 -B '..\microseism-platform\scripts\export_thesis_replay.py' --integrated-dir '.\cases' --standalone-html '.\replay\高能矿震联合模型回放.html'
```
