# 同起报神经参照 · 两矿独立路线比测

工作目录 `E:/bye/code/chazhi_st_release_benchmark/decision_neural`。使用原生 5 m 三维网格、统一目标日、相同逐事件键和共享的 D−2 HM 计数率。历史回放中，目录输入截至 D−1，生产输入截至 D−2，现场签收及入库时钟仍待核查。

| 工作面与口径 | 神经空间参照 | 留后天数／C+D 事件 | 计数 NLL／日 | 联合 Poisson NLL／日 |
|---|---|---:|---:|---:|
| 6306 严格目录代理 | D−2 重训 T 集成 | 254／137 | 1.065818 | 7.154282 |
| 6306 已审计日报辅助 | D−2 重训 T 集成 | 313／139 | 0.893337 | 5.904193 |
| 1208 SOS 冻结 | 原生 5 m 两档 ConvGRU 集成 | 120／105 | 1.283819 | 10.709105 |
| 1208 SOS 冻结 | 原 XYZ_MS 集成 | 120／105 | 1.283819 | 12.366384 |

1208 五个神经候选在同一批 56 个验证事件上配对，用条件空间密度 NLL 锁定两档 ConvGRU。按候选次序，原 XYZ、XYZ_M、XYZ_MS、两档 ConvGRU、四档 ConvGRU 分别为 16.39158、16.36098、16.35428、14.89306、15.00258。各个候选的空间场采用三种子概率平均。计数头固定为原档三种子平均 HM，原协议采用 D−8 至 D−2 日进尺及历史目录。新版空间参照沿用 1208 冻结 SOS 队列、同类滞后进尺与静态层序，采用随机初始化三视图 ConvGRU。老参照为原三视图堆叠 CNN 系列。报告保留五个候选和验证选中标记。旧 XYZ 系列的紧预算排名未归档。两档 ConvGRU 的留后 1%／2.5% 完整体素上限分别命中 93／97 条高能事件。 [锁定规则](<E:/bye/code/chazhi_st_release_benchmark/decision_neural/protocol.json>) · [验证选择](<E:/bye/code/chazhi_st_release_benchmark/decision_neural/validation_selection_1208.json>)

6306 沿用同信息重训 T，源编码器为原流程监督预训练暖启动。6306 严格分母对应原归档。日报辅助分母扩展 59 日并补 2 条已有历史高能事件，采用原日报已证实零记录作为受限覆盖代理。扩展日数率来自同一个 D−2 HM 预测档案，严格日期上逐天相同。6306 紧预算保持 T 原有的首次跨界体素规则和真实 Z 尾层厚度。需要与其他排序器配对时应核对实际计入体积。 [6306 初值与起报规则](<E:/bye/code/chazhi_st_release_benchmark/T_REFERENCE.md>) · [日报辅助日历](<E:/bye/code/chazhi_st_release_benchmark/report_assisted_6306/evaluation_days.csv>)

联合损失为逐日 Poisson 次数 NLL、逐震体素质量 NLL 之和与阶乘校正的合计。校正为逐格计数对数阶乘之和减去日计数对数阶乘。零事件日保留次数率惩罚。验证了旧联合分解、源行、格索引、种子集成、原始 89 个流式评分日凭据的 SHA-256，以及其和汇总表 1,288 条 ConvGRU 逐震记录的逐字段相等。 [逐日 6306](<E:/bye/code/chazhi_st_release_benchmark/decision_neural/daily_6306.csv>) · [逐日 1208](<E:/bye/code/chazhi_st_release_benchmark/decision_neural/daily_1208.csv>) · [输入输出哈希](<E:/bye/code/chazhi_st_release_benchmark/decision_neural/audit.json>)

复现命令

```powershell
& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B .\rebuild.py
```
