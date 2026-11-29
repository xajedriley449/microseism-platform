# 第二版与近期多视图结构对照

## 结论先行

第二版正式 `direct_xyz` 已经是多视图联合模型，不能在近期实验失败后改称“此前不算融合”。它把 XY、XZ、YZ 三个历史投影分别编码，先把 XZ/YZ 的四个固定高度箱广播到 XY，再与 XY 特征融合；同时用完整 75 个 Z 格生成条件高度，最终得到同一个三维强度场 `lambda[k,z,y,x]`。近期 RX 和 B 也是融合结构，但问题、输出和可训练范围不同：RX 是冻结主干后的单向 XZ→XY 残差；B 是冻结 XY/XZ 主干后的双向跨视图读取，两个方向各有独立 attention 与 head。B 的融合资格成立，但它没有检验“共享可训练表征被两个损失共同塑造”。

因此，“旧三视图有效”与“近期两视图没有稳定增益”不矛盾，也不能只归因于视图数量。三者并非严格消融：训练能级、输出对象、主干是否更新、目标函数、选择规则和评价单位都不同。

## 正式调用链核对

1. `src/run_rect5m_xyz_main.py:16,33,51-58` 调用 `run_fouryear_xyz_projection`，正式方法名为 `direct_xyz`。
2. `src/run_fouryear_xyz_projection.py:16,49-61` 表明 `StructuredXYZModel` 继承 `KdeInputModel`。
3. `src/run_fouryear_kde_input.py:47-53` 是父类实际实现：XY 使用 `WideXYBranch`，XZ/YZ 使用 `Branch`；三支都是时序卷积门控编码，随后将四箱 XZ/YZ 广播至 XY 并融合。`Branch` 的具体门控循环见 `src/run_fouryear_threeview.py:47-67`。这里的门控是 **ConvLSTM 式时序门控**，不是跨视图融合门控，也不是 attention 权重。
4. `src/run_fouryear_xyz_projection.py:53-58` 覆盖父类输出：四箱 XZ/YZ 参与 XY 融合；完整 75 格 XZ/YZ 特征进入条件高度 `lrz`；`mu,lxy,lrz` 共同定义三维场。
5. `src/run_fouryear_xyz_projection.py:70-84,103-120` 证明正式 `direct_xyz` 目标为 `count + xyz`；XY/XZ/YZ 项会被计算用于报告，但只在 `xyz_projection_supervision` 组进入辅助损失。不能把正式 `direct_xyz` 写成“三投影辅助损失模型”。
6. `src/run_fouryear_xyz_projection.py:122-123,207-212`（后者为评价时由三维概率求边缘）表明三投影来自共同三维概率，而不是三个互相独立的预测头。

## 逐项对照

| 项目 | 第二版正式 `direct_xyz`（旧共同三维场） | 近期 RX（单向） | 近期 B（双向） |
|---|---|---|---|
| 研究问题 | 四能级次日总量与共同 XYZ 空间场 | 已有 XY 条件空间锚点能否从 XZ 冻结特征获益 | 已有 XY/XZ 条件空间锚点能否双向读取并同时改善 |
| 输入窗口 | 7 帧，每帧为 3 日滚动，覆盖 D-9..D-1；见 `config/domain.json:17`、`run_fouryear_kde_input.py:62` | 9 个逐日帧 D-9..D-1；见 `scripts/run_xy_learned_profile_residual.py:57-65` | 复用 RX 的冻结缓存，并另生成 XZ base；见 `scripts/run_xy_xz_bidirectional.py:174-192` |
| 历史通道 | 四能级投影；XY 为 raw+Gaussian 共 8 通道/帧，XZ/YZ 为四能级投影 | XY/XZ/YZ 每视图 AB、CD 两通道/日 | 冻结 XY/XZ 的 16 通道隐藏特征与各自 base log-probability |
| 能级 | A/B/C/D 四能级总体训练与输出 | 仅 C+D 条件位置空间 | 仅 C+D 条件位置空间，XY/XZ 分别输出 |
| 采动 | 正式 `direct_xyz` 调用链不含近期 20 通道采动张量 | 三个冻结主干均带投影后的 20 通道采动条件；见 `scripts/run_xy_learned_profile_residual.py:37-44` | 继承冻结缓存；不新增采动通道 |
| 时序主干 | 三分支门控循环编码器，端到端可更新 | 三个 9 帧门控循环主干全部冻结 | XY/XZ 主干全部冻结 |
| 跨视图机制 | XZ/YZ 先按四固定高度箱聚合并广播到 XY，`1x1 fuse` 残差融合；完整 XZ/YZ 同时生成条件高度 | 每个 XY query 沿对应 XZ 的完整 Z 轴 attention；只修正 XY | 沿共同 X 对齐，XY 从 XZ、XZ 从 XY 各做一次完整源轴 attention；两个方向平行、不循环 |
| “门控”准确含义 | 编码器内部是时序输入/遗忘/输出门控；跨视图融合本身是卷积+SiLU，不是另一个门控 | attention softmax 是读出权重，不应称为 ConvLSTM 门控 | 同 RX；没有共享跨视图门控参数 |
| 输出 | `mu[k]` 与共同 `p(z,y,x|k)`；XY/XZ/YZ 均由同一 `lambda=mu*p` 求边缘 | 单个 XY `p(x,y|CD,event,history,mining)` 残差 | 两个分别归一的 XY、XZ 条件概率；不构造唯一三维联合分布 |
| 训练目标 | 正式组为四能级 `count + XYZ`；不是投影辅助损失 | 仅 XY 的 CD 事件加权 NLL | XY 与 XZ 事件 NLL 的均值 |
| 参数更新 | 联合损失更新三编码器、融合层、总量头、XY 头和高度头 | 只更新 XZ→XY attention 与 XY 残差头；冻结表征不被损失重塑 | 两套 attention/head 可训练，但方向之间无共享可训练语义表征 |
| checkpoint 选择 | 验证期四能级共同 `count+XYZ`，epoch0 在实现中纳入；正式三 seed 选 50/49/49 | 验证期 CD XY NLL，epoch0 纳入；RX 为 26/0/29 | 验证期 `mean(XY NLL,XZ NLL)`，一个 checkpoint 同时用于两视图；B 三 seed 均为 0 |
| 评价单位 | 三维位置 NLL、条件高度 NLL、体积预算覆盖；另报 XY 面积预算 | XY 密度 NLL、二维面积覆盖和二维距离 | XY 用面积口径；XZ 用剖面单元面积口径；两视图分项报告 |

## 可比性边界

- 旧模型的有效整体结果不能自动证明“三视图相对单视图”的增益；需要读取相同协议下的受控组，且不能无证据声称所有视图、能级和指标均提升。
- 旧模型的三分支不是独立训练后再拼接；`count+XYZ` 的一次反向传播能沿共同输出回到三编码器。
- B 的“两方向跨视图读取”描述成立。B 失败后不能取消其融合资格；准确限定是：它未提供共享可训练表征，也没有形成共同三维概率场。
- 体积覆盖与二维面积覆盖的分母和选择单元不同，不得直接比较数值大小。
- 旧四能级总体任务和近期 CD 条件空间任务不同；近期评价只在有 CD 事件日计分，但推理输入没有目标日真实事件标志。
- `config/domain.json` 的完整长方体、5 m 网格、既定能级与分期保持不变；工程轮廓只作参照。

## 论文正文核对状态

本轮未找到可独立核对的论文第二版正文文件，因此没有声称已逐字复核第 3.3–3.5 节，也未重新生成论文。以上结论全部绑定到本地正式代码、配置和既有结果文件；正文若随后提供，应只做措辞一致性复核，不改变本轮数值或启动实验。
