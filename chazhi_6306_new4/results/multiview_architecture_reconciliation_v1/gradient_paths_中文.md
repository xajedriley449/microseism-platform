# 多视图结构梯度路径说明

本说明只依据符号计算图与源码依赖关系，不运行真实数据前向，不执行 optimizer。

## 记号

- 旧共同场参数：三编码器 `E_xy,E_xz,E_yz`，融合层 `G`，总量头 `T`，XY 空间头 `S`，高度头 `Z_x,Z_y`。
- RX 参数：冻结特征 `Fxy,Fxz,Fyz`；可训练 XZ→XY attention `Qx,Kx,Vx` 与 XY 残差头 `Rxy`。
- B 参数：冻结 `Fxy,Fxz`；`M_xy<-xz`、`Rxy` 与 `M_xz<-xy`、`Rxz` 两套分离参数。
- `stopgrad(F)` 表示冻结主干输出。

## 旧 `direct_xyz`

计算图可写为：

```text
Fxy = E_xy(XY_history)
Fxz = E_xz(XZ_history)
Fyz = E_yz(YZ_history)
F = Fxy + G(Fxy, broadcast4(Fxz), broadcast4(Fyz))
mu = T(pool(F), count_history)
lxy = logsoftmax(S(F) + log_area)
lrz = logsoftmax_z(Z_x(Fxz) + Z_y(Fyz) + log_dz)
L = L_count(mu) + L_xyz(lxy + lrz)
```

源码锚点为 `src/run_fouryear_xyz_projection.py:53-58,70-84,103-115`。因 `L_xyz` 同时依赖 `lxy` 和 `lrz`：

- `∂L/∂E_xy` 经 `lxy -> S -> F -> E_xy` 非零；
- `∂L/∂E_xz` 可经 `lxy -> G -> E_xz`，也可经 `lrz -> Z_x -> E_xz`；
- `∂L/∂E_yz` 同理；
- `L_count` 还经 `mu -> T -> F` 更新三编码器与融合层。

因此旧模型是端到端共同优化，不是三个独立分支分别拟合。注意：这说明参数依赖与可训练路径存在，不等于每个视图在结果上都产生正增益。

## 近期 RX

`src/xy_learned_profile_residual.py:13-64,67-93` 与 `scripts/run_xy_learned_profile_residual.py:36-40,80-102` 给出：

```text
Fxy,Fxz,Fyz = stopgrad(backbones(...))
C_xz = Attention_x(Fxy, Fxz)
logp_xy = normalize(base_xy + bounded(Rxy(Fxy,C_xz,0)))
L_xy = event_NLL(logp_xy)
```

- `L_xy` 更新 XZ attention 的 query/key/value 与 `Rxy`。
- `L_xy` 不更新任何冻结主干；不能让 `Fxz` 学成更适合 XY 的共享表征。
- RX 没有 XZ 输出损失，也没有 XY→XZ 路径。
- RXY 只是再加入一套 YZ→XY attention；它仍是多个来源服务一个 XY 目标，不是共同三维场。

## 近期 B

`src/xy_xz_bidirectional.py:14-38,41-73` 与 `scripts/run_xy_xz_bidirectional.py:203-225` 对应：

```text
Fxy,Fxz = stopgrad(backbones(...))
Cxy = M_xy<-xz(Fxy,Fxz)
Cxz = M_xz<-xy(Fxz,Fxy)
logp_xy = Rxy(Fxy,Cxy,base_xy)
logp_xz = Rxz(Fxz,Cxz,base_xz)
L = (L_xy + L_xz)/2
```

精确依赖关系：

| 损失 | 直接更新 | 无依赖 |
|---|---|---|
| `L_xy` | `M_xy<-xz` 的 query/key/value；`Rxy` | `M_xz<-xy`、`Rxz`、冻结主干 |
| `L_xz` | `M_xz<-xy` 的 query/key/value；`Rxz` | `M_xy<-xz`、`Rxy`、冻结主干 |

两项损失使用同一个 optimizer、一次总损失反传、global norm clip，并以共同验证均值选择同一 epoch。这些形成 **程序层耦合**：参数一起裁剪、一起 step、一起选轮。但没有一个可训练语义张量或适配器同时接受 `L_xy` 与 `L_xz` 的梯度，所以不能称为“两个损失共同学习共享表征”。

同时，B 的输出确实各自读取了另一视图，故称“两方向跨视图读取/双向融合”是准确的。应纠正的是融合强度和学习机制，而不是事后把它降格为非融合。

## 零初始化的梯度细节

RX/B 的最终 `out` 层零初始化。第一个 backward 时，损失可直接更新 `out.weight/out.bias`，但乘到上游隐藏层、attention 或未来适配器的梯度可能为 0；这是链式法则下的正常现象，不能据此判定路径被切断。既有 `tests/test_xy_xz_bidirectional.py:38-43` 先把末层置非零后验证 attention 梯度，验证的是路径存在，不是预测增益。

## 候选协议的预定义梯度单元验证

候选结构增加 `Hxy=Axy(Fxy)`、`Hxz=Axz(Fxz)` 后，应使用纯合成、非退化张量验证：

1. 固定随机种子，构造空间非恒定 `Fxy/Fxz`、有效宽度和非均匀目标；不读取真实事件或 checkpoint。
2. 记录零输出初始化下第一次 backward：允许上游 adapter/attention 梯度为 0，但最终输出层梯度必须有限。
3. 仅做一次**测试内的头参数更新或直接赋予确定性非零末层权重**，再清梯度并 backward；这不是候选训练，也不写 checkpoint。
4. U 组中，单独反传 `L_xy` 时 `A_xz` 与 `A_xy` 梯度均应有限且非零；单独反传 `L_xz` 时只到达 `A_xz`，对 `A_xy` 严格无依赖。这正是单向组的定义。
5. B 组中，单独反传任一损失都应同时到达 `A_xy` 与 `A_xz`，梯度有限且非零。
6. I 组中，`L_xy` 对 XZ 分支严格无依赖，`L_xz` 对 XY 分支严格无依赖；用 `autograd.grad(..., allow_unused=True)` 断言对应梯度为 `None`，而不是仅“小于阈值”。
7. 同时断言所有输出归一、有限，且禁用跨视图输入时 I 的一视图输出不随另一视图扰动。

梯度存在只证明计算图路径存在；它不证明优化稳定、信息有用或预测优于基线。
