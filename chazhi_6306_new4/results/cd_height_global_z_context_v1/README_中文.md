# 全Z上下文有限对照

状态：`completed_and_stopped`。L/G各一次seed42，真实XZ/YZ参数梯度与更新门禁通过。

- evaluation高度NLL L/G/B0：3.4633/3.5997/3.2325。
- 500k覆盖：0.266/0.144/0.360。
- >50m：19/101/21。
- 旧checkpoint审计显示XZ变化=False、YZ变化=False；以参数差为证据，不再以optimizer成员或输入梯度代替。

不替换主模型，不追加结构、seed或在线实验。
