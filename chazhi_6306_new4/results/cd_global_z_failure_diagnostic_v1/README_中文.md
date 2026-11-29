# G高度退化冻结归因

状态：`completed_and_stopped`；训练/optimizer/backward均为0。

- evaluation >50m L/G/no-mix：20/106/20。
- G相对L新增严重错高：90；旁路mixer救回：90。
- NLL L/G/no-mix：3.4633/3.5996/3.8064。
- 500k覆盖：0.266/0.144/0.302。

G_no_mix只是训练后关闭干预，存在分布偏移，不是独立训练对照或部署候选。完成后未启动新实验。
