# B0全部CD漏点只读分解

状态：`completed_and_stopped`；训练、optimizer、backward及父主干前向均为0。

- 175条事件全部纳入；失败支持组计数：{'XY强+Z强': 42, 'XY强+Z弱': 28, 'XY弱+Z强': 28, 'XY弱+Z弱': 21}。
- 同时比较成功/失败的D-9..D-1 AB与CD 40m历史支持，详见history_support_summary.csv。
- XY支持与条件高度支持独立交叉；XY命中但3D漏点未直接归为高度错误。
- 唯一结论：**证据不足，停止训练**。这是关联分解，不是因果证明。

未生成或执行新训练任务。
