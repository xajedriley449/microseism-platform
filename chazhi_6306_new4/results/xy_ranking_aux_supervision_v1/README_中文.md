# 纯XY高分负格排序监督三种子对照

原P的20通道、7697参数、逐seed初态、训练排列与验证XY NLL选模不变；唯一训练变量为 `L_xy + 0.1*L_rank`，K=1626、T=1、无margin。旧P只读复用，未重训。

## 训练

- PR42: best epoch 18, last 26, 286 steps
- PR43: best epoch 33, last 41, 451 steps
- PR44: best epoch 47, last 50, 550 steps

## 结果读取

主结论以 `paired_summary.csv` 的逐seed两期原始XY NLL、覆盖与漏点距离为准；CD历史参照沿父任务只读保留。
辅助精确面积固定4246格=106,150m²；主5%为1626格=40,650m²。

## 结论边界

evaluation已反复开发。无论是否改善，本分支到此停止，不调0.1、不改K、不叠加PA/PS/PH。