# 融合验证统计纠偏报告

## 根因与处理边界
旧 `scripts/run_frozen_xy_profile_fusion.py` 的主 `summary_metrics.csv` 与 `paired_metrics.csv` 在聚合时已按冻结alpha筛选；但救回字典、bootstrap输入和固定案例计数只筛 split/seed/budget，验证期A/B的四个候选alpha因此混入，重复事件键又被最后alpha覆盖。评价期本来只写冻结alpha，未受候选混入影响。本任务没有重选alpha：只读 `selection.json` 并断言 P=0、A=0、B=0.5。

## 影响与未影响
- 失效：旧验证期 `rescue_loss.csv`、旧验证bootstrap区间、旧验证案例命中叙述；这些文件原样保留，不覆盖。
- 未影响：alpha选择候选表、冻结选择、旧summary/paired的冻结聚合、评价逐事件与评价summary/paired。新表与旧正确表最大数值差见 `numeric_checks.json`。
- 新 `frozen_event_metrics.csv` 对每个 split/method/seed/budget/event identity 仅保留冻结alpha；验证每组合36事件（D=6），评价139事件（D=10）。2022-09-25 seed42每法只有1个事件，不再显示错误的0/4或4/4分母。

## 修正结果
验证A-P在NLL、覆盖和距离的逐事件输入完全相同，所有配对点估计与bootstrap区间均为0；B-A与B-P逐项相同。验证B-P三seed均值：CD密度NLL -0.024143，5%覆盖 +8.333个百分点，全事件距离 +1.600m。评价B-P：CD密度NLL +0.045764，5%覆盖 -3.837个百分点，全事件距离 +1.782m。

评价B-P的CD密度NLL配对月bootstrap 95%区间为[+0.011123, +0.078501]；5%覆盖区间为[-0.093346, +0.000000]。覆盖区间触及0时不写作显著下降。bootstrap固定包含验证12月、评价13月（包括空月），2000次、seed=20261115；各方法、指标、seed共享月份draw，每次逐seed求方法差后再平均。索引hash与有效次数在 `bootstrap_index.json` 和 `monthly_bootstrap.csv` 中记录。

## 防误用
旧runner没有修改，其缺陷保留在本报告中供追溯；后续报告应使用本目录冻结表。此次仅统计修复和写作：训练、反向、optimizer、神经前向、候选重组、alpha重选均为0。
