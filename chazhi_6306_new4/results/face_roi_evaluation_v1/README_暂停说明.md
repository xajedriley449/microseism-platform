# face_roi_evaluation_v1 历史暂停说明（已被完成状态取代）

> 本文件记录2026-11-12 18:03的历史安全暂停点。用户随后明确授权按原`face_roi_evaluation_v1`计划恢复；任务现已`completed_and_stopped`。正式结果请见同目录`README_中文.md`与`completion.json`，不得再把本文件当作当前状态。

状态：`paused_at_safe_checkpoint_waiting_for_revised_training_face_relative_distribution_plan`。

## 暂停原因

用户于 2026-11-12 明确要求停止后续批量评价。W200 及侧向 50m 缓冲尚缺少 6306 数据依据，当前不能作为正式主邻域。已经完成的 W100/W200/W300 窗口相关计算只作为**探索性结果和可恢复缓存**保留，不形成正式主邻域结论。

## 最近安全保存点

- 当前无 `run_face_roi_evaluation.py` 计算进程。
- 当前无 `run_triplane_local_interaction.py` 计算进程；旧交互训练仍暂停。
- 三个冻结 NN 权重均已完成 2022 全年评价并按 50 日块原子保存：seed42/43/44 各 365 模型日，共 1095 模型日、24 个完整块。
- 固定 KDE（XY80m/Z10m）已完成前 200 日、4 个完整块；剩余 165 日未运行。
- 训练期工作面相对位置参照参数已经从 510 条合格 C+D 事件拟合并保存，6 条训练事件因 D-1 位置无效未参与；其 2022 逐日评价尚未启动。
- 现有缓存共 28 个完整块，`incomplete_blocks=0`。
- 新增代码及 7 项定向合成测试保留；训练 0、optimizer update 0。

## 尚未完成

未完成固定 KDE 后 165 日、工作面参照逐日评价、最终汇总表、静态图、正式中文结果报告与 `completion.json`。不得利用当前部分缓存宣称任务已完成，也不得将 W200/侧向50m作为正式工程邻域。

## 后续边界

不自动恢复、不从头重跑、不删除缓存。等待修订后的“训练期工作面相对分布分析”指令；不得恢复 `triplane_local_interaction_v1` 或其他旧任务。