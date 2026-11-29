# chazhi_6306_new6

状态：`new6_count_field_reporting_correction_v1 completed_and_stopped`。真实路径：`E:\bye\code\chazhi_6306_new6`。

- 环境：复用现有 `env2`；不安装/升级依赖。版本见 `reports/migration/environment.json`。
- 数据：唯一事件入口 `data/source/events_local.csv`；完整域 `config/domain.json`。
- 模型注册：`registries/model_registry.json`；证据：`registries/evidence_index.json`。
- 三视图导入：`imported_results/triview_joint_field_v1/`；完整 2448 场和 last 仅在 manifest 中外置引用。
- 有限验收：`python scripts/verify_migration.py --run`；默认仅显示帮助，不训练、不重选。
- 偏差：`docs/known_deviations_中文.md`；计数后续协议：`docs/count_field_next_protocol_中文.md`。
- 空间证据综合入口：`results/new6_spatial_evidence_synthesis_v1/stage_summary_中文.md`；纯统计复现命令：`python scripts/run_new6_spatial_evidence_synthesis.py --run`（默认仅帮助，不加载网络）。
- 冻结计数场接入：`results/new6_count_field_integration_v1/` 已验证迁移 H/HM，并按 `lambda=mu*p` 接入原 T 概率质量。训练、优化、重选、空间前向均为 0；仅有六次冻结总量头批量等价前向（8556 模型日）。全日大型 T 场保持 new4 外置只读，只有 mu 的日期不宣称稠密场已物化。
- 只读报告纠偏：`results/new6_count_field_reporting_correction_v1/stage_summary_中文.md`。从已存 CSV/NPZ 重算总量指标、零日/活动日贡献、固定月块 CI 与联合指标，并重画 12 组静态 PNG/PDF；本任务不加载模型，全部神经前向为 0。

## 多时间窗口微震六视图

[sixviews5_2](input/output/sixviews5_2.html) 和 [sixviews5_3](input/output/sixviews5_3.html) 由 `chazhi_6306_new2` 原样迁入，可直接在浏览器里离线打开。两页内嵌原软件的 12,778 条域内事件快照。6306 new6 完整域目录为 13,332 条。5_3 版在时窗、工程资料叠加、频次与能量显示的基础上增加能级筛选。
