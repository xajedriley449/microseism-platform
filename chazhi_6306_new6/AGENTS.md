# new6 约束
- 唯一事件入口为 `data/source/events_local.csv`，保留 `source_row`、`event_id` 和 SHA256。
- 计算域是 `config/domain.json` 完整长方体；固定 5m XY 网格及真实末 Z 格宽、既定能级和分期。
- 现有空间模块无高斯计数输入；静态 L06-L20+unknown 是 170 号孔层序代理，不是真三维岩性。
- 概率场与期望计数必须区分；`new6_count_field_integration_v1` 已迁移并验证冻结 H/HM，计数场按 `lambda=mu*p` 因子化接入，非全日稠密场声明。
- 只有用户另行明确授权才可训练；迁移完成后停止，不接续旧 runner。
- 原材料不可修改；未来结果不得写回 new4。统一选轮规则必须有机器断言。
- Z 绝对基准、监测完整性、目标日实绩采动代理、未知地质保持 pending。
- 只输出静态 PNG/PDF；不得新增 HTML 服务。
