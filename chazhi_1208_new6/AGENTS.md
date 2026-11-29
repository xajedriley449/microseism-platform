# 1208 new6 数据约定

- 事件入口为 `data/source/events_local.csv`，保留目录及工作簿行号、`event_id` 和源文件哈希。
- 原始材料保存在 `data/raw`，初始化和后续结果均在本项目内生成。
- 频次目标沿用 6306 的 A/B/C/D 分档及 C+D 定义。目录无记录日保留观测缺口状态。
- `config/domain.json` 记录正式 XYZ 域状态和独立的描述性 XY 范围。原始 Z、进尺里程基准和监测完整性以各自核查记录为准。
