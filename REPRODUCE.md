# 实验复算与本地数据

运行历史脚本前，在可信的本地工作区恢复所需输入。部分旧脚本有原 Windows 工作区路径，复算时按实际盘符改路径或保留原工作区结构。仓库提供源码及合成测试，真实论文结果需要授权的本地资料。

| 用途 | 需要恢复的资料或产物 |
| --- | --- |
| 6306本地逐震与采动 | `chazhi_6306_new6/data/source/events_local.csv` 和 `manifest.json`，`data/reference/production_daily.csv`、`mining_positions_calibrated.csv` 和 `mining_calibration.json`，域及层序资料。旧的 CAD 与层序入口见 `chazhi_6306_new2/6306_stage02_registration_v3` |
| 1208本地逐震与采动 | `chazhi_1208_new6/data/source/events_local.csv`、`daily_catalog.csv`、`data/raw/monitoring/sos_observation_calendar.csv` 及归档的 `results/new6_spatial_pilot_v1/cohort.csv` |
| 两个赵楼面 | `chazhi_st_cross_workface/zhaolou` 的已配准事件与日报，`chazhi_environment_contribution/inputs` 的推进线与状态 |
| 跨面工程几何 | 原 `all_data` 工程资料、`chazhi_st_geology_graph/artifacts/cad/segments.csv`、`chazhi_st_multiworkface_relative/geometry_sources.json` 和各面所需配准记录 |
| 6307设计情景 | `chazhi_st_multiworkface_relative/6307_plan_geometry.json` 与两个10 kJ供体档案。目标面无矿震输入 |
| 本地冻结三视图 | `chazhi_st_triview_integrated/predict.py` 所列6306三视图编码器、校正解码器，1208三个冻结种子及其锁文件。冻结路径含哈希验证，普通重训可能得不到相同字节 |
| 真实软件回放 | 原平台的工程图、帧、归档预测和版本元数据。回放页面的 `frontend/public/thesis-replay/cases.js` 由 `microseism-platform/scripts/export_thesis_replay.py` 导出 |

## 四面二维和三维

切换到 `chazhi_st_spatial_detail`。四面统一按6306与1208的10 kJ阈值、7303与7304的5 kJ阈值组织目标。保持源面和目标面的原始时间可用性掩码。

```powershell
python run_cold_start.py
python run_history_order.py
python run_pooled_spatial.py stats
python run_pooled_spatial.py train
python eval_pooled_rolling.py
python eval_pooled_cold.py
python next_experiments/triview_transfer/build_inputs.py
python next_experiments/triview_loo/build_loo_inputs.py
python next_experiments/triview_loo/run_loo.py --profile-guard --balanced
python next_experiments/triview_loo/run_loo.py --scope archive_forward --profile-guard --balanced
python next_experiments/triview_loo/leave_mine_out/run_leave_mine_out.py
python next_experiments/triview_loo/leave_mine_out/run_leave_mine_out.py --transported
```

前两个入口重建采前冻结包和目录历史基准。三维入口顺序生成赵楼输入、四面输入以及匹配的整面留出评分，再比较整矿留出及推进平移模型。使用本地数据重建验证后，可从仓根运行原路径下的 `run_6307_design.py` 生成设计情景输出。
