# XY固定预算纠偏与采动平移参照

零训练只读检验，状态`completed_and_stopped`。统一预算采用密度降序、平坦索引升序固定并列；均匀场5%仅选固定5%格，不代表定位技巧。

- validation: H_CD NLL=9.3969,覆盖=0.556; shift NLL=9.4035,覆盖=0.556
- evaluation: H_CD NLL=8.4725,覆盖=0.727; shift NLL=8.4681,覆盖=0.719

双期固定判据通过：False。514与515差异无法从旧缓存恢复source_row身份，旧缓存只有日索引与表示；不伪造归因。available_at缺失，D-2可用仅为工程假设。未训练或追加实验。
