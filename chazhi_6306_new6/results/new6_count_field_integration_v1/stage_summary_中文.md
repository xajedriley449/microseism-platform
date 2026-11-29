# 冻结总量与计数场接入

状态：`completed_and_stopped`。H/HM 六个冻结头仅作迁移等价验证；训练、优化、重选、空间前向均为 0。HM×T 仅为探索性候选。评价集 H 三 seed 完整 Poisson NLL 均值约 0.7081，HM 约 0.6935；固定 T 下联合差严格来自总量差。
