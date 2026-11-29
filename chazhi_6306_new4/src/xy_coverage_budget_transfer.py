"""验证标签校准固定格预算，并在冻结后迁移评价的纯函数。"""
from __future__ import annotations

import hashlib
import numpy as np


def fixed_order(probability):
    p = np.asarray(probability, np.float64).ravel()
    return np.lexsort((np.arange(p.size), -p))


def event_rank(probability, y, x):
    order = fixed_order(probability)
    flat = np.ravel_multi_index((int(y), int(x)), np.asarray(probability).shape)
    return int(np.flatnonzero(order == flat)[0] + 1)


def select_k(probability, k):
    p = np.asarray(probability)
    k = int(k)
    if not 0 <= k <= p.size:
        raise ValueError("K超出完整域")
    mask = np.zeros(p.size, bool)
    mask[fixed_order(p)[:k]] = True
    return mask.reshape(p.shape)


def calibrate(validation_events, fields, targets=(.8, .9), cell_area=25.0):
    """只接受validation事件；第ceil(t*n)个事件排名给出唯一冻结K。"""
    if not validation_events or any(e["split"] != "validation" for e in validation_events):
        raise ValueError("校准函数只允许非空validation事件")
    n = len(validation_events)
    result = {}
    for method, by_day in fields.items():
        ranks = [event_rank(by_day[e["day_index"]], e["y"], e["x"]) for e in validation_events]
        result[method] = {}
        for target in targets:
            required = int(np.ceil(target * n))
            k = int(np.sort(ranks)[required - 1])
            result[method][target] = {"K": k, "area_m2": k * cell_area, "required_hits": required,
                                      "validation_hits": int(sum(r <= k for r in ranks)), "events": n}
    return result


def tie_bounds(probability, y, x):
    p = np.asarray(probability, np.float64).ravel()
    flat = np.ravel_multi_index((int(y), int(x)), np.asarray(probability).shape)
    v = p[flat]
    return int((p > v + 1e-12).sum()), int((p >= v - 1e-12).sum())


def month_draws(months, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    draws = [list(rng.choice(months, len(months), replace=True)) for _ in range(n)]
    digest = hashlib.sha256("\n".join("|".join(d) for d in draws).encode()).hexdigest()
    return draws, digest
