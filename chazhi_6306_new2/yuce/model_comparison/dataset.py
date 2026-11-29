"""6306 目录投影和因果滑窗。"""
import csv
import json
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "data" / "events_2022H1.csv"
GRID = ROOT / "data" / "grid_xy.json"
START = date(2022, 1, 1)
STOP = date(2022, 7, 1)
VAL_START = date(2022, 5, 7)
TEST_START = date(2022, 6, 3)
WINDOW_DAYS = 3
N_WINDOWS = 7
HISTORY_DAYS = WINDOW_DAYS + N_WINDOWS - 1


def grid_index(edges, value):
    if not edges[0] <= value <= edges[-1]:
        raise ValueError(f"坐标 {value} 超出格网 [{edges[0]}, {edges[-1]}]")
    # 普通格左闭右开，最后一格包含格网最右端。
    return min(int(np.searchsorted(edges, value, side="right")) - 1, len(edges) - 2)


def daily_counts(events_path, grid_path, start=START, stop=STOP):
    context = json.loads(grid_path.read_text(encoding="utf-8"))
    x, y = (np.asarray(context["edges"][axis], dtype=np.float64) for axis in "XY")
    for axis, edges in zip("XY", (x, y)):
        if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
                or not (np.diff(edges) == 5).all()):
            raise ValueError(f"{axis} 必须是既有 5 m 格边界")
    daily = np.zeros(((stop - start).days, y.size - 1, x.size - 1), dtype=np.int32)
    audit = Counter({"rows": 0, "outside_domain": 0, "outside_period": 0, "used": 0})
    seen = set()
    with events_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            audit["rows"] += 1
            key = (row["source_day"], int(row["source_index"]))
            try:
                if key in seen:
                    raise ValueError("重复来源行")
                seen.add(key)
                day = date.fromisoformat(row["source_day"])
                if not start <= day < stop:
                    audit["outside_period"] += 1
                    continue
                inside = int(row["inside"])
                if inside not in (0, 1):
                    raise ValueError("inside 必须为 0 或 1")
                if inside == 0:
                    audit["outside_domain"] += 1
                    continue
                hour = float(row["time_hours"])
                if not math.isfinite(hour) or not 0 <= hour < 24:
                    raise ValueError("日内时刻必须在 [0,24)")
                ix = grid_index(x, float(row["x_m"]))
                iy = grid_index(y, float(row["y_m"]))
                daily[(day - start).days, iy, ix] += 1
                audit["used"] += 1
            except (ValueError, TypeError) as exc:
                raise ValueError(f"目录来源行 {key}: {exc}") from exc
    return daily, x, y, dict(audit), context.get("provenance", {})


def chronological_split():
    dates = [START + timedelta(days=i) for i in range((STOP - START).days)]
    return {
        "train": [i for i, day in enumerate(dates) if i >= HISTORY_DAYS and day < VAL_START],
        "validation": [i for i, day in enumerate(dates) if VAL_START <= day < TEST_START],
        "test": [i for i, day in enumerate(dates) if day >= TEST_START],
    }


class CountWindows(Dataset):
    def __init__(self, daily, origins):
        self.origins = tuple(origins)
        if any(not HISTORY_DAYS <= i < len(daily) for i in self.origins):
            raise ValueError("起报日缺少完整历史或当日标签")
        self.daily = torch.as_tensor(daily, dtype=torch.float32).unsqueeze(1)
        prefix = torch.cat((torch.zeros_like(self.daily[:1]), self.daily.cumsum(dim=0)))
        self.history = prefix[WINDOW_DAYS:] - prefix[:-WINDOW_DAYS]

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, item):
        day = self.origins[item]
        # 帧起点 D-9, ..., D-3。末帧恰好在 D 00:00 截止。
        return self.history[day-HISTORY_DAYS:day-WINDOW_DAYS+1], self.daily[day], day
