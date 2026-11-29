"""四年分能级数据：唯一读取 sixviews5_2.html 的内嵌数值 JSON。"""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import hashlib
import json

import numpy as np
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "input" / "output" / "sixviews5_2.html"
START, END = date(2020, 2, 14), date(2024, 1, 18)
Z_MIN, Z_MAX = -659.61, -288.68
LEVELS = ("A", "B", "C", "D")
STOP_OPINIONS = {"停止生产", "未生产", "停产检修", "矿井检修", "放假停产", "停采"}
EXPECTED = {"events": 12778, "splits": (3294, 1405, 8079),
            "levels": (6229, 5873, 624, 52), "shape": (107, 304)}


def energy_level(energy):
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError(f"事件能量必须为正有限值，实际为 {energy}")
    return 0 if energy < 1e3 else 1 if energy < 1e4 else 2 if energy < 1e5 else 3


def load_embedded(path=SOURCE):
    text = Path(path).read_text(encoding="utf-8")
    if "const D=" not in text:
        raise ValueError("HTML 中没有 const D= 数值数据")
    value, _ = json.JSONDecoder().raw_decode(text.split("const D=", 1)[1].lstrip())
    return value


def split_indices(days):
    days = np.asarray(days)
    return {
        "train": np.flatnonzero((days >= "2020-02-14") & (days <= "2021-12-31")),
        "validation": np.flatnonzero((days >= "2022-01-01") & (days <= "2022-12-31")),
        "evaluation": np.flatnonzero((days >= "2023-01-01") & (days <= "2024-01-18")),
    }


def production_status(item):
    """只使用合法且 opinion_valid 的日报意见，不从微震反推。"""
    if not item or not bool(item.get("opinion_valid", 0)):
        return "未知"
    opinion = str(item.get("production_opinion", "")).strip()
    if opinion == "正常生产":
        return "正常生产"
    if opinion in STOP_OPINIONS:
        return "停产/未生产"
    return "未知"


def effective_areas(x_edges, y_edges, domain):
    """精确求每个矩形格与多边形并集的相交面积；边缘格不按中心点近似。"""
    result = np.zeros((len(y_edges) - 1, len(x_edges) - 1), np.float32)
    minx, miny, maxx, maxy = domain.bounds
    xs = np.flatnonzero((x_edges[:-1] < maxx) & (x_edges[1:] > minx))
    ys = np.flatnonzero((y_edges[:-1] < maxy) & (y_edges[1:] > miny))
    for iy in ys:
        for ix in xs:
            result[iy, ix] = domain.intersection(
                box(x_edges[ix], y_edges[iy], x_edges[ix + 1], y_edges[iy + 1])).area
    if not np.isclose(result.sum(dtype=np.float64), domain.area, rtol=0, atol=1e-2):
        raise AssertionError("网格有效面积与研究区多边形面积不守恒")
    return result


@dataclass
class FourYearData:
    days: np.ndarray
    counts: np.ndarray
    areas: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    status: np.ndarray
    completeness: np.ndarray
    source_rows: list
    metadata: dict

    @property
    def splits(self):
        return split_indices(self.days)


def build_data(path=SOURCE):
    path = Path(path)
    raw = load_embedded(path)
    days = np.array([(START + timedelta(days=i)).isoformat()
                     for i in range((END - START).days + 1)])
    if len(days) != 1435 or days[0] != "2020-02-14" or days[-1] != "2024-01-18":
        raise AssertionError("固定日历范围不符")
    x_edges = np.asarray(raw["edges"]["X"], dtype=np.float64)
    y_edges = np.asarray(raw["edges"]["Y"], dtype=np.float64)
    if (len(y_edges) - 1, len(x_edges) - 1) != EXPECTED["shape"]:
        raise AssertionError("XY 网格必须为 107×304")
    selected = [f for f in raw["polygons"]
                if f.get("properties", {}).get("id") in {"6306_reference", "6305_mined_reference"}]
    if len(selected) != 2:
        raise AssertionError("必须且只能找到 6306 与 6305 两个研究区轮廓")
    domain = unary_union([shape(f["geometry"]) for f in selected])
    if not domain.is_valid:
        raise AssertionError("研究区多边形并集无效")
    areas = effective_areas(x_edges, y_edges, domain)
    counts = np.zeros((len(days), 4, len(y_edges) - 1, len(x_edges) - 1), np.int16)
    source_rows, flag_mismatches = [], []
    day_to_i = {d: i for i, d in enumerate(days)}
    for day, events in raw["events"].items():
        if day not in day_to_i:
            continue
        for event in events:
            if len(event) != 7:
                raise ValueError(f"事件字段数不是 7: {day} {event}")
            _, x, y, z, source_row, inside_flag, energy = event
            inside = Z_MIN <= z <= Z_MAX and domain.covers(Point(x, y))
            if bool(inside_flag) != inside:
                flag_mismatches.append(str(source_row))
            if not inside:
                continue
            ix = int(np.searchsorted(x_edges, x, side="right") - 1)
            iy = int(np.searchsorted(y_edges, y, side="right") - 1)
            if not (0 <= ix < counts.shape[3] and 0 <= iy < counts.shape[2]):
                raise AssertionError(f"研究区事件落在矩形网格外: source_row={source_row}")
            if areas[iy, ix] <= 0:
                raise AssertionError(f"研究区事件落入零有效面积格: source_row={source_row}")
            counts[day_to_i[day], energy_level(float(energy)), iy, ix] += 1
            source_rows.append(str(source_row))
    totals = counts.sum(axis=(0, 2, 3), dtype=np.int64)
    splits = split_indices(days)
    split_totals = tuple(int(counts[v].sum(dtype=np.int64)) for v in splits.values())
    if int(totals.sum()) != EXPECTED["events"] or tuple(totals) != EXPECTED["levels"]:
        raise AssertionError(f"事件/能级断言失败: total={totals.sum()}, levels={totals.tolist()}")
    if split_totals != EXPECTED["splits"]:
        raise AssertionError(f"时间切分事件数断言失败: {split_totals}")
    production_raw = raw.get("production", {})
    prod = ({str(k): v for k, v in production_raw.items()}
            if isinstance(production_raw, dict)
            else {str(v[0]): v[1] for v in production_raw})
    status = np.array([production_status(prod.get(day)) for day in days])
    calendar = {str(v["day"]): v for v in raw["calendar"]}
    completeness = np.array([calendar.get(day, {}).get("monitoring_completeness") for day in days], dtype=object)
    metadata = {
        "pending_data": "监测完整性状态来自 HTML；无记录日不得解释为真实无事件",
        "source": str(path.resolve()), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_rows": len(source_rows), "source_rows_unique": len(set(source_rows)),
        "inside_flag_mismatch_rows": flag_mismatches,
        "domain_polygon_ids": [f["properties"]["id"] for f in selected],
        "domain_area_m2": domain.area, "grid_effective_area_m2": float(areas.sum(dtype=np.float64)),
        "z_range_m": [Z_MIN, Z_MAX], "shape_yx": list(EXPECTED["shape"]),
        "event_total": int(totals.sum()), "level_totals": dict(zip(LEVELS, map(int, totals))),
        "split_totals": dict(zip(splits, split_totals)),
        "first_nine_training_days_without_sample": days[:9].tolist(),
    }
    return FourYearData(days, counts, areas, x_edges, y_edges, status,
                        completeness, source_rows, metadata)


class RollingDataset:
    """目标日前 7 张滚动三日累计图；总共只使用目标日前 9 日。"""
    def __init__(self, counts, indices):
        self.counts = counts
        self.indices = np.asarray([i for i in indices if i >= 9], dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = int(self.indices[item])
        sequence = np.stack([self.counts[j - 2:j + 1].sum(axis=0)
                             for j in range(i - 7, i)], axis=0)
        return np.log1p(sequence.astype(np.float32)), self.counts[i].astype(np.float32), i


def rolling_three_day_log_frames(counts):
    """一次性预计算各日止的三日累计 log1p 图，避免每个 epoch 在 Python 重复求和。"""
    frames = np.zeros(counts.shape, dtype=np.float16)
    for i in range(2, len(counts)):
        frames[i] = np.log1p(counts[i - 2:i + 1].sum(axis=0, dtype=np.int32)).astype(np.float16)
    return frames


def daily_level_totals(counts):
    """从原始逐日格点计数得到 [day, level] 总次数，不使用滚动输入图。"""
    return counts.sum(axis=(2, 3), dtype=np.int32)


def count_history_features(counts):
    """每个预测日的 r1/r3/r7（按能级排列为 12 个数），严格只使用此前数据。"""
    totals = daily_level_totals(counts)
    features = np.zeros((len(totals), 12), np.float32)
    for i in range(len(totals)):
        r1 = totals[i - 1] if i >= 1 else np.zeros(4)
        r3 = totals[max(0, i - 3):i].sum(axis=0) / 3.0
        r7 = totals[max(0, i - 7):i].sum(axis=0) / 7.0
        features[i] = np.concatenate((r1, r3, r7))
    return features


def prior_recent_rate(counts, train_indices, tau=1.0):
    """b_g=(前三日总次数+tau*训练期日均)/(3+tau)，训练均值不越界。"""
    totals = daily_level_totals(counts).astype(np.float32)
    train_indices = np.asarray(train_indices, dtype=np.int64)
    means = totals[train_indices].mean(axis=0)
    if not np.all(np.isfinite(means)) or not np.all(means > 0):
        raise AssertionError(f"训练期四能级日均必须为正有限值: {means}")
    result = np.empty_like(totals)
    for i in range(len(totals)):
        recent = totals[max(0, i - 3):i].sum(axis=0)
        result[i] = (recent + float(tau) * means) / (3.0 + float(tau))
    if not np.all(np.isfinite(result)) or not np.all(result > 0):
        raise AssertionError("带训练均值先验的近期率必须为正有限值")
    return result, means
