"""Reconcile archived direct-energy inputs, fit selection, and held-out scores."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from direct_energy_data import HISTORY_DAYS, SPLITS, THRESHOLDS, VIEWS, load_site
from train_direct_energy import Inputs


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "direct_energy_experiment"
OUTPUT = ROOT / "energy_optimization"
BUDGETS = (0.01, 0.025, 0.05, 0.10)
ARMS = ("direct_energy", "history9_energy", "frozen_count_share")


def check_causal_fixture():
    """The trainer must ignore a perturbation to current and later input rows."""
    shape = (2, 3, 4)
    dates = np.arange(16, dtype=int)
    cohort = pd.DataFrame({"day": [9, 11, 13, 15], "split": [*SPLITS, "evaluation"]})
    before = np.where(dates % 3 == 0, 12000., 800.)
    after = np.where(dates >= 13, before * 101., before)

    def build(energy):
        def get_day(day):
            prior = energy[day-HISTORY_DAYS:day]
            return SimpleNamespace(day=day, actual_j=energy[day] if energy[day] >= 10000 else 0.,
                                   recent9_j=prior[prior >= 10000].sum() / HISTORY_DAYS)
        return Inputs(SimpleNamespace(cohort=cohort, day=get_day, splits=SPLITS, threshold_j=10000,
                                      event_day=dates, event_energy_j=energy, edges_xyz=[np.arange(n+1) for n in shape[::-1]],
                                      event_voxels_zyx=np.column_stack([dates % n for n in shape]),
                                      view_shapes={key: tuple(shape[a] for a in axes) for key, axes in VIEWS.items()}))

    original, changed = build(before), build(after)
    assert original.scale_j == changed.scale_j and original.actual[2] != changed.actual[2]
    ref_planes, ref_totals = original.features([2], "cpu")
    new_planes, new_totals = changed.features([2], "cpu")
    np.testing.assert_array_equal(ref_totals, new_totals)
    for ref, alt in zip(ref_planes, new_planes, strict=True):
        np.testing.assert_array_equal(ref, alt)
    # The same perturbation becomes available in later forecast histories.
    assert not np.array_equal(original.features([3], "cpu")[1], changed.features([3], "cpu")[1])


def as_day(value):
    return np.datetime64(value, "D").astype(int)


def actual_cohort(site):
    dates = site.cohort
    event_day, energy_j = site.event_day, site.event_energy_j
    eligible = energy_j >= site.threshold_j
    rows, regimes = [], {}
    for row in dates.itertuples(index=False):
        issue = int(row.day)
        history = (event_day >= issue - HISTORY_DAYS) & (event_day < issue)
        targets = (event_day == issue) & eligible
        actual = site.day(issue)
        np.testing.assert_array_equal(actual.event_ids, site.event_ids[targets])
        np.testing.assert_array_equal(actual.energy_j, energy_j[targets])
        expected_history = energy_j[history & eligible].sum() / HISTORY_DAYS
        np.testing.assert_allclose(actual.recent9_j, expected_history, rtol=1e-11, atol=1e-8)
        rows.append({"date": row.date, "split": row.split, "actual_j": energy_j[targets].sum(),
                     "history9_j": expected_history, "events": int(targets.sum())})
    # Check the two raw input channels before smoothing/scale on boundary days.
    for phase in SPLITS:
        issue = as_day(site.splits[phase][0])
        event_history = (event_day >= issue - HISTORY_DAYS) & (event_day < issue)
        for scope, keep in (("all", event_history), ("target", event_history & eligible)):
            hist = site.history_planes(issue, scope, dtype=np.float64)
            energy = np.bincount(event_day[keep] - (issue - HISTORY_DAYS), weights=energy_j[keep], minlength=HISTORY_DAYS)
            for panel in hist.values():
                np.testing.assert_allclose(panel.sum(axis=(1, 2)), energy, rtol=1e-10, atol=1e-7)
    data = pd.DataFrame(rows).set_index("date")
    for phase, subset in data.groupby("split", sort=False):
        day_j = subset.actual_j.to_numpy()
        peak = float(day_j.max())
        squared = np.square(day_j)
        regimes[phase] = {"days": len(subset), "events": int(subset.events.sum()),
                          "positive_days": int((day_j > 0).sum()), "first": subset.index[0], "last": subset.index[-1],
                          "mean_day_j": float(day_j.mean()), "median_positive_day_j": float(np.median(day_j[day_j > 0])),
                          "total_j": float(day_j.sum()), "peak_day_j": peak,
                          "peak_date": subset.actual_j.idxmax(), "peak_share_of_total": peak / day_j.sum(),
                          "peak_share_of_uncentered_square": peak ** 2 / squared.sum()}
    return data, regimes


def holdout_scores(folder, site, daily):
    table = pd.read_csv(folder / "spatial_events.csv", dtype={"site": str, "event_id": str})
    assert table.site.eq(site.name).all() and set(table.model) == set(ARMS)
    assert not table.duplicated(["model", "date", "event_id"]).any() and np.isfinite(table.nll_mass).all()
    entries = []
    for date, row in daily[daily.actual_j.gt(0)].iterrows():
        actual = site.day(date)
        entries += [(date, event, energy) for event, energy in zip(actual.event_ids, actual.energy_j, strict=True)]
    labels = pd.DataFrame(entries, columns=["date", "event_id", "observed_j"]).set_index(["date", "event_id"]).sort_index()
    output = {}
    for arm in ARMS:
        selected = table[table.model.eq(arm)].set_index(["date", "event_id"]).sort_index()
        pd.testing.assert_index_equal(selected.index, labels.index)
        np.testing.assert_allclose(selected.observed_j, labels.observed_j, rtol=1e-12, atol=1e-7)
        hit = selected[[f"hit_{k:g}" for k in BUDGETS]].to_numpy()
        assert np.isin(hit, [0, 1]).all() and (np.diff(hit, axis=1) >= 0).all()
        output[arm] = {"energy_mass_nll": float(np.average(selected.nll_mass, weights=labels.observed_j)),
                       "capture": np.average(hit, axis=0, weights=labels.observed_j).tolist()}
    return table, output


def actual_hits(share, coords, site):
    widths = [np.diff(axis) for axis in site.edges_xyz]
    if site.name == "6306":
        dx, dy, dz = widths
        volume = (dz[:, None, None] * dy[None, :, None] * dx[None, None, :]).ravel()
        ordered = np.argsort(-(share.ravel() / volume), kind="stable")
        cumulative = np.cumsum(volume[ordered])
        size = np.searchsorted(cumulative, cumulative[-1] * np.array(BUDGETS), side="left") + 1
    else:
        assert all(np.ptp(axis) < 1e-8 for axis in widths)
        if site.name in ("7303", "7304"):
            share, coords = share.transpose(2, 1, 0), coords[:, ::-1]
        ordered = np.argsort(-share.ravel(), kind="stable")
        size = np.floor(share.size * np.array(BUDGETS)).astype(int)
    rank = np.empty(len(ordered), dtype=np.int32)
    rank[ordered] = np.arange(len(ordered), dtype=np.int32)
    target = np.ravel_multi_index(coords.T, share.shape)
    return rank[target, None] < size


def check_example(folder, site, table, daily):
    with np.load(folder / "example_projections.npz", allow_pickle=False) as projected:
        date = str(projected["date"].item())
        example = daily.loc[date]
        with np.load(folder / f"forecast_{date}_zyx.npz", allow_pickle=False) as grid:
            assert str(grid["site"].item()) == site.name and str(grid["date"].item()) == date
            total = float(grid["expected_total_j"].item())
            reference, expected = grid["energy_share_zyx"], grid["expected_energy_j_zyx"]
            assert reference.shape == expected.shape == site.shape and np.isfinite(reference).all() and (reference > 0).all()
            np.testing.assert_allclose(reference.sum(dtype=float), 1., atol=1e-7)
            np.testing.assert_allclose(total, example.predicted_j, rtol=1e-8)
            np.testing.assert_allclose(expected, reference * total, rtol=1e-6)
            for axis, canonical in zip("xyz", site.edges_xyz, strict=True):
                np.testing.assert_array_equal(grid[f"{axis}_edges"], canonical)
                np.testing.assert_array_equal(projected[f"{axis}_edges"], canonical)
            vals = site.day(date)
            for view, axis in (("xy", 0), ("xz", 1), ("yz", 2)):
                np.testing.assert_allclose(projected[f"direct_energy_{view}_j"], expected.sum(axis=axis, dtype=float), rtol=2e-6)
                np.testing.assert_allclose(projected[f"history9_energy_{view}_j"].sum(), example.history9_j, rtol=1e-6)
                np.testing.assert_allclose(projected[f"observed_{view}_j"], vals.target_energy_grid(dtype=float).sum(axis=axis),
                                           atol=1e-8)
            selected = table[table.date.eq(date) & table.model.eq("direct_energy")].set_index("event_id").loc[vals.event_ids]
            np.testing.assert_allclose(selected.nll_mass, -np.log(reference[tuple(vals.targets_zyx.T)]), rtol=1e-7)
            expected_hits = actual_hits(reference, vals.targets_zyx, site)
            np.testing.assert_array_equal(selected[[f"hit_{k:g}" for k in BUDGETS]], expected_hits)
    return {"date": date, "predicted_j": total, "observed_j": float(example.actual_j), "events": vals.n_cd}


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def calibration(validation, test):
    y, a = validation.actual_j.to_numpy(), validation.predicted_j.to_numpy()
    scale = float(a @ y / (a @ a))
    assert scale >= 0
    raw = test.predicted_j.to_numpy()
    truth = test.actual_j.to_numpy()
    base = test.history9_j.to_numpy()
    # Oracle slope is an audit of regime shift only, never a deployable candidate.
    oracle = float(raw @ truth / (raw @ raw))
    return {"validation_scale": scale, "test_oracle_scale_diagnostic": oracle,
            "test_history_rmse_j": rmse(base-truth), "test_raw_rmse_j": rmse(raw-truth),
            "test_validation_scaled_rmse_j": rmse(scale*raw-truth),
            "test_oracle_scaled_rmse_diagnostic_j": rmse(oracle*raw-truth),
            "test_raw_zero_day_mean_j": float(raw[truth == 0].mean()),
            "test_validation_scaled_zero_day_mean_j": float((scale*raw[truth == 0]).mean())}


def audit_site(name):
    site = load_site(name)
    folder = ARCHIVE / name
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["site"] == name and site.threshold_j == protocol["threshold_j"]
    assert protocol["provenance"] == site.provenance and tuple(protocol["grid_zyx"]) == site.shape
    cohort, regimes = actual_cohort(site)
    daily = pd.read_csv(folder / "daily.csv", dtype={"site": str}).set_index("date", verify_integrity=True).sort_index()
    canonical = cohort[cohort.split.ne("train")]
    pd.testing.assert_index_equal(daily.index, canonical.index)
    np.testing.assert_array_equal(daily.site, name)
    np.testing.assert_array_equal(daily.split.replace({"val": "validation", "eval": "evaluation"}), canonical.split)
    np.testing.assert_allclose(daily[["actual_j", "history9_j", "event_count"]], canonical[["actual_j", "history9_j", "events"]],
                               atol=1e-7, rtol=1e-12)
    val = daily[canonical.split.eq("validation")]
    test = daily[canonical.split.eq("evaluation")]
    training = pd.read_csv(folder / "training.csv").set_index("epoch", verify_integrity=True)
    leaderboard = training.validation_rmse_j / max(rmse(val.history9_j-val.actual_j), 1.) + 0.25 * training.validation_equal_day_nll
    np.testing.assert_allclose(leaderboard, training.selection_score, rtol=1e-7)
    epoch = protocol["selected_epoch"]
    assert leaderboard.idxmin() == epoch
    np.testing.assert_allclose(rmse(val.predicted_j-val.actual_j), training.at[epoch, "validation_rmse_j"], rtol=1e-6)
    scored, scores = holdout_scores(folder, site, test)
    example = check_example(folder, site, scored, test)
    cell_widths = [float(np.median(np.diff(axis))) for axis in site.edges_xyz]
    return {"site": name, "threshold_j": site.threshold_j, "shape_zyx": site.shape, "cell_m_xyz_median": cell_widths,
            "split_summary": regimes, "selected_epoch": epoch, "configured_epochs": protocol["epochs"],
            "best_daily_rmse_epoch": int(training.validation_rmse_j.idxmin()),
            "same_grid_matched_event_scores": scores, "same_grid_example": example,
            "posthoc_validation_only_scale": calibration(val, test)}


def report(sites):
    rows = ["# 直接能量试验的复核与论文证据边界", "",
            "**现有数据支持一次探索性留后对照。** 独立复核通过了四面逐日标签、同批逐震能量、验证轮次及示例三维场的核对。当前图件说明了按焦耳构造次日能量场的可行性。四面的直接模型在同一体素网格内均落后于冻结次数份额的空间 NLL，日总量也均落后于前九日能量均值。", "",
            "## 可重复的技术检查", "",
            "- 人为放大起报当日及之后的事件后，CNN 的起报前输入逐元素相同。到了后续窗口，该改变进入历史特征。所有真实日期的达标事件和前九日日均能量均从冻结目录逐条重算。",
            "- 原论文两面使用原有 5 m 体素，赵楼两面使用本次约 25 m×25 m×10 m 的体素。空间 NLL 和物理体积捕获只在每个面自己的相同网格上配对。质量 NLL 含格子大小的影响，直接比较不同工作面的原始值会混入分辨率差异。",
            "- 训练日志的选中轮次由验证期的相对日 RMSE 与等日权空间 NLL 决定。发布函数接受训练、验证和留后阶段的归档日期，训练或验证日期的回放可用于演示。目录只有发生时间，实际入库时刻仍需现场资料。", "",
            "## 日总量的历史分布与校准", "",
            "| 工作面 | 训练／验证／留后日均能量（kJ） | 训练最大日占未中心化平方和 | 验证拟合乘数 | 留后 RMSE 前九日→直接→验证校准（kJ） |",
            "|---|---:|---:|---:|---:|"]
    for row in sites:
        phases = row["split_summary"]
        means = "／".join(f"{phases[phase]['mean_day_j']/1000:.2f}" for phase in SPLITS)
        cal = row["posthoc_validation_only_scale"]
        rmses = "→".join(f"{cal[key]/1000:.2f}" for key in
                         ("test_history_rmse_j", "test_raw_rmse_j", "test_validation_scaled_rmse_j"))
        rows.append(f"| {row['site']} | {means} | {phases['train']['peak_share_of_uncentered_square']:.1%} | {cal['validation_scale']:.3f} | {rmses} |")
    rows += ["", "最大日的平方占比衡量原始焦耳目标对大事件的敏感程度。验证期拟合乘数后，四面留后 RMSE 仍高于前九日基线。JSON 中另存留后最优乘数，只用于诊断跨时期误差。", "",
             "## 拟纳入论文时的证据门槛", "",
             "原论文以次日次数和条件三维位置为主，直接能量场对应新增任务。当前优化已经参考过既有留后表现，应标为探索性。未来在独立后续时期或工作面预先锁定输入、强基线、主评分及关注体积后，再判断改进能否复现。", "",
             "日总量以全留后日期的 RMSE 为主，配套报告 MAE、偏差和去除峰日的敏感性。空间以同总量、同网格、同事件样本的归一化能量份额交叉熵为主，配套报告正日等权与固定物理体积能量捕获。", "",
             "若主张有预测增益，主评分的时间区块配对区间应支持改善，紧预算能量捕获应满足事前设定的非劣效界值。若只拟证明技术可行，可呈现现有守恒、预测示例和如实报告的负结果。", ""]
    (OUTPUT / "protocol_audit.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    check_causal_fixture()
    sites = [audit_site(site) for site in THRESHOLDS]
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "protocol_audit.json").write_text(json.dumps({"trainer_future_perturbation": "passed", "sites": sites},
                                                           ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    report(sites)
    for row in sites:
        print(row["site"], row["shape_zyx"], row["selected_epoch"], row["same_grid_example"]["date"])


if __name__ == "__main__":
    main()
