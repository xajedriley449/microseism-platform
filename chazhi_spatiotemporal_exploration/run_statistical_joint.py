"""Pair statistical space and count forecasts on the two locked historical cohorts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/statistical_forecast_v4"
EAST = ROOT.parent / "chazhi_6306_new6"
WEST = ROOT.parent / "chazhi_1208_new6"
EAST_HM = EAST / "results/new6_count_field_reporting_correction_v1/joint_verified.csv"
EAST_T = EAST / "imported_results/triview_joint_field_v1/event_metrics.csv"
EAST_T_LAG = EAST / "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
WEST_HM = WEST / "results/new6_count_heads_v1/joint_daily.csv"
WEST_XYZ = WEST / "results/new6_spatial_pilot_v1/evaluation/event_metrics.csv"
SITES = ("6306", "1208")
SPLITS = ("validation", "evaluation")
EXPECTED = {"6306": {"validation": (365, 36), "evaluation": (383, 139)},
            "1208": {"validation": (31, 56), "evaluation": (120, 105)}}
REGIMES = ("zero", "low", "active", "unknown")
BUDGETS = (0.01, 0.025, 0.05, 0.10)
COUNTS = ("train_mean", "history9", "poisson", "hgb")
SPACES = ("matched_kde", "recent_shift", "long_fixed", "long_shift", "mix_ff", "mix_fs", "mix_sf", "mix_ss")
DYNAMIC = ("mix_fs", "mix_sf", "mix_ss", "recent_shift")
SPACE_PAIRS = (("mix_fs", "mix_ff"), ("mix_ss", "mix_fs"), ("mix_sf", "mix_ff"), ("mix_ss", "mix_sf"),
               ("recent_shift", "matched_kde"), ("mix_fs", "matched_kde"))
SEED = 20261121
DRAWS = 10_000


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(name, payload):
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def keyed(rows, key):
    result = {}
    for row in rows:
        label = key(row)
        assert label not in result, label
        result[label] = row
    return result


def day_key(row):
    return row["split"], row["date"]


def event_key(row):
    return *day_key(row), row["source_row"], row["event_id"]


def count_loss(mu, n):
    return mu - n * math.log(mu) + math.lgamma(n + 1)


class MonthBlocks:
    def __init__(self, dates):
        months = np.arange(np.datetime64(min(dates)[:7]), np.datetime64(max(dates)[:7]) + 1)
        self.indices = {str(month): i for i, month in enumerate(months)}
        self.draws = np.random.default_rng(SEED).integers(len(months), size=(DRAWS, len(months)))

    def paired(self, dates, differences):
        differences = np.asarray(differences, dtype=float)
        ids = [self.indices[date[:7]] for date in dates]
        counts = np.bincount(ids, minlength=len(self.indices))
        sums = np.bincount(ids, weights=differences, minlength=len(self.indices))
        active = counts > 0
        lo, hi, loo_lo, loo_hi, valid_draws = None, None, None, None, 0
        if active.sum() >= 2:
            resampled_n = counts[self.draws].sum(axis=1)
            good = resampled_n > 0
            means = sums[self.draws[good]].sum(axis=1) / resampled_n[good]
            lo, hi = map(float, np.quantile(means, [0.025, 0.975]))
            valid_draws = int(good.sum())
            loo = (sums.sum() - sums[active]) / (len(dates) - counts[active])
            loo_lo, loo_hi = float(loo.min()), float(loo.max())
        return dict(estimate=float(differences.mean()) if len(dates) else None, q025=lo, q975=hi,
                    leave_month_min=loo_lo, leave_month_max=loo_hi, observations=len(dates),
                    supported_months=int(active.sum()), total_months=len(counts), valid_draws=valid_draws)


def load_site(site, count_rows):
    days = keyed(read_rows(OUT / f"spatial_{site}_days.csv"), day_key)
    counts = keyed((r for r in count_rows if r["site"] == site), lambda row: (*day_key(row), row["method"]))
    assert counts.keys() == {(*day, method) for day in days for method in COUNTS}
    event_rows = read_rows(OUT / f"spatial_{site}_events.csv")
    by_event = defaultdict(dict)
    identity = {}
    for row in event_rows:
        key = event_key(row)
        score = (row["method"], float(row["budget"]))
        coords = tuple(float(row[col]) for col in ("x_m", "y_m", "z_m"))
        indices = tuple(int(row[col]) for col in ("ix", "iy", "iz"))
        record = (*coords, *indices, int(row["energy_band"]), float(row["cell_volume_m3"]))
        assert key[:2] in days and int(row["energy_band"]) in (2, 3) and record[-1] > 0
        assert key not in identity or identity[key] == record, key
        identity[key] = record
        assert score not in by_event[key], (key, score)
        by_event[key][score] = row

    expected_scores = {(arm, budget) for arm in SPACES for budget in BUDGETS}
    by_day = defaultdict(list)
    for key, scores in by_event.items():
        assert scores.keys() == expected_scores, key
        for field in SPACES:
            nll, hit, distance = np.asarray(
                [(float(scores[field, budget]["density_nll"]), int(scores[field, budget]["hit"]),
                  float(scores[field, budget]["distance_m"])) for budget in BUDGETS]
            ).T
            assert np.isfinite(nll).all() and np.ptp(nll) <= 1e-12 and np.all(np.diff(hit) >= 0), (key, field)
            assert np.isin(hit, (0, 1)).all() and distance.min() >= 0 and np.max(np.diff(distance)) <= 1e-10
        by_day[key[:2]].append(key)
    for day, row in days.items():
        n = int(row["n_cd"])
        assert row["regime"] in REGIMES and n == len(by_day[day]), day
        for method in COUNTS:
            prediction = counts[*day, method]
            mu = float(prediction["mu"])
            assert n == int(prediction["n_cd"]) and mu >= 0.01, (day, method)
            assert math.isclose(count_loss(mu, n), float(prediction["poisson_nll"]), abs_tol=1e-9), (day, method)
    for split, (n_days, n_events) in EXPECTED[site].items():
        assert sum(d[0] == split for d in days) == n_days
        assert sum(e[0] == split for e in by_event) == n_events
    return days, counts, by_event, identity, by_day


def space_nll(events, key, method):
    return float(events[key][method, BUDGETS[0]]["density_nll"])


def select_models(sites, declared):
    locked = {}
    for site, (_, counts, events, _, _) in sites.items():
        validation = [key for key in events if key[0] == "validation"]
        assert validation
        spatial_losses = {arm: float(np.mean([space_nll(events, key, arm) for key in validation])) for arm in DYNAMIC}
        count_losses = {}
        for arm in COUNTS:
            values = [float(r["poisson_nll"]) for (split, _, field), r in sorted(counts.items())
                      if split == "validation" and field == arm]
            count_losses[arm] = float(np.mean(values))
        simple = min(COUNTS[:3], key=count_losses.__getitem__)
        selected = min(COUNTS, key=count_losses.__getitem__)
        assert declared[site]["simple"] == simple and declared[site]["selected"] == selected, (site, declared[site])
        locked[site] = dict(simple_count=simple, selected_count=selected,
                            dynamic_space=min(DYNAMIC, key=spatial_losses.__getitem__),
                            count_validation_nll=count_losses, dynamic_validation_density_nll=spatial_losses)
    return locked


def space_metrics(site, days, events):
    rows, contrasts, hit_changes = [], [], []
    for split in SPLITS:
        period = sorted(d for d in days if d[0] == split)
        blocks = MonthBlocks([d[1] for d in period])
        for regime in ("all", *REGIMES):
            eligible = {d for d in period if regime == "all" or days[d]["regime"] == regime}
            keys = sorted(key for key in events if key[:2] in eligible)
            dates = [key[1] for key in keys]
            cohort = dict(site=site, split=split, regime=regime, days=len(eligible),
                          event_days=len(set(dates)), events=len(keys))
            nll = {arm: np.asarray([space_nll(events, key, arm) for key in keys]) for arm in SPACES}
            for arm in SPACES:
                for budget in BUDGETS:
                    selected = [events[key][arm, budget] for key in keys]
                    rows.append(dict(**cohort, method=arm, budget=budget,
                                     density_nll=float(nll[arm].mean()) if keys else None,
                                     hits=sum(int(r["hit"]) for r in selected),
                                     mean_distance_m=float(np.mean([float(r["distance_m"]) for r in selected])) if keys else None))
            for left, right in SPACE_PAIRS:
                contrasts.append(dict(**cohort, contrast=f"{left}-{right}",
                                      metric="density_nll", **blocks.paired(dates, nll[left] - nll[right])))
                for budget in BUDGETS:
                    changes = np.array([int(events[key][left, budget]["hit"]) - int(events[key][right, budget]["hit"])
                                        for key in keys], dtype=int)
                    hit_changes.append(dict(**cohort, contrast=f"{left}-{right}", budget=budget,
                                            gained=int((changes == 1).sum()), lost=int((changes == -1).sum()),
                                            net_hits=int(changes.sum()), **blocks.paired(dates, changes)))
            interaction = (nll["mix_ss"] - nll["mix_fs"]) - (nll["mix_sf"] - nll["mix_ff"])
            contrasts.append(dict(**cohort, contrast="interaction", metric="density_nll",
                                  **blocks.paired(dates, interaction)))
    return rows, contrasts, hit_changes


def scoring_groups(site, period, days, counts):
    yield "all", period
    for regime in REGIMES:
        yield regime, [d for d in period if days[d]["regime"] == regime]
    for flag, label in ((False, "recorded_zero"), (True, "recorded_positive")):
        yield label, [d for d in period if bool(int(days[d]["n_cd"])) == flag]
    if site == "6306":
        for minimum, label in ((True, "coverage_proxy_ge7"), (False, "coverage_proxy_lt7")):
            yield label, [d for d in period if (int(counts[*d, "train_mean"]["coverage_proxy_days"]) >= 7) == minimum]


def joint_metrics(site, days, counts, events, identity, by_day, locked):
    daily, count_metrics, count_pairs, joint_summary, joint_pairs = [], [], [], [], []
    simple, selected, dynamic = (locked[key] for key in ("simple_count", "selected_count", "dynamic_space"))
    arms = {
        "simple_matched": (simple, "matched_kde"),
        "selected_matched": (selected, "matched_kde"),
        "simple_dynamic": (simple, dynamic),
        "selected_dynamic": (selected, dynamic),
    }
    for split in SPLITS:
        period = sorted(d for d in days if d[0] == split)
        blocks = MonthBlocks([d[1] for d in period])
        scores = {}
        for day in period:
            keys = by_day[day]
            n = len(keys)
            voxel_factorial = math.fsum(math.lgamma(m + 1) for m in Counter(identity[k][3:6] for k in keys).values())
            correction = voxel_factorial - math.lgamma(n + 1)
            count_by_method = {method: float(counts[*day, method]["poisson_nll"]) for method in COUNTS}
            for label, (count, space) in arms.items():
                mu = float(counts[*day, count]["mu"])
                mass_nll = math.fsum(space_nll(events, key, space) - math.log(identity[key][-1]) for key in keys)
                value = count_by_method[count] + mass_nll + correction
                assert n > 0 or (mass_nll == 0 and value == mu), (site, day, label)
                scores[day, label] = dict(
                    site=site, split=split, date=day[1], regime=days[day]["regime"], arm=label, count_method=count,
                    space_method=space, n_cd=n, mu=mu, p_at_least_one=-math.expm1(-mu), count_nll=count_by_method[count],
                    spatial_mass_nll=mass_nll, voxel_factorial=voxel_factorial, factorial_correction=correction,
                    joint_nll=value,
                )
                daily.append(scores[day, label])
            c0, c1, s0, s1 = (scores[day, arm] for arm in arms)
            assert abs((s1["joint_nll"] - c0["joint_nll"]) -
                       ((c1["joint_nll"] - c0["joint_nll"]) + (s0["joint_nll"] - c0["joint_nll"]))) < 1e-10
        for group, group_days in scoring_groups(site, period, days, counts):
            n_days = len(group_days)
            observed = np.asarray([int(days[d]["n_cd"]) for d in group_days])
            base = dict(site=site, split=split, group=group, days=n_days, events=int(observed.sum()))
            dates = [d[1] for d in group_days]
            count_scores = {method: np.asarray([float(counts[*d, method]["poisson_nll"]) for d in group_days])
                            for method in COUNTS}
            for method in COUNTS:
                mu = np.asarray([float(counts[*d, method]["mu"]) for d in group_days])
                error = mu - observed
                brier = (-np.expm1(-mu) - (observed > 0)) ** 2
                count_metrics.append(dict(**base, method=method,
                                          count_nll=float(count_scores[method].mean()) if n_days else None,
                                          mae=float(np.abs(error).mean()) if n_days else None,
                                          rmse=float(np.linalg.norm(error) / np.sqrt(n_days)) if n_days else None,
                                          brier=float(brier.mean()) if n_days else None,
                                          mean_mu=float(mu.mean()) if n_days else None))
            count_comparisons = dict.fromkeys((("hgb", "poisson"), ("hgb", "history9"),
                                               ("hgb", "train_mean"), (selected, simple)))
            for left, right in count_comparisons:
                count_pairs.append(dict(**base, contrast=f"{left}-{right}",
                                        **blocks.paired(dates, count_scores[left] - count_scores[right])))
            joint = {arm: np.asarray([scores[d, arm]["joint_nll"] for d in group_days]) for arm in arms}
            for arm, (count, space) in arms.items():
                joint_summary.append(dict(**base, arm=arm, count_method=count, space_method=space,
                                          joint_nll=float(joint[arm].mean()) if n_days else None,
                                          count_nll=float(count_scores[count].mean()) if n_days else None))
            for arm in ("selected_dynamic", "selected_matched", "simple_dynamic"):
                joint_pairs.append(dict(**base, contrast=f"{arm}-simple_matched",
                                        **blocks.paired(dates, joint[arm] - joint["simple_matched"])))
    return daily, count_metrics, count_pairs, joint_summary, joint_pairs


def archived_diagnostics(site, days, events, identity, joint_daily):
    if site == "6306":
        sources = read_rows(EAST_HM)
        hm = [r for r in sources if r["mu_method"] == "HM" and r["spatial_arm"] == "T"]
        stored_space, expected_arm = read_rows(EAST_T), "T"
        fields = ("count_poisson_nll_recomputed", "spatial_probability_mass_nll", "voxel_factorial_constant",
                  "joint_voxel_poisson_nll_recomputed")
        label = "archived_HM_and_T"
    else:
        hm = [r for r in read_rows(WEST_HM) if r["method"] == "HM" and r["spatial_arm"] == "XYZ"]
        stored_space, expected_arm = read_rows(WEST_XYZ), "XYZ"
        fields = ("count_poisson_nll", "spatial_mass_nll", "factorial_correction", "joint_voxel_poisson_nll")
        label = "archived_HM_and_XYZ"
    archive_days = keyed(hm, lambda r: (*day_key(r), r["spatial_seed"]))
    seeds = ("42", "43", "44")
    assert archive_days.keys() == {(*day, seed) for day in days for seed in seeds}

    ids = keyed(events, lambda key: (*key[:2], key[-1]))
    space = keyed((r for r in stored_space if r["arm"] == expected_arm and r["view"] == "XYZ"),
                  lambda row: (*day_key(row), row["event_id"], row["seed"]))
    assert space.keys() == {(*event, seed) for event in ids for seed in seeds}
    archive_mass = defaultdict(float)
    for (*key, seed), row in space.items():
        key = tuple(key)
        canonical = ids[key]
        assert "source_row" not in row or row["source_row"] == canonical[-2]
        archive_mass[*key[:2], seed] += float(row["density_nll"]) - math.log(identity[canonical][-1])
    selected = keyed((r for r in joint_daily if r["arm"] == "selected_dynamic"), day_key)
    records, max_mass_error, max_factorial_error = [], 0.0, 0.0
    for day, value in sorted(selected.items()):
        nll, mass, joint = [], [], []
        for seed in seeds:
            archived = archive_days[*day, seed]
            n = int(archived["n_cd"])
            count, space_nll_value, correction, total = map(float, (archived[field] for field in fields))
            assert n == value["n_cd"] and abs(count - count_loss(float(archived["mu"]), n)) < 1e-6
            assert abs(count + space_nll_value + correction - total) < 1e-8
            max_mass_error = max(max_mass_error, abs(archive_mass[*day, seed] - space_nll_value))
            max_factorial_error = max(max_factorial_error, abs(value["factorial_correction"] - correction))
            nll.append(count)
            mass.append(space_nll_value)
            joint.append(total)
        records.append(dict(
            site=site, split=day[0], date=day[1], n_cd=value["n_cd"], archive=label,
            archive_count_nll=math.fsum(nll) / len(seeds), archive_spatial_mass_nll=math.fsum(mass) / len(seeds),
            archive_joint_nll=math.fsum(joint) / len(seeds), statistical_count_nll=value["count_nll"],
            statistical_spatial_mass_nll=value["spatial_mass_nll"], statistical_joint_nll=value["joint_nll"],
        ))
    assert max_mass_error < 1e-5 and max_factorial_error < 1e-6, (site, max_mass_error, max_factorial_error)
    audit = dict(archive=label, event_keys_per_seed=len(ids), matched_days=len(records), seeds=list(seeds),
                 max_mass_error=max_mass_error, max_factorial_error=max_factorial_error)
    summaries = []
    for split in SPLITS:
        cohort = [r for r in records if r["split"] == split]
        dates = [r["date"] for r in cohort]
        blocks = MonthBlocks(dates)
        for metric in ("count_nll", "spatial_mass_nll", "joint_nll"):
            historical, current = (np.array([r[f"{prefix}_{metric}"] for r in cohort])
                                   for prefix in ("archive", "statistical"))
            summaries.append(dict(site=site, split=split, archive=label, metric=metric,
                                  archive_score=float(historical.mean()), statistical_score=float(current.mean()),
                                  **blocks.paired(dates, current - historical)))
    return records, summaries, audit


def lagged_t_scores(days, events, dynamic):
    archive = keyed((r for r in read_rows(EAST_T_LAG) if r["method"] == "T_Dminus2_all" and r["view"] == "XYZ"),
                    lambda r: (*event_key(r), float(r["budget"])))
    assert archive.keys() == {(*key, fraction) for key in events for fraction in BUDGETS}
    rows = []
    for split in SPLITS:
        period = sorted(d[1] for d in days if d[0] == split)
        events_at_split = sorted(key for key in events if key[0] == split)
        for budget in BUDGETS:
            for method in ("matched_kde", dynamic):
                values = [archive[*key, budget] for key in events_at_split]
                assert all(row["energy_band"] == events[key][method, budget]["energy_band"]
                           for key, row in zip(events_at_split, values, strict=True))
                t = np.array([float(r["density_nll"]) for r in values])
                stats = np.array([space_nll(events, key, method) for key in events_at_split])
                rows.append(dict(site="6306", split=split, method=method, reference="T_Dminus2_all", budget=budget,
                                 frozen_t_hits=sum(int(r["hit"]) for r in values),
                                 statistical_hits=sum(int(events[key][method, budget]["hit"]) for key in events_at_split),
                                 frozen_t_density_nll=float(t.mean()), statistical_density_nll=float(stats.mean()),
                                 **MonthBlocks(period).paired([key[1] for key in events_at_split], stats - t)))
    return rows


def checked_case(site, date, arm, mu, observed_cells, expected_nll):
    script = ROOT / f"run_statistical_space_{site}.py"
    if site == "6306":
        path = OUT / f"spatial_6306_case_{date}_{arm}_mu{mu:g}.npz"
    else:
        path = OUT / "cases" / f"1208_{date}_{arm}_mu_{mu!r}.npz"
    metadata = path.with_suffix(".json")
    if not (path.is_file() and metadata.is_file()):
        subprocess.run(
            [sys.executable, "-B", str(script), "--case-date", date, "--case-method", arm, "--case-mu", repr(mu)],
            cwd=ROOT, check=True,
        )
    recorded = read_json(metadata)
    sha = digest(path)
    assert math.isclose(float(recorded["mu"]), mu, abs_tol=1e-12), metadata
    assert recorded.get("npz_sha256", recorded.get("sha256")) == sha
    with np.load(path) as source:
        mass, count = source["p"], source["lambda"]
        assert mass.shape == count.shape and math.isclose(float(mass.sum()), 1.0, abs_tol=1e-10)
        assert np.allclose(count, mass * mu, rtol=1e-12, atol=0)
        assert math.isclose(float(count.sum()), mu, abs_tol=1e-10)
        occupied = math.fsum(-math.log(float(count[cell])) for cell in observed_cells)
        factorial = math.fsum(math.lgamma(n + 1) for n in Counter(observed_cells).values())
        nll = float(count.sum()) + occupied + factorial
        assert math.isclose(nll, expected_nll, rel_tol=0, abs_tol=1e-9), (site, date, nll, expected_nll)
    return dict(site=site, date=date, space_method=arm, mu=mu, shape_zyx=list(mass.shape),
                relative_path=path.relative_to(OUT).as_posix(), sha256=sha, nll_from_count_field=nll)


def verify_cases(joint_daily, sites):
    result = []
    for site in SITES:
        selected = [r for r in joint_daily if r["site"] == site and r["split"] == "evaluation"
                    and r["arm"] == "selected_dynamic"]
        for positive in (True, False):
            row = next(r for r in selected if bool(r["n_cd"]) == positive)
            identity, by_day = sites[site][3:]
            cells_zyx = [identity[key][3:6][::-1] for key in by_day[day_key(row)]]
            item = checked_case(site, row["date"], row["space_method"], row["mu"], cells_zyx, row["joint_nll"])
            result.append(dict(**item, observed_n_cd=row["n_cd"], joint_nll=row["joint_nll"]))
    write_json("case_verification.json", result)
    return result


def interval(row):
    if row["estimate"] is None:
        return "—"
    if row["q025"] is None:
        return f"{row['estimate']:+.4f}"
    return f"{row['estimate']:+.4f} [{row['q025']:+.4f}, {row['q975']:+.4f}]"


def write_report(tables, locked, cases):
    eval_space = keyed((r for r in tables["space_summary.csv"] if r["split"] == "evaluation"),
                       lambda r: (r["site"], r["regime"], r["method"], r["budget"]))
    eval_contrasts = keyed((r for r in tables["space_contrasts.csv"] if r["split"] == "evaluation"),
                           lambda r: (r["site"], r["regime"], r["contrast"]))
    eval_count = keyed((r for r in tables["count_summary.csv"] if r["split"] == "evaluation"),
                       lambda r: (r["site"], r["group"], r["method"]))
    eval_count_delta = keyed((r for r in tables["count_contrasts.csv"] if r["split"] == "evaluation"),
                             lambda r: (r["site"], r["group"], r["contrast"]))
    eval_joint = keyed((r for r in tables["joint_summary.csv"] if r["split"] == "evaluation"),
                       lambda r: (r["site"], r["group"], r["arm"]))
    eval_joint_delta = keyed((r for r in tables["joint_contrasts.csv"] if r["split"] == "evaluation"),
                             lambda r: (r["site"], r["group"], r["contrast"]))
    ref = keyed((r for r in tables["archive_summary.csv"] if r["split"] == "evaluation"),
                lambda r: (r["site"], r["metric"]))
    t = next(r for r in tables["archive_Dminus2_T_space.csv"] if r["split"] == "evaluation"
             and r["budget"] == 0.025 and r["method"] == locked["6306"]["dynamic_space"])
    labels = {"zero": "0 m", "low": "(0,7] m", "active": ">7 m", "unknown": "未知", "all": "全期"}
    lines = [
        "# 两工作面独立统计时空预测",
        "",
        "北京时间目标日 00:00 发行，预测未来 24 小时公共 XYZ 域内能量 ≥10,000 J 的目录事件。"
        "两矿日期均为已查看的历史回放。6306 评价 383 个日历日、139 个事件，空白日计零条目录记录。"
        "以前九自然日出现任意源目录事件的天数作为覆盖代理。1208 评价 120 个合格日、105 个事件，"
        "沿用同日 SOS 对账的既有试点队列。对账仅作标签和样本资格，目标日报不入特征。"
        "历史日报按 D−2 假设，真实到达时间待核。1208 使用描述性矩形域。",
        "",
        "## 工作面相对坐标与矿区固定坐标",
        "",
        "短期场使用前九日 A+B，长期场使用既有训练 C+D 池。两矿各用本地已锁定的水平／垂向带宽 "
        "40／80 m 和 40／5 m。融合按 75% 近期和 25% 长期的归一化质量。"
        "四臂记号依次表示近期和长期，F 为矿区固定，S 为随面。随面近期场逐日按 C[D−2]−C[s−2] 沿 X 平移，"
        "缺报或累计差为负时该历史事件保持原位。长期场沿用既有对齐规则。"
        "1%、2.5%、5%、10% 预算采用同矿相同真体积排序。条件空间分母为事件。",
        "",
        "| 空间臂 | 6306 NLL | 6306 命中（/139） | 1208 NLL | 1208 命中（/105） |",
        "|---|---:|---|---:|---|",
    ]
    for method in SPACES:
        cells = []
        for site in SITES:
            arms = [eval_space[site, "all", method, budget] for budget in BUDGETS]
            cells += [f"{arms[0]['density_nll']:.4f}", " / ".join(str(r["hits"]) for r in arms)]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "同事件 NLL 差按左减右计算。括号为 10,000 次整月配对重抽的 95% 区间。"
        "重抽保留空月，排除没有评分单位的抽样；1208 四个月的区间用作描述。"
        "删月范围、其余对比、命中增减和距离见逐项表。0 m 表示七日累计值无变化。",
        "", "| 工作面 | 七日净进尺 | 日历日／事件数 | 长期坐标 FS−FF | 近期坐标 SS−FS |",
        "|---|---|---:|---:|---:|",
    ])
    for site in SITES:
        for regime in labels:
            long = eval_contrasts[site, regime, "mix_fs-mix_ff"]
            recent = eval_contrasts[site, regime, "mix_ss-mix_fs"]
            lines.append(f"| {site} | {labels[regime]} | {long['days']}/{long['events']} | {interval(long)} | {interval(recent)} |")
    lines.extend([
        "",
        "长期场随面后，两矿的 NLL 在近期固定和近期随面两种条件下均降低。"
        "近期随面则在 6306 提高了 NLL，在 1208 降低了 NLL，两种长期场下方向一致。"
        "两矿在 >7 m 组延续这一分化。1208 的近期平移收益体现在密度，近期固定和随面的四档命中数一致。"
        "0 m 组仅有 7 和 1 个事件，分层结果对应日报累计值。",
    ])

    lines.extend([
        "", "## 次数模型",
        "",
        "两个表格模型共享起报前计数、历史窗口覆盖和滞后进尺特征。"
        "HGB 在训练末段按固定两组复杂度选型，再在全训练期重拟合。"
        "1208 中 D−1 仅靠日报确认的零记录按缺测处理，D−2 及更早可用。"
        "表为每个评价日的完整 Poisson NLL。MAE、RMSE、发生概率 Brier 和分层配对见 CSV。",
        "", "| 工作面 | 训练均值 | 九日历史 | Poisson | HGB | HGB−Poisson |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for site in SITES:
        estimates = [f"{eval_count[site, 'all', method]['count_nll']:.4f}" for method in COUNTS]
        lines.append(f"| {site} | " + " | ".join(estimates) + f" | {interval(eval_count_delta[site, 'all', 'hgb-poisson'])} |")
    high = eval_count_delta["6306", "coverage_proxy_ge7", "hgb-poisson"]
    low = eval_count_delta["6306", "coverage_proxy_lt7", "hgb-poisson"]
    empirical = eval_count_delta["6306", "all", "hgb-history9"]
    lines.extend([
        "", f"6306 的历史覆盖代理 ≥7 日组有 {high['days']} 个评价日，HGB−Poisson 为 {interval(high)}。"
        f"其余 {low['days']} 日为 {interval(low)}。HGB 相对九日历史均值的配对差为 {interval(empirical)}。"
        "代理组仍是目录范围，监测在线完整性待核。",
        "",
        "## 完整预测与同期强对照",
        "",
        "验证期独立锁定次数头和动态空间头。空间概率质量 p 与日均次数 μ 相乘得到各体素期望次数 λ。"
        "每日联合体素 Poisson NLL 用真实体素质量及格内计数阶乘精确计算，零事件日得分等于 μ。",
        "",
        "| 工作面 | 验证锁定的挑战者 | 同期简单对照 | 挑战者 NLL／日 | 简单对照 NLL／日 | 配对差及月块 95% 区间 |",
        "|---|---|---|---:|---:|---:|",
    ])
    for site in SITES:
        stats = eval_joint[site, "all", "selected_dynamic"]
        base = eval_joint[site, "all", "simple_matched"]
        delta = eval_joint_delta[site, "all", "selected_dynamic-simple_matched"]
        lines.append(f"| {site} | {stats['count_method']} × {stats['space_method']} | {base['count_method']} × matched_kde | "
                     f"{stats['joint_nll']:.4f} | {base['joint_nll']:.4f} | {interval(delta)} |")
    same_heads = [site for site in SITES if locked[site]["selected_count"] == locked[site]["simple_count"]]
    if same_heads:
        lines.extend(["", f"{'、'.join(same_heads)} 的四选一与三选一验证规则锁定了相同次数头。"
                      "二乘二的对应组合评分相同，主差完全来自空间。"])
    if cases:
        lines.extend(["", "四个完整格网案例用锁定模型的 μ 重建，两矿各有一个活动日和一个零事件日。"
                      "逐格 λ=μp 且全域 Σp=1、Σλ=μ 均已核验。见 case_verification.json。"])
    lines.extend([
        "", "## 归档模型诊断",
        "",
        "按日期、事件和体素阶乘核对归档的同域联合指标，表中为三个模型种子各自评分后按日平均。"
        "6306 归档 HM 与 T 含目标日采动代理的历史口径。前两日报版 T 使用冻结权重替换既有输入。"
        "1208 归档是 HM 与本矿 XYZ 空间模型，使用滞后采动和其归档目录核对口径。"
        "以下诊断用于解释各分量和信息边界；同期强对照为上表的简单次数头与 matched KDE。",
        "",
        "| 工作面 | 归档日次数 NLL | 归档联合 NLL／日 | 统计挑战者联合减归档 |",
        "|---|---:|---:|---:|",
    ])
    for site in SITES:
        old_count, old_joint = (ref[site, key] for key in ("count_nll", "joint_nll"))
        lines.append(f"| {site} | {old_count['archive_score']:.4f} | {old_joint['archive_score']:.4f} | {interval(old_joint)} |")
    count_gaps = [ref[site, "count_nll"]["estimate"] for site in SITES]
    space_gaps = [ref[site, "spatial_mass_nll"]["estimate"] for site in SITES]
    lines.extend([
        "",
        f"6306 和 1208 的次数 NLL 差仅为 {count_gaps[0]:+.4f} 和 {count_gaps[1]:+.4f}。"
        f"联合差主要来自空间分配，对应每日质量 NLL 差为 {space_gaps[0]:+.4f} 和 {space_gaps[1]:+.4f}。",
        "",
        f"6306 前两日报 T 的历史条件空间 NLL 为 {t['frozen_t_density_nll']:.4f}，"
        f"2.5% 预算命中 {t['frozen_t_hits']}/139。同事件的锁定动态 KDE 为 "
        f"{t['statistical_density_nll']:.4f} 和 {t['statistical_hits']}/139。",
        "",
        "## CPU 复现",
        "",
        "在本路线目录执行。逐事件表、逐日 μ 与联合 NLL、月块配对、各项输入审计和验证锁定记录均与本报告同目录。",
        "",
        "~~~powershell",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_statistical_counts.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_statistical_space_6306.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_statistical_space_1208.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_statistical_joint.py --cases",
        "~~~",
    ])
    (OUT / "独立统计预测报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true", help="Reconstruct or recheck the four locked count fields.")
    args = parser.parse_args()
    paths = [Path(__file__).resolve(), EAST_HM, EAST_T, EAST_T_LAG, WEST_HM, WEST_XYZ]
    paths += [OUT / name for name in ("实验方案.md", "count_predictions.csv", "count_selection.json", "count_audit.json",
                                      "count_training_selection.csv", "count_features_audit.csv")]
    paths += [OUT / f"spatial_{site}_{role}.{suffix}" for site in SITES
              for role, suffix in (("events", "csv"), ("days", "csv"), ("audit", "json"))]
    hashes = {path.relative_to(ROOT.parent).as_posix(): digest(path) for path in paths}
    for name in ("count_audit.json", *(f"spatial_{site}_audit.json" for site in SITES)):
        subs = read_json(OUT / name)
        for source, checksum in subs["source_sha256"].items():
            assert digest(ROOT.parent / source) == checksum, (name, source)
        for output, checksum in subs.get("output_sha256", {}).items():
            assert digest(OUT / output) == checksum, (name, output)
    predictions = read_rows(OUT / "count_predictions.csv")
    sites = {site: load_site(site, predictions) for site in SITES}
    locked = select_models(sites, read_json(OUT / "count_selection.json"))
    write_json("joint_selection.json", locked)
    space_files = ("space_summary.csv", "space_contrasts.csv", "space_hit_changes.csv")
    joint_files = ("joint_daily.csv", "count_summary.csv", "count_contrasts.csv", "joint_summary.csv", "joint_contrasts.csv")
    tables = {name: [] for name in (*space_files, *joint_files, "archive_daily.csv", "archive_summary.csv")}
    comparisons = {}
    for site, (days, counts, events, identity, by_day) in sites.items():
        for name, rows in zip(space_files, space_metrics(site, days, events), strict=True):
            tables[name].extend(rows)
        joint = joint_metrics(site, days, counts, events, identity, by_day, locked[site])
        for name, rows in zip(joint_files, joint, strict=True):
            tables[name].extend(rows)
        archive_days, archive_summary, comparison = archived_diagnostics(site, days, events, identity, joint[0])
        tables["archive_daily.csv"].extend(archive_days)
        tables["archive_summary.csv"].extend(archive_summary)
        comparisons[site] = comparison
    tables["archive_Dminus2_T_space.csv"] = lagged_t_scores(
        sites["6306"][0], sites["6306"][2], locked["6306"]["dynamic_space"],
    )
    for name, rows in tables.items():
        write_rows(name, rows)
    cases = verify_cases(tables["joint_daily.csv"], sites) if args.cases else []
    write_report(tables, locked, cases)
    assert hashes == {path.relative_to(ROOT.parent).as_posix(): digest(path) for path in paths}
    output_files = (*tables, "joint_selection.json", "独立统计预测报告.md", *(("case_verification.json",) if cases else ()))
    write_json("input_audit.json", {
        "status": "completed_and_verified", "compute": "CPU", "source_sha256": hashes,
        "output_sha256": {name: digest(OUT / name) for name in output_files},
        "archive_alignment": comparisons,
        "counts": {site: {"forecast_days": len(item[0]), "scored_events": len(item[2])} for site, item in sites.items()},
        "paired_month_blocks": {"draws": DRAWS, "seed": SEED, "rng_reinitialized_per_period": True,
                                "minimum_supported_months": 2},
        "case_field_checks": len(cases),
    })
    print(OUT / "独立统计预测报告.md")


if __name__ == "__main__":
    main()
