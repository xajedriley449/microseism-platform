"""Freeze and score a same-cohort two-mine statistical forecast reference."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import csv
import json
import math
from pathlib import Path

import numpy as np

from run_kde_coordinate_ablation import domain_axes, grid_indices
from run_statistical_joint import count_loss, digest, keyed, read_json, read_rows


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/release_statistical_reference_v5"
RELEASE = ROOT.parent / "chazhi_st_release_benchmark"
DAY_SOURCE = RELEASE / "cohorts/days.csv"
EVENT_SOURCE = RELEASE / "cohorts/events.csv"
MANIFEST = RELEASE / "cohorts/manifest.json"
ASSISTED = RELEASE / "report_assisted_6306/evaluation_days.csv"
COUNT = OUT / "count_daily.csv"
RAW = {
    site: ROOT.parent / f"chazhi_{site}_new6/data/source/events_local.csv" for site in ("6306", "1208")
}
EAST_DOMAIN = ROOT.parent / "chazhi_6306_new6/config/domain.json"
WEST_GRID = ROOT.parent / "chazhi_1208_new6/config/spatial_pilot.json"
COUNTS = ("history9", "calibrated_poisson")
SPACES = ("ab_matched", "all_unweighted", "face_locked")
ARMS = tuple(product(COUNTS, SPACES))
BASELINE = ARMS[0]
DRAWS = 10_000
SEED = 20261122
COHORTS = {
    ("6306", "strict", "train"): (433, 415),
    ("6306", "strict", "validation"): (119, 33),
    ("6306", "strict", "evaluation"): (254, 137),
    ("6306", "assisted", "evaluation"): (313, 139),
    ("1208", "sos", "train"): (241, 83),
    ("1208", "sos", "validation"): (31, 56),
    ("1208", "sos", "evaluation"): (120, 105),
}
MONTHS = {
    ("6306", "validation"): ("2022-01", "2022-12"),
    ("6306", "evaluation"): ("2023-01", "2024-01"),
    ("1208", "validation"): ("2023-03", "2023-03"),
    ("1208", "evaluation"): ("2023-04", "2023-07"),
}


def emit_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def emit_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def space_path(site):
    return OUT / f"spatial_{site}.csv"


def data_partition(path, split):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [row for row in csv.DictReader(file) if row["split"] == split]


def arm_id(arm):
    return "__".join(arm)


def key_event(row):
    return row["site"], row["date"], row["event_id"]


def cohort_keys():
    days = defaultdict(dict)
    public_days = keyed(read_rows(DAY_SOURCE), lambda r: (r["site"], r["date"]))
    for (site, day), row in public_days.items():
        cohort = "strict" if site == "6306" else "sos"
        group = (site, cohort, row["split"])
        if group not in COHORTS or row["event_process_strict"] != "1":
            continue
        n = int(row["target_cd_count"])
        assert n == int(row["catalog_cd_records"]), row
        assert site == "6306" or n == int(row["sos_cd_count"]), row
        days[group][day] = (n, row["target_count_basis"])

    sensitivity = days["6306", "assisted", "evaluation"]
    for row in read_rows(ASSISTED):
        if row["eligible_for_coverage_sensitivity"] != "1":
            continue
        n = int(row["observed_cd"])
        assert n == int(public_days["6306", row["date"]]["catalog_cd_records"])
        assert row["target_count_basis"] in ("raw_report_zero", "catalog_activity_proxy")
        sensitivity[row["date"]] = (n, row["target_count_basis"])
    strict = days["6306", "strict", "evaluation"]
    assert strict.keys() <= sensitivity.keys()
    assert all(value[0] == sensitivity[day][0] for day, value in strict.items())
    for group, (n_days, n_events) in COHORTS.items():
        assert len(days[group]) == n_days and sum(n for n, _ in days[group].values()) == n_events, group
    return days


def catalog_events(days, split):
    sites_in_scope = {(site, day) for (site, _, period), records in days.items() if period == split for day in records}
    west = read_json(WEST_GRID)["grid"]
    step = west["cell_m"]
    axes = {"6306": domain_axes(EAST_DOMAIN),
            "1208": tuple(np.arange(lo, hi + step / 2, step) for lo, hi in west["bounds_xyz_m"])}
    raw_by_site = {site: keyed(read_rows(path), lambda r: r["event_id"]) for site, path in RAW.items()}
    observed = defaultdict(dict)
    for row in data_partition(EVENT_SOURCE, split):
        site, day, ident = key_event(row)
        if (site, day) not in sites_in_scope or row["is_cd"] != "1":
            continue
        raw = raw_by_site[site][ident]
        xyz = tuple(float(raw[name]) for name in ("local_x_m", "local_y_m", "z_m"))
        cell = tuple(int(row[col]) for col in ("ix", "iy", "iz"))
        assert raw["source_row"] == row["source_row"] and raw["timestamp"][:10] == day
        assert cell == grid_indices(xyz, axes[site]), row
        assert int(row["energy_band"]) in (2, 3) and float(row["energy_j"]) >= 10_000
        assert raw["energy_band"] == row["energy_band"] and float(raw["energy_j"]) == float(row["energy_j"])
        volume = math.prod(float(edge[i + 1] - edge[i]) for i, edge in zip(cell, axes[site], strict=True))
        entry = dict(**row, x_m=xyz[0], y_m=xyz[1], z_m=xyz[2], voxel_volume_m3=volume)
        assert ident not in observed[site, day]
        observed[site, day][ident] = entry

    for (site, _, period), records in days.items():
        if period == split:
            assert all(n == len(observed[site, day]) for day, (n, _) in records.items())
    return observed


def normalize_scores(split, cohorts, observed):
    counts = keyed(data_partition(COUNT, split), lambda r: (r["site"], r["cohort"], r["date"], r["count_method"]))
    spaces = {}
    space_sources = {site: data_partition(space_path(site), split) for site in ("6306", "1208")}
    for site, rows in space_sources.items():
        for row in rows:
            key = (*key_event(row), row["space_method"])
            assert row["site"] == site and row["space_method"] in SPACES and key not in spaces, key
            spaces[key] = row
    audits = []
    joint, event_rows = [], []
    for (site, cohort, stage), days in cohorts.items():
        if stage != split:
            continue
        arm_days = defaultdict(set)
        event_support = Counter()
        for day, (n, basis) in sorted(days.items()):
            observed_events = observed[site, day]
            freq = Counter(tuple(row[axis] for axis in ("ix", "iy", "iz")) for row in observed_events.values())
            voxel_factorial = math.fsum(math.lgamma(m + 1) for m in freq.values())
            correction = voxel_factorial - math.lgamma(n + 1)
            for model in SPACES:
                masses = []
                for e, actual in observed_events.items():
                    scored = spaces.get((site, day, e, model))
                    if scored is None:
                        continue
                    assert all(str(scored[c]) == str(actual[c]) for c in ("source_row", "ix", "iy", "iz"))
                    assert all(float(scored[c]) == float(actual[c]) for c in ("x_m", "y_m", "z_m", "energy_j"))
                    assert scored["energy_band"] == actual["energy_band"]
                    assert math.isclose(float(scored["voxel_volume_m3"]), actual["voxel_volume_m3"], abs_tol=1e-10)
                    event_support[model] += 1
                    mass_nll = float(scored["mass_nll"])
                    assert math.isfinite(mass_nll) and mass_nll >= 0
                    masses.append(mass_nll)
                    budget_values = {}
                    for suffix in ("1", "2p5"):
                        hit, realized = (scored.get(f"{label}_{suffix}", "") for label in ("hit", "realized"))
                        if hit != "":
                            assert int(hit) in (0, 1) and 0 < float(realized) < 1
                        budget_values[f"hit_{suffix}"] = hit
                        budget_values[f"realized_{suffix}"] = realized
                    small, large = (budget_values[f"hit_{suffix}"] for suffix in ("1", "2p5"))
                    if small != "" and large != "":
                        assert int(small) <= int(large)
                    event_rows.append(dict(
                        site=site, cohort=cohort, split=split, date=day, event_id=e, source_row=actual["source_row"],
                        energy_j=actual["energy_j"], energy_band=actual["energy_band"],
                        target_label="C" if actual["energy_band"] == "2" else "D",
                        explicit_blast=actual["explicit_blast"], ix=actual["ix"], iy=actual["iy"], iz=actual["iz"],
                        x_m=actual["x_m"], y_m=actual["y_m"], z_m=actual["z_m"],
                        voxel_volume_m3=actual["voxel_volume_m3"], space_method=model, mass=math.exp(-mass_nll),
                        mass_nll=mass_nll, density_nll=mass_nll + math.log(actual["voxel_volume_m3"]),
                        **budget_values,
                    ))
                if len(masses) != n:
                    continue
                space_mass_nll = math.fsum(masses)
                for count in COUNTS:
                    prediction = counts.get((site, cohort, day, count))
                    if prediction is None:
                        continue
                    mu = float(prediction["mu"])
                    assert mu >= .01 and int(prediction["n_observed"]) == n, prediction
                    assert prediction["history_start"] <= prediction["history_end"] < day
                    nll_n = count_loss(mu, n)
                    p1 = -math.expm1(-mu)
                    p2 = p1 - mu * math.exp(-mu)
                    assert 0 <= p2 <= p1 <= 1
                    score = nll_n + space_mass_nll + correction
                    assert n or score == mu
                    assert math.isclose(nll_n, float(prediction["poisson_nll"]), abs_tol=1e-12, rel_tol=0)
                    arm = (count, model)
                    arm_days[arm].add(day)
                    joint.append(dict(
                        site=site, cohort=cohort, split=split, date=day, arm=arm_id(arm), count_method=count,
                        space_method=model, count_basis=basis, n_observed=n, mu=mu, count_poisson_nll=nll_n,
                        space_mass_nll_sum=space_mass_nll, voxel_factorial=voxel_factorial,
                        factorial_correction=correction, joint_nll=score, p_ge1=p1, p_ge2=p2,
                        observed_ge1=int(n >= 1), observed_ge2=int(n >= 2),
                        brier_ge1=(p1 - int(n >= 1)) ** 2, brier_ge2=(p2 - int(n >= 2)) ** 2,
                    ))
        full = set(days)
        common = set.intersection(*(arm_days[arm] for arm in ARMS))
        for arm in ARMS:
            audits.append(dict(
                site=site, cohort=cohort, split=split, arm=arm_id(arm), expected_days=len(full),
                expected_events=sum(n for n, _ in days.values()),
                scored_days=len(arm_days[arm]), scored_events=sum(days[day][0] for day in arm_days[arm]),
                common_days=len(common), common_events=sum(days[day][0] for day in common),
                available_event_scores=event_support[arm[1]],
                missing_dates="|".join(sorted(full - arm_days[arm])),
            ))
    return joint, event_rows, audits


def summarized(joint, audits):
    by_arm = defaultdict(list)
    for row in joint:
        by_arm[row["site"], row["cohort"], row["split"], row["arm"]].append(row)
    metrics = ("count_poisson_nll", "space_mass_nll_sum", "factorial_correction", "joint_nll", "brier_ge1", "brier_ge2")
    summary = []
    for audit in audits:
        key = tuple(audit[c] for c in ("site", "cohort", "split", "arm"))
        values = by_arm[key]
        row = dict(audit)
        row.update({col: float(np.mean([r[col] for r in values])) if values else None for col in metrics})
        row["observed_mean"] = float(np.mean([r["n_observed"] for r in values])) if values else None
        row["mean_mu"] = float(np.mean([r["mu"] for r in values])) if values else None
        summary.append(row)
    return summary


def select_validation(validation):
    selected = {}
    for site in ("6306", "1208"):
        rows = [r for r in validation if r["site"] == site]
        lookup = {row["arm"]: row for row in rows}
        valid = [lookup[arm_id(arm)] for arm in ARMS if lookup[arm_id(arm)]["scored_days"] == rows[0]["expected_days"]]
        assert valid, (site, "No full validation candidate")
        best = min(valid, key=lambda row: row["joint_nll"])
        selected[site] = {
            "arm": best["arm"],
            "count_method": best["arm"].split("__")[0],
            "space_method": best["arm"].split("__")[1],
            "validation_days": best["scored_days"],
            "validation_events": best["scored_events"],
            "validation_joint_nll": best["joint_nll"],
        }
    return selected


def compare_daily(joint, choices):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in joint:
        group = tuple(row[c] for c in ("site", "cohort", "split"))
        table = groups[group]
        assert row["date"] not in table[row["arm"]], row
        table[row["arm"]][row["date"]] = row
    summary = []
    for (site, cohort, split), table in groups.items():
        start, end = map(np.datetime64, MONTHS[site, split])
        months = np.arange(start, end + 1)
        index = {str(m): idx for idx, m in enumerate(months)}
        draws = np.random.default_rng(SEED).integers(len(months), size=(DRAWS, len(months)))
        for ref in dict.fromkeys((arm_id(BASELINE), choices[site]["arm"])):
            for arm in map(arm_id, ARMS):
                dates = sorted(table[arm].keys() & table[ref].keys())
                month_key = [index[day[:7]] for day in dates]
                ns = np.bincount(month_key, minlength=len(months))
                populated = ns > 0
                for metric in ("joint_nll", "count_poisson_nll", "space_mass_nll_sum", "brier_ge1", "brier_ge2"):
                    delta = np.array([table[arm][d][metric] - table[ref][d][metric] for d in dates])
                    value = float(delta.mean()) if dates else None
                    low, high, loo_min, loo_max = None, None, None, None
                    if populated.sum() >= 2:
                        sums = np.bincount(month_key, weights=delta, minlength=len(months))
                        n = ns[draws].sum(axis=1)
                        present = n > 0
                        estimates = sums[draws[present]].sum(axis=1) / n[present]
                        low, high = map(float, np.quantile(estimates, (0.025, 0.975)))
                        loo = (sums.sum() - sums[populated]) / (len(dates) - ns[populated])
                        loo_min, loo_max = float(loo.min()), float(loo.max())
                    summary.append(dict(
                        site=site, cohort=cohort, split=split, arm=arm, reference=ref, metric=metric, days=len(dates),
                        events=sum(table[arm][d]["n_observed"] for d in dates), supported_months=int(populated.sum()),
                        delta=value, q025=low, q975=high, leave_month_min=loo_min, leave_month_max=loo_max,
                    ))
    return summary


def summarize_budgets(event_rows):
    groups = defaultdict(list)
    for row in event_rows:
        groups[row["site"], row["cohort"], row["split"], row["space_method"]].append(row)
    out = []
    for key, rows in sorted(groups.items()):
        for nominal, suffix in ((0.01, "1"), (0.025, "2p5")):
            selected = [row for row in rows if row[f"hit_{suffix}"] != ""]
            out.append(dict(
                **dict(zip(("site", "cohort", "split", "space_method"), key, strict=True)),
                nominal_budget=nominal, mass_nll_mean=float(np.mean([r["mass_nll"] for r in rows])),
                events=len(rows), ranked_events=len(selected), hits=sum(int(r[f"hit_{suffix}"]) for r in selected),
                min_realized=float(min(float(r[f"realized_{suffix}"]) for r in selected)) if selected else None,
                max_realized=float(max(float(r[f"realized_{suffix}"]) for r in selected)) if selected else None,
            ))
    return out


def write_report(choices, summary, paired, budgets):
    lookup = keyed(summary, lambda row: tuple(row[k] for k in ("site", "cohort", "split", "arm")))
    ranking = keyed(budgets, lambda row: tuple(row[k] for k in ("site", "cohort", "split", "space_method", "nominal_budget")))
    intervals = keyed(paired, lambda row: tuple(row[k] for k in ("site", "cohort", "split", "arm", "reference", "metric")))
    titles = {"strict": "6306 严格", "assisted": "6306 日报辅助", "sos": "1208 SOS"}
    lines = [
        "# 两矿同起报统计参照",
        "",
        "北京时间目标日 00:00 起报未来 24 小时。目标为各矿原 XYZ 域内 E≥10,000 J 的记录。"
        "6306 严格队列要求目标日及此前九个自然日每日均至少有一条域内目录记录。"
        "此资格是覆盖代理。1208 使用事后 SOS 对账的冻结样本；目标日 SOS 仅用于评分标签和队列。"
        "D−2 日报实际到达时间待核。两矿评价均属于历史回放。",
        "",
        "两个次数头为前九日经验均值与训练期校准 Poisson。三种空间头为当地匹配 AB KDE、"
        "路线 3 已冻结的全活动未加权场、以及先前验证锁定的随面 KDE（6306 为近期固定与长期随面按 75/25 融合，"
        "1208 为近期随面 KDE）。全活动臂沿用其既有时间衰减、带宽和底座。各臂使用同一日期和原格网。",
        "6306 本地匹配与随面场使用 40/80 m 带宽，全活动场使用其原 40/5 m 带宽。"
        "空间头比较衡量完整预测配置的得分，涉及历史事件范围、时间权重、平滑和底座的共同差异。",
        "",
        "## 验证锁定与历史分数",
        "",
        "| 工作面／口径 | 日／震 | 验证锁定的次数 × 空间 | 次数 NLL／日 | 空间质量 NLL／日 | 联合 NLL／日 | Brier ≥1 | Brier ≥2 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for (site, cohort, split), _ in COHORTS.items():
        if split == "train":
            continue
        arm = choices[site]["arm"]
        r = lookup[site, cohort, split, arm]
        phase = "验证" if split == "validation" else "历史评价"
        halves = arm.replace("__", " × ")
        scores = [f"{r[metric]:.6f}" for metric in ("count_poisson_nll", "space_mass_nll_sum", "joint_nll", "brier_ge1", "brier_ge2")]
        lines.append(f"| {titles[cohort]} {phase} | {r['scored_days']}/{r['scored_events']} | {halves} | " +
                     " | ".join(scores) + " |")
    lines.extend([
        "", "联合公式为完整次数 Poisson NLL ＋ Σ事件格质量 NLL ＋ 体素阶乘减当日总次数阶乘。"
        "最后一项为 Σv log(nᵥ!)−log(n!)，零事件日的联合 NLL 等于 μ。"
        "验证按相同日期和事件上的平均联合 NLL 一次锁定。",
        "", "## 六臂完整对照",
        "",
        "表中数值为逐日平均联合 NLL。日报辅助仅做历史评价敏感性，使用严格组原锁定。"
        "含报告确认零与目录代理的日期逐日标注。",
        "",
        "| 次数 × 空间 | 6306 严格验证 | 6306 严格留后 | 6306 日报辅助留后 | 1208 SOS 验证 | 1208 SOS 留后 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    keys = [key for key in COHORTS if key[-1] != "train"]
    for arm in ARMS:
        values = [lookup[*key, arm_id(arm)]["joint_nll"] for key in keys]
        numbers = [f"{value:.6f}" if value is not None else "—" for value in values]
        lines.append(f"| {arm[0]} × {arm[1]} | " + " | ".join(numbers) + " |")
    lines.extend([
        "",
        "| 历史评价 | 锁定臂减 History9×AB 的联合 NLL／日 | 月块 95% 区间 | 逐一删月范围 | 锁定空间 1%／2.5% 命中 |",
        "|---|---:|---:|---:|---|",
    ])
    for site, cohort, split in keys:
        if split != "evaluation":
            continue
        r = intervals[site, cohort, split, choices[site]["arm"], arm_id(BASELINE), "joint_nll"]
        hits = [ranking[site, cohort, split, choices[site]["space_method"], budget] for budget in (0.01, 0.025)]
        hits_text = "，".join(f"{h['hits']}/{h['ranked_events']}" for h in hits)
        span = f"[{r['q025']:+.6f}, {r['q975']:+.6f}]" if r["q025"] is not None else "—"
        omits = f"[{r['leave_month_min']:+.6f}, {r['leave_month_max']:+.6f}]" if r["leave_month_min"] is not None else "—"
        lines.append(f"| {titles[cohort]} | {r['delta']:+.6f} | {span} | {omits} | {hits_text} |")
    lines.extend([
        "", "分块为 10,000 次自然月配对重抽。1208 仅四个评价月，区间描述历史样本。适用边界包括 6306 "
        "目录可见性代理、1208 的描述性矩形域和事后对账、归档目录首入库与日报真实到达时间待核。",
        "", "逐震标签分为 C 和 D，明确爆破标记照录。排序按密度，6306 累计真实体积至首个达标整格，"
        "1208 使用不超过预算的完整 125 m³ 体素。各来源保存原始精度和稳定索引顺序。"
        "全活动臂用路线 3 冻结精度，其他两臂用本路线原精度。极低密度并列的处理可能受数值表示影响。"
        "实际入选份额、每臂命中分母及缺口见逐震表和两份空间审计。",
        "",
        "## CPU 复现",
        "",
        "从本路线目录执行：",
        "",
        "~~~powershell",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_release_count_v5.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_release_space_6306_v5.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_release_space_1208_v5.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_release_statistical_v5.py",
        "~~~",
        "",
        "主比较接口为 locked_daily.csv。六臂全量在 joint_daily.csv，空间事件质量与预算在 event_scores.csv，"
        "日期交集与缺键在 pairing_audit.csv，选择与参数出处在 selection.json、锁定方案和分量审计 JSON。",
    ])
    (OUT / "统计对照报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    result_inputs = [OUT / "锁定方案.md", COUNT, OUT / "count_audit.json"]
    result_inputs += [path for site in ("6306", "1208") for path in (space_path(site), OUT / f"spatial_{site}_audit.json")]
    scripts = [ROOT / script for script in ("run_release_count_v5.py", "run_release_space_6306_v5.py",
                                           "run_release_space_1208_v5.py", "run_release_statistical_v5.py")]
    sources = [DAY_SOURCE, EVENT_SOURCE, MANIFEST, ASSISTED, EAST_DOMAIN, WEST_GRID, *RAW.values()]
    input_paths = [*result_inputs, *scripts, *sources]
    snapshots = {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in input_paths}
    manifest = read_json(MANIFEST)
    for path in (DAY_SOURCE, EVENT_SOURCE):
        assert digest(path) == manifest["output_sha256"][path.name]
    audit_paths = [OUT / "count_audit.json", *(OUT / f"spatial_{site}_audit.json" for site in ("6306", "1208"))]
    checked_dependencies = {}
    for path in audit_paths:
        audit = read_json(path)
        for name, sha in audit.get("source_sha256", {}).items():
            filename = ROOT.parent / name
            assert digest(filename) == sha, (path.name, name)
            checked_dependencies[name] = sha
        for name, sha in audit.get("output_sha256", {}).items():
            assert digest(OUT / name) == sha, (path.name, name)

    cohort = cohort_keys()
    validation_rows, val_events, val_support = normalize_scores("validation", cohort, catalog_events(cohort, "validation"))
    validation = summarized(validation_rows, val_support)
    choices = select_validation(validation)
    emit_csv("validation_summary.csv", validation)
    emit_json("selection.json", {
        "criterion": "mean full-cohort validation joint voxel Poisson NLL",
        "candidates_in_tie_order": [arm_id(arm) for arm in ARMS],
        "evaluation_scores_used_for_selection": False,
        "by_site": choices,
    })

    evaluation_rows, test_events, test_support = normalize_scores("evaluation", cohort, catalog_events(cohort, "evaluation"))
    all_rows = validation_rows + evaluation_rows
    all_events = val_events + test_events
    audit_table = val_support + test_support
    summary = validation + summarized(evaluation_rows, test_support)
    locked = [row for row in all_rows if row["arm"] == choices[row["site"]]["arm"]]
    budget_rows = summarize_budgets(all_events)
    paired = compare_daily(all_rows, choices)
    outputs = {
        "joint_daily.csv": all_rows, "locked_daily.csv": locked, "event_scores.csv": all_events,
        "joint_summary.csv": summary, "space_budgets.csv": budget_rows, "joint_paired.csv": paired,
        "pairing_audit.csv": audit_table,
    }
    for name, values in outputs.items():
        emit_csv(name, values)
    write_report(choices, summary, paired, budget_rows)
    assert snapshots == {p.relative_to(ROOT.parent).as_posix(): digest(p) for p in input_paths}
    emit_json("input_audit.json", dict(
        status="completed_and_verified", compute="cpu", source_sha256=snapshots,
        checked_component_dependencies=checked_dependencies,
        output_sha256={name: digest(OUT / name) for name in (*outputs, "统计对照报告.md", "selection.json", "validation_summary.csv")},
        matched_daily_rows=len(all_rows), locked_daily_rows=len(locked), event_arm_rows=len(all_events),
        month_bootstrap={"seed": SEED, "draws": DRAWS, "reinitialization": "per period"},
        independently_aligned_continuous_xyz=True, historical_replay=True,
    ))
    for site, row in choices.items():
        print(site, row["arm"], f"val_joint={row['validation_joint_nll']:.6f}")


if __name__ == "__main__":
    main()
