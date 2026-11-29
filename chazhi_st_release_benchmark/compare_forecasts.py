"""Compare completed forecasts on the common 5 m historical replay cohorts."""

import argparse
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CODE = HERE.parent
STATISTICAL = CODE / "chazhi_spatiotemporal_exploration/results/statistical_forecast_v4/joint_daily.csv"
MARKED = CODE / "chazhi_st_event_process/results/v3_marked_process"
REFERENCE_1208 = HERE / "reference_1208/ensemble_daily.csv"
REFERENCE_6306 = HERE / "t_6306/joint_daily.csv"
METRICS = ("joint_nll", "count_nll", "spatial_mass_nll")


def forecast(path, filters, fields):
    """Read distinct daily outcomes and the three comparable Poisson score terms."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            if any(row[key] != value for key, value in filters.items()):
                continue
            day = row["date"]
            if day in rows:
                raise ValueError(f"Duplicate date {day} in {path}")
            count, *scores = (float(row[field]) for field in fields)
            if not np.isfinite([count, *scores]).all() or count < 0 or count != int(count):
                raise ValueError(f"Invalid score or observed count on {day} in {path}")
            rows[day] = (int(count), *scores)
    if not rows:
        raise ValueError(f"No rows for {filters} in {path}")
    return rows


def event_keys(path, days, **filters):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        keys = [(row["date"], row["event_id"], *(int(row[axis]) for axis in ("ix", "iy", "iz")))
                for row in csv.DictReader(stream) if row["split"] == "evaluation" and row["date"] in days
                and all(row[field] == value for field, value in filters.items())]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate event keys in {path}")
    return set(keys)


def verify_events(site, days, expected_count):
    if site == "1208":
        source = REFERENCE_1208.parent / "event_masses.csv"
        reference = event_keys(source, days, spatial_arm="XYZ_MS")
        statistical_method = "recent_shift"
    else:
        source = REFERENCE_6306.parent / "event_scores.csv"
        reference = event_keys(source, days, method="T_D2_refit", seed="mean_p", budget="0.01")
        statistical_method = "mix_fs"
    candidates = [event_keys(STATISTICAL.parent / f"spatial_{site}_events.csv", days,
                             method=statistical_method, budget="0.01")]
    for method in ("all_dynamic", "energy_kernel"):
        candidates.append(event_keys(MARKED / site / "event_scores.csv", days, method=method))
    if len(reference) != expected_count or any(candidate != reference for candidate in candidates):
        raise ValueError(f"C+D event IDs or voxel coordinates differ across forecasts for {site}")


def compare(site, candidate_name, candidate, reference_name, reference):
    cohort = sorted(reference)
    if not reference.keys() <= candidate.keys():
        raise ValueError(f"{candidate_name} does not cover every {reference_name} date")
    if len(cohort) != {"6306": 254, "1208": 120}[site]:
        raise ValueError(f"Unexpected reference cohort size for {site}: {len(cohort)}")
    left = np.array([candidate[day] for day in cohort])
    right = np.array([reference[day] for day in cohort])
    if not np.array_equal(left[:, 0], right[:, 0]):
        raise ValueError(f"Observed counts differ for {site} {candidate_name} and {reference_name}")
    if not np.allclose(left[:, 1] - left[:, 2] - left[:, 3], right[:, 1] - right[:, 2] - right[:, 3]):
        raise ValueError(f"Voxel factorial corrections differ for {site} {candidate_name} and {reference_name}")

    delta = left[:, 1:] - right[:, 1:]
    _, month = np.unique([day[:7] for day in cohort], return_inverse=True)
    days_by_month = np.bincount(month)
    sums = np.stack([np.bincount(month, weights=metric) for metric in delta.T], axis=1)
    draws = np.random.default_rng(42).integers(0, len(days_by_month), (10000, len(days_by_month)))
    samples = sums[draws].sum(axis=1) / days_by_month[draws].sum(axis=1)[:, None]
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    for i, name in enumerate(METRICS):
        yield {
            "site": site,
            "candidate": candidate_name,
            "reference": reference_name,
            "n_days": len(cohort),
            "n_events": int(left[:, 0].sum()),
            "month_blocks": len(days_by_month),
            "metric": name,
            "candidate_mean": float(left[:, i + 1].mean()),
            "reference_mean": float(right[:, i + 1].mean()),
            "candidate_minus_reference": float(delta[:, i].mean()),
            "q025": float(intervals[0, i]),
            "q975": float(intervals[1, i]),
        }


def run(site):
    candidates = {
        "statistical_selected": forecast(STATISTICAL, {"site": site, "split": "evaluation", "arm": "selected_dynamic"},
                                         ("n_cd", *METRICS)),
    }
    for method in ("all_dynamic", "energy_kernel"):
        candidates[method] = forecast(MARKED / site / "daily_scores.csv", {"split": "evaluation", "method": method},
                                      ("n_cd", "joint_nll", "count_nll", "spatial_nll_sum"))
    if site == "1208":
        methods = ("XYZ_MS_HM_ensemble", "KDE_AB_40_5_HM_ensemble")
        refs = {method: forecast(REFERENCE_1208, {"split": "evaluation", "method": method},
                                 ("n_cd", "joint_voxel_poisson_nll", "count_poisson_nll", "spatial_mass_nll"))
                for method in methods}
    else:
        refs = {method: forecast(REFERENCE_6306, {"count_method": "hm_d2_refit", "count_seed": "mean_mu",
                                                  "spatial_method": method, "spatial_seed": "mean_p"},
                                 ("observed_cd", *METRICS))
                for method in ("T_D2_refit", "T_Dminus2_all", "face_mix")}

    reference = next(iter(refs.values()))
    verify_events(site, reference.keys(), sum(row[0] for row in reference.values()))
    return [row for candidate_name, candidate in candidates.items() for ref_name, ref in refs.items()
            for row in compare(site, candidate_name, candidate, ref_name, ref)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("6306", "1208"), required=True)
    args = parser.parse_args()
    results = run(args.site)
    output = HERE / f"paired_forecasts_{args.site}.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(output)
