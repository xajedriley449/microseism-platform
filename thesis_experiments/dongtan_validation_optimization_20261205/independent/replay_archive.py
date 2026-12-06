"""History-only frozen 6306 replay on the later 6306 catalogue export."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT / "chazhi_6306_new6"
ABLATION = ROOT / "dongtan_environment_extension_20261205/ablation"
CORRECTION = ROOT / "dongtan_deep_experiments_20261205/cross_view"
sys.path[:0] = [str(ABLATION), str(PROJECT / "dongtan_prior_experiment"), str(CORRECTION)]
import run_ablation as ablation
from temporal_extension import _read_json, read_new_catalogue
from run_causal_fusion import FLOOR, marginal_residual, mass_change, memory, projections
from paired_effects import paired_interval


STRICT = ablation.strict
THRESHOLD = ablation.threshold
CATALOGUE = ROOT / "all_data/东滩/6306工作面2022-02-10至2026-12-04(1).xls"
DOMAIN = PROJECT / "config/domain.json"
PROJECT_TRANSFORM = PROJECT / "data/source/project.json"
REPORTS = ROOT / "chazhi_st_mining_pressure/daily_reports.csv"
DAILY_MINING = PROJECT / "data/reference/production_daily.csv"
EXTENSION = PROJECT / "results/6306_frozen_temporal_extension_v1/extension_events_local.csv"
OLD = PROJECT / "data/source/events_local.csv"
CHECKPOINTS = ABLATION / "results"
CORRECTION_WEIGHTS = CORRECTION / "results/frozen_weights.json"
BEGIN = pd.Timestamp("2024-04-21")
OUTCOMES = ("all_later", "2024_after_reporting", "2025", "prior_cd_0_to_4", "prior_cd_ge_5")


def sources():
    old, ext = pd.read_csv(OLD), pd.read_csv(EXTENSION)
    old["day"] = pd.to_datetime(old["timestamp"].str[:10])
    ext["day"] = pd.to_datetime(ext["day"])
    new = read_new_catalogue(CATALOGUE, _read_json(DOMAIN), _read_json(PROJECT_TRANSFORM)["transform"])
    current = new.loc[new["day"].ge(BEGIN)].sort_values(["timestamp", "source_row"]).copy()
    assert len(current) == 8094 and current["event_id"].is_unique
    pd.testing.assert_series_equal(current["day"], current["timestamp"].dt.tz_localize(None).dt.normalize(), check_names=False)
    audit_extension = new.loc[new["day"].between(pd.Timestamp("2024-01-19"), BEGIN - pd.Timedelta(days=1))]
    assert set(audit_extension["event_id"]) == set(ext["event_id"])
    assert ext["day"].max() < BEGIN
    combined = pd.concat([old, ext, current], ignore_index=True)
    assert combined["event_id"].is_unique
    kept = combined.loc[combined["in_study_domain"] & combined["energy_j"].ge(100)].copy()
    reports = pd.read_csv(REPORTS, parse_dates=["date"])
    engineering = pd.read_csv(DAILY_MINING, parse_dates=["source_day"])
    return current, kept, reports, engineering


def coverage_later(current, reports, engineering):
    timeline = pd.DataFrame(index=pd.date_range(BEGIN, current["day"].max(), name="day"))
    current = current.assign(cd=current["energy_j"].ge(10_000), d=current["energy_j"].ge(100_000))
    counts_by_day = current.groupby("day").agg(n_rows=("event_id", "size"), c_plus_d=("cd", "sum"), d=("d", "sum"))
    within = current.loc[current["in_study_domain"]].groupby("day").agg(
        domain_rows=("event_id", "size"), domain_c_plus_d=("cd", "sum"), domain_d=("d", "sum"))
    joined = timeline.join(counts_by_day).join(within).fillna(0).astype(int)
    for col in ("n_rows", "domain_rows"):
        joined[f"listed_any_{col}"] = joined[col].gt(0).astype(int)
    joined["calendar_days"] = 1
    day_report = set(reports["date"])
    day_engineering = set(engineering.loc[engineering["chainage_valid"].eq(1), "source_day"])
    asof = joined.index - pd.Timedelta(days=2)
    joined["concurrent_report_available"] = joined.index.isin(day_report).astype(int)
    joined["asof_d2_report_available"] = asof.isin(day_report).astype(int)
    joined["asof_d2_chainage_available"] = asof.isin(day_engineering).astype(int)
    return joined.resample("MS").sum().reset_index()


def extend_context(context, later, setup):
    all_days = pd.date_range(BEGIN, later["day"].max())
    index = {day: i for i, day in enumerate(all_days)}
    existing = context["xy"].days
    assert pd.Timestamp(str(existing[-1])) == BEGIN - pd.Timedelta(days=1)
    grid = context["geo"]
    frame_dimensions = {"xy": (1, 2), "xz": (0, 2), "yz": (0, 1)}
    spatial_axes = (grid.z_edges, grid.y_edges, grid.x_edges)
    during = later.loc[later["in_study_domain"] & later["energy_j"].ge(100)]
    for view, dims in frame_dimensions.items():
        native = context["frames"][view]
        counts = np.zeros((len(all_days), 2, *native.shape[-2:]), dtype=np.int16)
        for row in during.itertuples(index=False):
            point = (row.z_m, row.local_y_m, row.local_x_m)
            voxel = THRESHOLD.cell_indices(point, spatial_axes)
            assert voxel == (row.iz, row.iy, row.ix)
            counts[index[row.day], int(row.energy_band >= 2), *(voxel[k] for k in dims)] += 1
        assert counts.sum(dtype=np.int64) == len(during)
        params = setup["normalization"][view]
        transformed = np.log1p(counts.astype(np.float32))
        transformed -= np.asarray(params["mean"], np.float32)[None, :, None, None]
        transformed /= np.asarray(params["std"], np.float32)[None, :, None, None]
        context["frames"][view] = np.concatenate((native, transformed.astype(np.float16)))
    context["xy"].days = np.concatenate((existing, all_days.strftime("%Y-%m-%d").to_numpy()))
    ext_summaries = np.zeros((len(all_days), context["summaries"].shape[1]), dtype=context["summaries"].dtype)
    context["summaries"] = np.concatenate((context["summaries"], ext_summaries))
    return spatial_axes


def history_daily(kept):
    daily = defaultdict(list)
    for event in kept.itertuples(index=False):
        kind = "AB" if event.energy_j < 10_000 else "CD"
        daily[np.datetime64(event.day, "D"), kind].append((event.z_m, event.local_y_m, event.local_x_m))
    return daily


def day_models(base, day, kept, axes, volume, weights):
    high, n_high = memory(kept, day, axes, volume, {}, (10_000, np.inf))
    low, n_low = memory(kept, day, axes, volume, {}, (100, 10_000))
    single = sum(marginal_residual(base, high)) / 3
    # The archived all-views weights are fixed. A recent-rate gate requires verified day exposure.
    corrected = mass_change(base, single, weights["all_views"] if n_high else 0.0, "all_views")
    mixture = 0.6 * high + 0.4 * low if n_low else high
    multi = sum(marginal_residual(base, mixture)) / 3
    multienergy = mass_change(base, multi, weights["all_views_multienergy"] if n_high or n_low else 0.0, "all_views")
    low_weight = 0.5 * 3 / (n_high + 3)
    gentle = (1 - low_weight) * corrected + low_weight * multienergy
    _, xz, yz = marginal_residual(base, high)
    vertical = mass_change(base, (xz + yz) / 2, weights["xz_yz_given_xy"] if n_high else 0.0, "xz_yz_given_xy")
    np.testing.assert_allclose(vertical.sum(axis=0), base.sum(axis=0), rtol=0, atol=1e-12)
    return {"no_mining": base, "no_mining_plus_CD": corrected, "no_mining_plus_multienergy": multienergy,
            "no_mining_plus_vertical_only": vertical, "no_mining_plus_gentle_mixture": gentle}, n_high, n_low


def summarize(scores):
    outputs, comparison = [], []
    reference = "no_mining"
    for scope in OUTCOMES:
        chosen = {
            "all_later": pd.Series(True, index=scores.index),
            "2024_after_reporting": scores["day"].dt.year.eq(2024),
            "2025": scores["day"].dt.year.eq(2025),
            "prior_cd_0_to_4": scores["history_cd"].le(4),
            "prior_cd_ge_5": scores["history_cd"].ge(5),
        }[scope]
        for kind in ("C+D", "D"):
            events = scores.loc[chosen & (scores["energy_j"].ge(100_000) if kind == "D" else True)]
            if events.empty:
                continue
            baseline = events.loc[events["model"].eq(reference)].set_index("event_id").sort_index()
            high = events.loc[events["model"].eq("no_mining_plus_CD")].set_index("event_id").sort_index()
            for model, subset in events.groupby("model"):
                subset = subset.set_index("event_id").sort_index()
                assert subset.index.equals(baseline.index)
                row = {"scope": scope, "energy_group": kind, "model": model,
                       "events":len(subset), "event_days":subset["day"].nunique()}
                outputs.append({**row, **{field:subset[field].mean() for field in (
                    "xyz_nll", "xy_nll", "z_given_xy_nll", "xz_nll", "yz_nll")},
                    "hit_1pct":int(subset["hit1"].sum()), "hit_5pct":int(subset["hit5"].sum())})
                if model == reference:
                    continue
                for name, before in ((reference, baseline), ("no_mining_plus_CD", high)):
                    if name == model:
                        continue
                    delta = subset["xyz_nll"] - before["xyz_nll"]
                    low, high_limit = paired_interval(subset["day"], delta)
                    comparison.append({**row, "reference":name, "delta_nll":delta.mean(),
                                       "ci_low":low, "ci_high":high_limit})
    return pd.DataFrame(outputs), pd.DataFrame(comparison)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    later, kept, reports, engineering = sources()
    coverage_later(later, reports, engineering).to_csv(out / "archive_coverage.csv", index=False, encoding="utf-8-sig")
    later = later.loc[later["energy_j"].ge(100)].copy()
    target = later.loc[later["in_study_domain"] & later["energy_j"].ge(10_000)].copy()
    assert len(target) == 60 and int(target["energy_j"].ge(100_000).sum()) == 7
    coordinates_path = ROOT / "dongtan_followup_20261204/late_6306/results/matched_events.csv"
    if not coordinates_path.exists():
        coordinates_path = ROOT / "dongtan_followup_20261204/late_6306/results/event_geometry_audit.csv"
    audit_events = pd.read_csv(coordinates_path)
    timestamp_name = "timestamp"
    raw_high_time = target.loc[target["energy_j"].ge(100_000), "timestamp"].dt.tz_localize(None)
    assert set(raw_high_time) == set(pd.to_datetime(audit_events[timestamp_name]))
    protocol_path = CHECKPOINTS / "protocol.json"
    weights = _read_json(CORRECTION_WEIGHTS)
    assert all(weights[name] == 0.5 for name in ("all_views", "all_views_multienergy", "xz_yz_given_xy"))
    protocol = {"frozen_thresholds_j": [100, 10_000, 100_000], "dataset_start": str(BEGIN.date()),
                "policy": "Only actual recorded in-domain threshold events enter scoring. No target date exposure is assumed. No daily counterfactual rate or future chainage input.",
                "arms": {"no_mining": "archived three-seed model with all mining features removed",
                          "no_mining_plus_CD": "archived equal-view correction, weight 0.5, D-60 to D-2 C+D memory",
                          "no_mining_plus_multienergy": "archived equal-view correction, weight 0.5, fixed 0.6 high and 0.4 low memory blend",
                          "no_mining_plus_vertical_only": "archived paired section correction, weight 0.5 and fixed XY",
                          "no_mining_plus_gentle_mixture": "probability blend of C+D-only and multienergy fields, weight 0.5×3/(3+n_C+D) for multienergy",
                          "KDE": "frozen 2022 selected KDE with D-10 to D-2 history"},
                "phase": "Historical cutoff 2024-04-20; 2025 calendar cohort and 0-4 versus 5+ previous C+D records are analytic strata.",
                "max_verified_daily_workbook_date": str(reports["date"].max().date()),
                "max_verified_daily_chainage_date": str(engineering.loc[engineering["chainage_valid"].eq(1), "source_day"].max().date()),
                "source_sha256": {str(path): STRICT.sha(path) for path in (
                    CATALOGUE, DOMAIN, PROJECT_TRANSFORM, REPORTS, DAILY_MINING, OLD, EXTENSION,
                    CORRECTION_WEIGHTS, protocol_path, coordinates_path,
                    *[CHECKPOINTS / "checkpoints" / f"no_mining_seed{seed}.pt" for seed in STRICT.SEEDS])},
                "source_target_CplusD_inside_domain": len(target), "source_target_D_inside_domain": 7}
    STRICT.atomic_json(out / "protocol.json", protocol)
    target.drop(columns="source_sha256").to_csv(out / "matched_targets.csv", index=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, setup = ablation.encoder.make_context()
    bridge_cases = ablation.cases_with_extension(context)
    axes = extend_context(context, later, setup)
    d_z, d_y, d_x = map(np.diff, axes)
    volume = d_z[:, None, None] * d_y[None, :, None] * d_x[None, None, :]
    values = STRICT.static(context, device)
    models = ablation.load_models(CHECKPOINTS, "no_mining", device, STRICT.sha(protocol_path))
    day_ids = {str(day): i for i, day in enumerate(context["xy"].days)}
    archived = pd.read_csv(CHECKPOINTS / "event_scores.csv").query("model == 'no_mining'").set_index("event_id")
    rows, bridge = [], []
    with torch.inference_mode():
        for (split, date), cases in sorted(bridge_cases.items()):
            # Verify the exact inference path through every target of the archived extension.
            if split != "extension":
                continue
            probability = ablation.encoder.predict_mass(models, context, day_ids[date], values, device)
            xyz = STRICT.score(probability, cases, torch.from_numpy(volume).to(device))
            for event, nll_hits in zip(cases, xyz, strict=True):
                event_id = event[0][1]
                expected = archived.loc[event_id]
                assert str(expected["date"]) == date
                np.testing.assert_allclose(nll_hits[0], expected["nll"], rtol=0, atol=1e-10)
                np.testing.assert_array_equal(nll_hits[1:], [expected["hit_1pct"], expected["hit_5pct"]])
                bridge.append({"date": date, "event_id": event_id, "nll": nll_hits[0],
                               "abs_reference_error":abs(nll_hits[0] - expected["nll"])})
        daily = history_daily(kept)
        frozen_kde = [item for item in STRICT.read_csv(THRESHOLD.OUT / "kde_validation.csv") if item["selected"] == "True"]
        assert len(frozen_kde) == 1
        item = frozen_kde[0]
        choice = ablation.extension.Candidate(item["source"], int(item["horizontal_m"]), int(item["vertical_m"]))
        for day, events in target.groupby("day"):
            date = str(day.date())
            effective = day - pd.Timedelta(days=2)
            assert str(context["xy"].days[STRICT.input_days(day_ids[date])[1]]) == str(effective.date())
            probability = ablation.encoder.predict_mass(models, context, day_ids[date], values, device).cpu().numpy()
            base = np.maximum(probability.astype(np.float64), FLOOR)
            base /= base.sum()
            fields, n_high, n_low = day_models(base, day, kept, axes, volume, weights)
            fields["KDE"] = STRICT.dense_mass(STRICT.kde_terms(date, daily, axes, choice), volume)
            assert n_high == int((kept["day"].between(day-pd.Timedelta(days=60), effective) &
                                  kept["energy_j"].ge(10_000)).sum())
            coords = tuple(events[["iz", "iy", "ix"]].to_numpy(dtype=int).T)
            target_core = events[["event_id", "source_row", "timestamp", "day", "energy_j"]]
            for name, p in fields.items():
                assert abs(p.sum()-1.0) < 1e-6 and np.isfinite(p).all()
                result = projections(p, volume, coords, axes, hits=True)
                rows.append(target_core.assign(model=name, asof_day=effective, history_cd=n_high, history_ab=n_low, **result))
            print(date, len(events), n_high, flush=True)
    result = pd.concat(rows, ignore_index=True)
    assert len(bridge) == 10 and len(result) == 60 * 6
    assert not result.duplicated(["event_id", "model"]).any()
    np.testing.assert_array_equal(result["asof_day"], result["day"] - pd.Timedelta(days=2))
    summary, pair = summarize(result)
    pd.DataFrame(bridge).to_csv(out / "archived_extension_bridge.csv", index=False)
    result.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pair.to_csv(out / "matched_pairs.csv", index=False, encoding="utf-8-sig")
    STRICT.atomic_json(out / "verification.json", {
        "bridge_events": len(bridge), "verified_later_event_pairs": len(target),
        "fixed_D2_cutoff_rows": len(result), "n_domain_D_in_official_2025_event_archive": len(raw_high_time),
        "counts_no_refits": True,
        "sha256": {str(path.name): STRICT.sha(path) for path in out.iterdir() if path.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out.resolve())
