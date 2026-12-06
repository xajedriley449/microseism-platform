"""External-time test of section updates under a common XY marginal."""

from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "dongtan_validation_optimization_20261205/independent"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ARCHIVE))
import replay_archive as prior


PRIMARY = (
    ("section_update", "network_base"),
    ("kde_xy_section_z", "kde59"),
    ("kde_xy_half_z", "kde59"),
)
MONTH_COL = "month"
CLUSTER_ORIGIN = pd.Timestamp("2024-04-21")


def exact_grid_history(kept, axes):
    result = kept.copy()
    for name, bounds in zip(("z_m", "local_y_m", "local_x_m"), axes):
        result = result.loc[result[name].ge(bounds[0]) & result[name].lt(bounds[-1])]
    return result


def panel_fields(base, kde, strength):
    _, xz, yz = prior.marginal_residual(base, kde)
    section = prior.mass_change(base, (xz + yz) / 2, strength, "xz_yz_given_xy")
    kde_xy = kde.sum(axis=0)
    swapped = kde_xy[None] * section / section.sum(axis=0)[None]
    half = (kde + swapped) * 0.5
    np.testing.assert_allclose(section.sum(axis=0), base.sum(axis=0), rtol=0, atol=2e-15)
    for field in (swapped, half):
        np.testing.assert_allclose(field.sum(axis=0), kde_xy, rtol=0, atol=2e-15)
    fields = {
        "kde59": kde,
        "network_base": base,
        "section_update": section,
        "kde_xy_section_z": swapped,
        "kde_xy_half_z": half,
    }
    assert all(np.isfinite(p).all() and abs(p.sum() - 1) < 1e-8 for p in fields.values())
    return fields


def vertical_tolerance_mass(p, depth, coords, edges, width=25):
    """Conditional probability within a physical depth segment clipped to the grid."""
    z_width = np.diff(edges[0])
    hi = np.minimum(edges[0][None, 1:], depth[:, None] + width)
    lo = np.maximum(edges[0][None, :-1], depth[:, None] - width)
    segment_fraction = np.maximum(0, hi - lo) / z_width
    columns = p[:, coords[1], coords[2]].T
    return (columns * segment_fraction).sum(axis=1) / columns.sum(axis=1)


def block_summary(frame, block_keys, sample_seed=63061207):
    blocks = frame.groupby(block_keys, observed=True)["delta"].agg(["sum", "size"])
    if len(blocks) < 2:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(sample_seed)
    chosen = rng.integers(len(blocks), size=(12000, len(blocks)))
    sums = blocks["sum"].to_numpy()
    counts = blocks["size"].to_numpy()
    boot = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    leave_one = (sums.sum() - sums) / (counts.sum() - counts)
    return *np.quantile(boot, [0.025, 0.975]), leave_one.min(), leave_one.max()


def summarize(scores, out):
    rows = []
    paired_rows = []
    y = scores["day"].dt.year
    h = scores["history_cd"]
    strata = {
        "all": np.repeat(True, len(scores)),
        "2025": y.eq(2025),
        "2025_first_half": y.eq(2025) & scores["day"].dt.month.le(6),
        "2025_second_half": y.eq(2025) & scores["day"].dt.month.ge(7),
        "D_only": scores["energy_j"].ge(100000),
        "C_only": scores["energy_j"].lt(100000),
        "prior_0_to_4": h.lt(5),
        "prior_5_or_more": h.ge(5),
    }
    scores = scores.assign(month=scores["day"].dt.to_period("M"), block14=(scores["day"] - CLUSTER_ORIGIN).dt.days // 14)
    for scope, mask in strata.items():
        groups = {
            key: group.set_index("event_id").sort_index()
            for key, group in scores.loc[mask].groupby("method")
        }
        for key, group in groups.items():
            rows.append({"stratum":scope, "method":key, "n":len(group), "days":group["day"].nunique(),
                         **group[["xyz_nll", "xy_nll", "z_given_xy_nll", "mass_25m_given_xy"]].mean(),
                         "hit1":group["hit1"].sum(), "hit5":group["hit5"].sum()})
        for a, b in PRIMARY:
            candidate, reference = groups[a], groups[b]
            assert candidate.index.equals(reference.index)
            np.testing.assert_allclose(candidate["xy_nll"], reference["xy_nll"], rtol=0, atol=1e-10)
            dif = candidate[["day", "month", "block14"]].copy()
            dif["delta"] = candidate["z_given_xy_nll"] - reference["z_given_xy_nll"]
            np.testing.assert_allclose(dif["delta"], candidate["xyz_nll"] - reference["xyz_nll"],
                                       rtol=0, atol=1e-10)
            month_lo, month_hi, month_loo_min, month_loo_max = block_summary(dif, MONTH_COL)
            block_lo, block_hi, block_loo_min, block_loo_max = block_summary(dif, "block14")
            paired_rows.append({
                "stratum":scope, "candidate":a, "reference":b, "n":len(dif),
                "n_months":dif[MONTH_COL].nunique(), "n_14day_blocks":dif["block14"].nunique(),
                "delta_cond_nll":dif["delta"].mean(), "n_event_gain":dif["delta"].lt(-1e-10).sum(),
                "n_event_loss":dif["delta"].gt(1e-10).sum(),
                "delta_event_day_balanced":dif.groupby("day")["delta"].mean().mean(),
                "delta_hit1":candidate["hit1"].sum()-reference["hit1"].sum(),
                "delta_hit5":candidate["hit5"].sum()-reference["hit5"].sum(),
                "delta_mass_25m":(candidate["mass_25m_given_xy"]-reference["mass_25m_given_xy"]).mean(),
                "month_ci_lo":month_lo, "month_ci_hi":month_hi, "block_ci_lo":block_lo, "block_ci_hi":block_hi,
                "month_loo_min":month_loo_min, "month_loo_max":month_loo_max,
                "block_loo_min":block_loo_min, "block_loo_max":block_loo_max,
            })
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_rows).to_csv(out / "paired.csv", index=False, encoding="utf-8-sig")


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    later, kept, reports, engineering = prior.sources()
    prior.coverage_later(later, reports, engineering).to_csv(out / "archive_coverage.csv", index=False)
    targets = later.loc[later["in_study_domain"] & later["energy_j"].ge(10_000)].copy()
    report_dates = set(reports["date"])
    chainage_dates = set(engineering.loc[engineering["chainage_valid"].eq(1), "source_day"])
    asof = targets["day"] - pd.Timedelta(days=2)
    assert not asof.isin(report_dates).any() and not asof.isin(chainage_dates).any()
    assert len(targets) == 60 and targets["day"].nunique() == 44
    assert targets["energy_j"].ge(100000).sum() == 7
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    context, setup = prior.ablation.encoder.make_context()
    bridge = prior.ablation.cases_with_extension(context)
    axes = prior.extend_context(context, later.loc[later["energy_j"].ge(100)], setup)
    d_z, d_y, d_x = map(np.diff, axes)
    volume = d_z[:, None, None] * d_y[None, :, None] * d_x[None, None, :]
    kept = exact_grid_history(kept, axes)
    frozen_protocol = prior.CHECKPOINTS / "protocol.json"
    strength = prior._read_json(prior.CORRECTION_WEIGHTS)["xz_yz_given_xy"]
    assert strength == 0.5
    source_hashes = {str(path):prior.STRICT.sha(path) for path in (
        prior.CATALOGUE, prior.DOMAIN, prior.PROJECT_TRANSFORM, prior.REPORTS, prior.DAILY_MINING,
        prior.OLD, prior.EXTENSION, prior.CORRECTION_WEIGHTS, frozen_protocol,
        *[prior.CHECKPOINTS / "checkpoints" / f"no_mining_seed{seed}.pt" for seed in prior.STRICT.SEEDS])}
    protocol = {
        "parameters": {"section_update_strength":strength, "kde_section_blend":0.5,
                       "recent_history_window":"D-60 through D-2 (59 calendar dates)",
                       "recent_kde_spatial_bandwidth_m": [15,45,45]},
        "study_period": [str(targets["day"].min().date()), str(targets["day"].max().date())],
        "design": "Frozen no-mining checkpoint, exactly matched C+D events and physical XYZ. "
                  "No use of target or outcomes to choose weights. "
                  "One direct conditional replacement and its fixed equal-mixture counterpart. "
                  "Test sample was used previously in a different C+D/weak-energy history comparison.",
        "primary_contrasts": PRIMARY,
        "max_verified_daily_report_date": str(max(report_dates).date()),
        "max_verified_chainage_date": str(max(chainage_dates).date()),
        "eligible_targets_with_d2_report_or_chainage": 0,
        "scope": "Later condition-on-event location only, no implied monitor-valid zero days. "
                 "No front replay because no contemporaneous D-2 logs. "
                 "C+D primary; 2025 and year halves, energy and history-support groups are descriptive sensitivity. "
                 "Month and anchored 14-day block intervals are nominal descriptive pairs, unadjusted.",
        "source_sha256":source_hashes,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    params = prior.STRICT.static(context, device)
    models = prior.ablation.load_models(prior.CHECKPOINTS, "no_mining", device, prior.STRICT.sha(frozen_protocol))
    date_index = {str(dd):di for di, dd in enumerate(context["xy"].days)}
    archived_extension = pd.read_csv(prior.CHECKPOINTS / "event_scores.csv").query("model == 'no_mining'").set_index("event_id")
    archived_later = pd.read_csv(ARCHIVE / "results/event_scores.csv").set_index(["event_id", "model"])
    device_volume = torch.from_numpy(volume).to(device)
    rows = []
    checked_extension = 0
    with torch.inference_mode():
        for (phase, day), events in sorted(bridge.items()):
            if phase != "extension":
                continue
            prob = prior.ablation.encoder.predict_mass(models, context, date_index[day], params, device)
            for event, score in zip(events, prior.STRICT.score(prob, events, device_volume), strict=True):
                expected = archived_extension.loc[event[0][1]]
                np.testing.assert_allclose(score[0], expected["nll"], rtol=0, atol=1e-10)
                np.testing.assert_array_equal(score[1:], [expected["hit_1pct"], expected["hit_5pct"]])
                checked_extension += 1
        for day, events in targets.groupby("day"):
            date = str(day.date())
            cutoff = day - pd.Timedelta(days=2)
            assert str(context["xy"].days[prior.STRICT.input_days(date_index[date])[1]]) == str(cutoff.date())
            base = prior.ablation.encoder.predict_mass(models, context, date_index[date], params, device).cpu().numpy()
            base = np.maximum(base.astype(np.float64), prior.FLOOR)
            base /= base.sum()
            kde, history_size = prior.memory(kept, day, axes, volume, {}, (10000, np.inf))
            coords = tuple(events[["iz", "iy", "ix"]].to_numpy(int).T)
            core = events[["day", "event_id", "energy_j", "z_m"]]
            for label, field in panel_fields(base, kde, strength if history_size else 0.0).items():
                score = prior.projections(field, volume, coords, axes, hits=True)
                if label in ("network_base", "section_update"):
                    reference = archived_later.xs("no_mining" if label == "network_base" else "no_mining_plus_vertical_only", level=1)
                    expected = reference.reindex(core["event_id"])
                    for metric, values in score.items():
                        np.testing.assert_allclose(values, expected[metric], rtol=0, atol=1e-10)
                rows.append(core.assign(method=label, cutoff=cutoff, history_cd=history_size,
                                        mass_25m_given_xy=vertical_tolerance_mass(field, core["z_m"].to_numpy(), coords, axes),
                                        **score))
            print(date, len(events), history_size, flush=True)
    result = pd.concat(rows, ignore_index=True)
    assert len(result) == 300 and checked_extension == 10
    assert not result.duplicated(["event_id", "method"]).any()
    result.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    summarize(result, out)
    checks = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    checks["bridge_reproduced_10"] = checked_extension
    checks["external_archived_score_rows_reproduced"] = 120
    (out / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out.resolve())
