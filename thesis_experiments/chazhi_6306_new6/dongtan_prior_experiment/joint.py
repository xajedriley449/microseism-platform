"""Score the existing daily count and conditional-location outputs together."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


COUNT_MODELS = {
    "constant_rate",
    "recent_rate",
    "engineering_only",
    "history_above_only",
    "history_all",
    "combined_all",
    "combined_above_only",
    "combined_all_no_400m",
}


def distinguish_history_scope(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep like-named spatial models with different observed inputs distinct."""
    rows = rows.copy()
    if "scope" in rows:
        for scope, suffix in (
            ("100000_above_threshold_history", "__above_only"),
            ("100000_above_threshold_history_fixed", "__above_fixed"),
        ):
            mask = rows["scope"].eq(scope)
            rows.loc[mask, "model"] = rows.loc[mask, "model"] + suffix
    return rows


def _paired_daily_interval(difference: pd.Series, seed: int) -> tuple[float, float]:
    """Paired moving blocks preserve consecutive forecast errors."""
    difference = difference.sort_index()
    calendar = pd.date_range(difference.index[0], difference.index[-1], freq="D")
    values = difference.reindex(calendar).to_numpy()
    block_length = min(14, len(values))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(values) - block_length + 1,
                          size=(2000, int(np.ceil(len(values) / block_length))))
    indices = (starts[..., None] + np.arange(block_length)).reshape(2000, -1)[:, :len(values)]
    samples = values[indices]
    valid = np.isfinite(samples)
    totals = np.nansum(samples, axis=1)
    means = totals[valid.any(axis=1)] / valid.sum(axis=1)[valid.any(axis=1)]
    return tuple(float(q) for q in np.quantile(means, [0.025, 0.975]))


def score_joint(data, output_dir: Path, temporal: dict) -> dict:
    count = pd.read_csv(output_dir / "temporal_forecasts.csv", parse_dates=["day"])
    space = pd.read_csv(output_dir / "spatial_event_scores.csv", parse_dates=["day"],
                        dtype={"event_id": str})
    evaluation_start = pd.Timestamp(data.domain["splits"]["evaluation_start"])
    count = count[count["day"] >= evaluation_start]
    space = distinguish_history_scope(space[space["day"] >= evaluation_start])
    if count.duplicated(["threshold_j", "model", "day"]).any():
        raise ValueError("Temporal forecasts contain duplicate model/date keys.")
    if space.duplicated(["threshold_j", "model", "event_id"]).any():
        raise ValueError("Spatial scores contain duplicate model/event keys.")
    if (not np.isfinite(space["nll_location"]).all()
            or (space["nll_location"] < -1e-12).any()):
        raise ValueError("Location score must be finite negative log voxel mass.")

    rows = []
    groups = []
    comparisons = []
    dropped = {}
    for threshold in sorted(set(count["threshold_j"]) & set(space["threshold_j"])):
        count_at_threshold = count[(count["threshold_j"] == threshold)
                                   & count["model"].isin(COUNT_MODELS)]
        space_at_threshold = space[space["threshold_j"] == threshold]
        canonical = data.events[(data.events["day"] >= evaluation_start)
                                & (data.events["energy_j"] >= threshold)]
        canonical_ids = set(canonical["event_id"].astype(str))
        expected_days = canonical.set_index("event_id")["day"].to_dict()
        shared_ids = canonical_ids.copy()
        for _, model_scores in space_at_threshold.groupby("model"):
            observed_ids = set(model_scores["event_id"])
            if not observed_ids <= canonical_ids:
                raise ValueError("Spatial outputs include events outside the target definition.")
            if not model_scores["day"].eq(model_scores["event_id"].map(expected_days)).all():
                raise ValueError("Location scores do not match the canonical event timestamps.")
            shared_ids &= observed_ids
        dates_with_missing_marks = pd.Index(
            canonical.loc[~canonical["event_id"].isin(shared_ids), "day"].unique())
        dropped[int(threshold)] = [d.date().isoformat() for d in sorted(dates_with_missing_marks)]
        count_at_threshold = count_at_threshold[~count_at_threshold["day"].isin(dates_with_missing_marks)]
        common_dates = None
        for _, model_forecasts in count_at_threshold.groupby("model"):
            dates = pd.DatetimeIndex(model_forecasts["day"])
            common_dates = dates if common_dates is None else common_dates.intersection(dates)
        if common_dates is None or common_dates.empty:
            raise ValueError("Count and location forecasts have no common evaluation dates.")
        common_dates = common_dates.sort_values()
        canonical_counts = canonical.groupby("day").size().reindex(common_dates, fill_value=0)
        common_events = canonical[canonical["day"].isin(common_dates)]
        space_at_threshold = space_at_threshold[space_at_threshold["day"].isin(common_dates)]
        location = space_at_threshold.groupby(["model", "day"])["nll_location"].sum().unstack("model")
        location = location.reindex(common_dates, fill_value=0.0).fillna(0.0)

        reference_count = temporal["validation_nll_winners_across_arms"][str(threshold)]["model"]
        reference_space = "history_plus_historical"
        candidate_pairs = [(reference_count, location_model) for location_model in location]
        if reference_space in location:
            candidate_pairs.extend((count_model, reference_space)
                                   for count_model in sorted(set(count_at_threshold["model"]))
                                   if count_model != reference_count)
        else:
            raise ValueError("The joint score requires the frozen engineering plus history reference.")
        per_pair = {}
        for count_model, location_model in candidate_pairs:
            forecasts = count_at_threshold[count_at_threshold["model"] == count_model].set_index("day")
            if forecasts.empty:
                continue
            forecasts = forecasts.reindex(common_dates)
            if not forecasts["n_obs"].eq(canonical_counts).all():
                raise ValueError("Count labels disagree with the canonical event catalogue.")
            mu = forecasts["mu"].to_numpy()
            if not np.isfinite(mu).all() or (mu <= 0).any():
                raise ValueError("Expected event count must be positive and finite.")
            n = canonical_counts.to_numpy()
            count_loss = mu - n * np.log(mu) + gammaln(n + 1)
            location_loss = location[location_model].to_numpy()
            joint = pd.Series(count_loss + location_loss, index=common_dates)
            per_pair[(count_model, location_model)] = joint
            daily = pd.DataFrame({
                "day": common_dates,
                "threshold_j": int(threshold),
                "count_model": count_model,
                "spatial_model": location_model,
                "n_obs": n,
                "mu": mu,
                "count_nll": count_loss,
                "mark_nll_sum": location_loss,
                "joint_nll": joint.to_numpy(),
            })
            rows.append(daily)
            groups.append({
                "threshold_j": int(threshold),
                "count_model": count_model,
                "spatial_model": location_model,
                "days": len(daily),
                "events": len(common_events),
                "count_nll_per_day": float(count_loss.mean()),
                "mark_nll_per_event": float(location_loss.sum() / len(common_events)),
                "joint_nll_per_day": float(joint.mean()),
            })
        if reference_space:
            anchor = (reference_count, reference_space)
            for pair, joint in per_pair.items():
                if pair == anchor:
                    continue
                held_constant = "count" if pair[0] == anchor[0] else "space"
                difference = joint - per_pair[anchor]
                comparisons.append({
                    "threshold_j": int(threshold),
                    "candidate": list(pair),
                    "reference": list(anchor),
                    "held_constant": held_constant,
                    "delta_nll_per_day": float(difference.mean()),
                    "paired_14day_95_interval": _paired_daily_interval(difference, seed=6306),
                })

    if not rows:
        raise ValueError("No shared threshold was available for the joint score.")
    pd.concat(rows, ignore_index=True).to_csv(output_dir / "joint_daily_scores.csv", index=False)
    return {
        "definition": "Poisson count NLL plus negative log mass of all observed voxel marks on each date",
        "location_probability": "Native cell probability mass; each day's location model has unit mass",
        "selection": "Joint scores are diagnostic. The count and spatial selections are already frozen on 2022.",
        "days_dropped_due_to_incomplete_marks": dropped,
        "models": groups,
        "comparisons": comparisons,
    }
