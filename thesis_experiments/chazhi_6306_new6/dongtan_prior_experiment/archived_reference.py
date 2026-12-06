"""Compare with the saved original 6306 model on identical event keys."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


PAPER_PRIOR_WEIGHTS = (0.0, 0.025, 0.05, 0.1, 0.25, 0.5)


def compare_archived_reference(data, output: Path) -> dict:
    archive = data.root / "chazhi_st_release_benchmark" / "t_6306" / "event_scores.csv"
    original = pd.read_csv(archive, dtype={"event_id": str, "seed": str})
    original = original[
        original["split"].eq("evaluation") & original["view"].eq("XYZ")
        & original["seed"].eq("mean_p")
        & original["method"].isin(("T_D2_refit", "T_Dminus2_all", "face_mix"))
        & original["budget"].isin((0.01, 0.05))
    ]
    keys = ["method", "event_id", "date", "source_row"]
    mass = original[original["budget"].eq(0.01)].set_index(keys)["mass_nll"]
    other_budget_mass = original[original["budget"].eq(0.05)].set_index(keys)["mass_nll"]
    pd.testing.assert_series_equal(mass.sort_index(), other_budget_mass.sort_index())
    hits = original.pivot(index=keys, columns="budget", values="hit")
    original_events = (mass.to_frame("nll_location").join(hits)
                       .rename(columns={0.01: "hit_top_1pct_volume", 0.05: "hit_top_5pct_volume"})
                       .reset_index()
                       .rename(columns={"method": "model", "date": "day"}))

    fresh = pd.read_csv(output / "spatial_event_scores.csv", dtype={"event_id": str})
    fresh = fresh[fresh["day"].ge(data.domain["splits"]["evaluation_start"])
                  & fresh["threshold_j"].eq(10000)]
    canonical = data.events[(data.events["day"] >= pd.Timestamp(data.domain["splits"]["evaluation_start"]))
                            & data.events["energy_j"].ge(10000)][["event_id", "source_row", "day"]].copy()
    canonical["day"] = canonical["day"].dt.strftime("%Y-%m-%d")
    if len(canonical) != 139:
        raise ValueError("The archived comparison needs the original 139 evaluation events.")
    columns = ["event_id", "source_row", "day"]
    all_methods = pd.concat([
        original_events.assign(source="archived_6306"),
        fresh.assign(source="new_engineering_replay"),
    ], ignore_index=True, sort=False)
    merged = all_methods.merge(canonical, on=columns, how="outer", indicator=True,
                               validate="many_to_one")
    if not merged["_merge"].eq("both").all():
        raise ValueError("The new replay and archive do not share the canonical key definitions.")
    merged = merged.drop(columns="_merge")
    if merged.duplicated(["source", "model", "event_id"]).any():
        raise ValueError("Duplicate event scores in archived reference comparison.")
    shared_ids = set(canonical["event_id"])
    for _, rows in merged.groupby(["source", "model"]):
        shared_ids &= set(rows["event_id"])
    cohort = merged[merged["event_id"].isin(shared_ids)].copy()
    if cohort.empty:
        raise ValueError("A complete common spatial cohort is required for the archive comparison.")
    values = cohort[["nll_location", "hit_top_1pct_volume", "hit_top_5pct_volume"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Nonfinite comparison score on the common archived cohort.")
    summary = (
        cohort.groupby(["source", "model"], sort=False)
        .agg(events=("event_id", "size"), nll_location=("nll_location", "mean"),
             hits_1pct=("hit_top_1pct_volume", "sum"), hits_5pct=("hit_top_5pct_volume", "sum"))
        .reset_index()
    )
    cohort[["source", "model", *columns, "nll_location", "hit_top_1pct_volume",
            "hit_top_5pct_volume"]].to_csv(output / "archived_spatial_paired_events.csv", index=False)
    summary.to_csv(output / "archived_spatial_comparison.csv", index=False)
    return {
        "source_path": str(archive),
        "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "threshold_j": 10000,
        "same_event_keys": len(shared_ids),
        "scope": "Same XYZ and event keys. The archived T uses D−1 seismic history, while the new replay uses D−2. Descriptive reference.",
        "metrics": summary.to_dict("records"),
    }


def _month_interval(rows: pd.DataFrame) -> list[float]:
    monthly = (
        rows.groupby(pd.to_datetime(rows["day"]).dt.to_period("M"))["delta_vs_original"]
        .agg(["sum", "size"])
        .to_numpy()
    )
    rng = np.random.default_rng(6306)
    sample = rng.integers(0, len(monthly), size=(4000, len(monthly)))
    resampled = monthly[sample].sum(axis=1)
    return np.quantile(resampled[:, 0] / resampled[:, 1], [0.025, 0.975]).tolist()


def score_paper_prior_mix(data, output: Path) -> dict:
    """Use saved exact event masses to ablate the prior on the original three-view model."""
    archive = data.root / "chazhi_st_release_benchmark" / "t_6306" / "event_scores.csv"
    original = pd.read_csv(archive, dtype={"event_id": str, "seed": str})
    original = original[
        original["method"].eq("T_D2_refit") & original["seed"].eq("mean_p")
        & original["budget"].eq(0.01) & original["view"].eq("XYZ")
    ].rename(columns={"date": "day", "mass": "archived_t_mass"})
    prior = pd.read_csv(output / "spatial_event_scores.csv", dtype={"event_id": str})
    prior = prior[prior["threshold_j"].eq(10000)
                  & prior["model"].isin(("engineering_generic", "engineering_historical"))]
    keys = ["split", "day", "event_id", "source_row"]
    mass = prior.merge(original[keys + ["archived_t_mass"]], on=keys,
                       how="left", validate="many_to_one")
    if (mass[["mass_at_event", "archived_t_mass"]].isna().any().any()
            or (mass[["mass_at_event", "archived_t_mass"]] <= 0).any().any()):
        raise ValueError("Original T and the engineering prior require positive masses on exact event keys.")
    all_rows, all_choices, metrics = [], [], []
    for model, rows in mass.groupby("model", sort=False):
        rows = rows.copy()
        validation = rows["split"].eq("validation")
        if not validation.any() or not (~validation).any():
            raise ValueError("The original-model prior requires both validation and held-out events.")
        original_mass = rows["archived_t_mass"].to_numpy()
        engineering_mass = rows["mass_at_event"].to_numpy()
        candidate = [
            (float(-np.log((1 - weight) * original_mass[validation] +
                           weight * engineering_mass[validation]).mean()), weight)
            for weight in PAPER_PRIOR_WEIGHTS
        ]
        _, weight = min(candidate)
        all_choices.extend(
            {"prior": model, "engineering_weight": w, "validation_nll_location": nll,
             "validation_events": int(validation.sum()), "selected": w == weight}
            for nll, w in candidate
        )
        rows["engineering_weight"] = weight
        rows["original_nll_location"] = -np.log(original_mass)
        rows["mixed_nll_location"] = -np.log((1 - weight) * original_mass + weight * engineering_mass)
        rows["delta_vs_original"] = rows["mixed_nll_location"] - rows["original_nll_location"]
        evaluation = rows[rows["split"].eq("evaluation")]
        metrics.append({
            "prior": model,
            "engineering_weight": weight,
            "validation_events": int(validation.sum()),
            "evaluation_events": len(evaluation),
            "original_nll_location": float(evaluation["original_nll_location"].mean()),
            "mixed_nll_location": float(evaluation["mixed_nll_location"].mean()),
            "delta_nll_location": float(evaluation["delta_vs_original"].mean()),
            "paired_calendar_month_95_interval": _month_interval(evaluation),
        })
        all_rows.append(rows[keys + ["model", "mass_at_event", "archived_t_mass", "engineering_weight",
                                     "original_nll_location", "mixed_nll_location", "delta_vs_original"]])
    pd.concat(all_rows, ignore_index=True).to_csv(output / "paper_prior_paired_events.csv", index=False)
    pd.DataFrame(all_choices).to_csv(output / "paper_prior_selection.csv", index=False)
    return {
        "formula": "p_mixed = (1-w) * p_T + w * p_engineering",
        "selection": "Mean native voxel mass NLL in 2022. Weight ties use the smaller weight.",
        "scope": "Same original T inputs in both arms, with D−1 seismic history and D−2 mining input. The engineering increment uses D−2.",
        "scores": "Only exact event-cell masses are combined. The available archive does not yield the new ranked volume.",
        "models": metrics,
    }
