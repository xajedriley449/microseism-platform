"""Score frozen Dongtan spatial fields at fixed native and aggregated scales."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import REPO, load_data
from spatial import (
    COORDINATES, VIEWS, Grid, Scope, _case_groups, _catalogue, _condition,
    _kde_masses, _pair_state, _volume_ranks,
)

sys.path.append(str(Path(__file__).resolve().parent / "transfer"))
from d_initial_phase_sensitivity import _scenario_fields
from d_initial_replay import _top_hits, load_outlines


REPLAY = REPO / "results" / "dongtan_end_to_end_replay_v1"
DEFAULT_OUTPUT = REPO / "results" / "dongtan_thesis_support_v1" / "scale"
SCALES_M = (5, 25, 50)
BOOTSTRAP_DRAWS = 4000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Aggregation:
    """Disjoint cell groups aligned with the existing origin and outer boundaries."""

    def __init__(self, axes, native_measure, scale_m):
        factor, remainder = divmod(scale_m, 5)
        assert remainder == 0 and factor >= 1
        self.starts = tuple(np.arange(0, len(edges) - 1, factor) for edges in axes)
        self.factor = factor
        self.axes = tuple(np.r_[edges[starts], edges[-1]] for edges, starts in zip(axes, self.starts))
        self.measure = self.sum_cells(native_measure)
        np.testing.assert_allclose(self.measure.sum(dtype=np.float64),
                                   native_measure.sum(dtype=np.float64), rtol=0, atol=1e-6)

    def sum_cells(self, array):
        if self.factor == 1:
            return array
        for dimension, offsets in enumerate(self.starts):
            array = np.add.reduceat(array, offsets, axis=dimension, dtype=np.float64)
        return array

    def indices(self, points):
        return tuple(np.clip(np.searchsorted(edges, point, side="right") - 1, 0, len(edges) - 2)
                     for edges, point in zip(self.axes, points.T))

    def area_hits(self, density, indices, budget):
        """Fractional credit for the equal-density group crossing a true area budget."""
        flat = density.ravel()
        at_events = density[indices]
        measures = self.measure.ravel()
        target = budget * measures.sum(dtype=np.float64)
        return np.array([np.clip((target - measures[flat > value].sum(dtype=np.float64))
                                / measures[flat == value].sum(dtype=np.float64), 0, 1)
                         for value in at_events])


def score(fields, regions, points, events, scope, budget, dimension):
    rows = []
    for scale, grid in regions.items():
        locations = grid.indices(points)
        for arm, mass in fields.items():
            coarse = grid.sum_cells(mass)
            np.testing.assert_allclose(coarse.sum(dtype=np.float64), 1, atol=5e-6, rtol=0)
            density = coarse / grid.measure
            if dimension == 3:
                hit = (_volume_ranks(density, grid.measure, locations) < budget).astype(float)
            elif scale == 5:
                # Native cells have equal area. Reproduce the original tie treatment exactly.
                hit = _top_hits(coarse.ravel(), np.ravel_multi_index(locations, coarse.shape), budget)
            else:
                hit = grid.area_hits(density, locations, budget)
            for i, event in enumerate(events.itertuples(index=False)):
                index = tuple(axis[i] for axis in locations)
                rows.append({"scope": scope, "scale_m": scale, "dimension": dimension,
                             "budget_fraction": budget, "arm": arm,
                             "day": event.day.date().isoformat(), "event_id": event.event_id,
                             "source_row": int(event.source_row), "nll_mass": -float(np.log(coarse[index])),
                             "nll_density": -float(np.log(density[index])), "hit_credit": float(hit[i])})
    return rows


def read_frozen_v3(data, first):
    protocol_path = first / "spatial_protocol.json"
    score_path = first / "spatial_event_scores.csv"
    receipt_path = first / "run_receipt.json"
    receipt = read_json(receipt_path)
    assert receipt["status"] == "complete" and not receipt["quick"]
    assert all(receipt["result_files"][p.name] == sha(p) for p in (protocol_path, score_path))
    assert all(sha(Path(p["path"])) == p["sha256"]
               for p in receipt["input_audit"]["sources"].values())
    protocol = read_json(protocol_path)
    assert not protocol["quick"] and protocol["selection_no_evaluation"]
    scope = Scope(10_000, True)
    settings = protocol["scopes"][scope.name]
    assert settings["evaluation_events"] == 139
    for table, value in (("recent_bandwidth_selection", settings["recent_bandwidth_xy_z_m"]),
                         ("mix_selection_uses_generic_engineering_only",
                          settings["engineering_mixture_weight_same_for_both_prior_variants"]),
                         ("strongest_single_view_selection",
                          [settings["single_view"], settings["single_weight"]]),
                         ("three_view_increment_selection",
                          settings["three_view_additional_combined_weight"])):
        assert [row["candidate"] for row in settings[table] if row["selected"]] == [value]
    grid = Grid.from_domain(data.domain)
    regions = {scale: Aggregation(grid.axes, grid.volume, scale) for scale in SCALES_M}
    catalogue = _catalogue(data.events)
    targets = catalogue.loc[scope.is_target(catalogue["energy_j"])]
    train_end = pd.Timestamp(data.domain["splits"]["train_end"])
    early = targets.loc[targets["day"] <= train_end]
    assert len(early) == settings["stationary_training_events"]
    stationary = _kde_masses(early, grid, (100, 80))
    selected = settings["single_view"]
    other = [(view, settings["three_view_additional_combined_weight"] / 2)
             for view in VIEWS if view != selected]
    rows = []
    event_groups = _case_groups(targets, data.domain, quick=False)["evaluation"]
    with threadpool_limits(limits=2, user_api="blas"):
        for day, events in event_groups:
            _, _, _, _, combined, ratio = _pair_state(
                catalogue, data.days, day, scope, grid, tuple(settings["recent_bandwidth_xy_z_m"]),
                stationary, protocol["cut_anchor_u_m"], protocol["archive_prior"],
                settings["engineering_mixture_weight_same_for_both_prior_variants"],
            )
            one = _condition(combined, ratio, [(selected, settings["single_weight"])])
            three = _condition(one, ratio, other)
            rows.extend(score({"single_view": one, "three_view": three}, regions,
                              events[COORDINATES].to_numpy(float), events, "cd_spatial", 0.05, 3))

    expected = pd.read_csv(score_path, encoding="utf-8-sig", dtype={"event_id": str})
    expected = expected.loc[(expected["scope"] == scope.name) & (expected["split"] == "evaluation")
                            & expected["model"].isin(["single_view", "three_view"])]
    return rows, expected, [receipt_path, protocol_path, score_path]


def read_frozen_cold(cold, data):
    prior = cold / "frozen_6306_static_fields.npz"
    selection = cold / "selection.json"
    summary = cold / "summary.json"
    event_path = cold / "paired_events.csv"
    phase_path = cold / "phase_only_sensitivity.csv"
    assert read_json(selection)["frozen_6306_static_fields_sha256"] == sha(prior)
    assert read_json(summary)["selection_sha256"] == sha(selection)
    events = pd.read_csv(event_path, parse_dates=["day"], encoding="utf-8-sig", dtype={"event_id": str})
    events = events.loc[events["comparison_family"] == "static"].copy()
    assert len(events) == 13 and events["event_id"].is_unique
    grid = Grid.from_domain(data.domain)
    with np.load(prior) as stored:
        fields = {"geometry": stored["geometry"], "transfer": stored["threshold_figure_selected"]}
        axes = stored["y_edges"], stored["x_edges"]
    for a, b in zip(axes, grid.axes[1:]):
        np.testing.assert_array_equal(a, b)
    measure = np.diff(axes[0])[:, None] * np.diff(axes[1])[None, :]
    regions = {scale: Aggregation(axes, measure, scale) for scale in SCALES_M}
    points = events[["v_m", "u_m"]].to_numpy(float)
    static_rows = score(fields, regions, points, events, "d_cold_static", 0.20, 2)
    conditioned, _ = _scenario_fields(fields, grid, load_outlines()["6306"].bounds, data.domain["xy_cell_m"])
    phase_rows = score(conditioned, regions, points, events, "d_cold_phase", 0.20, 2)
    return static_rows + phase_rows, events, pd.read_csv(phase_path), [
        prior, selection, summary, event_path, phase_path,
    ]


def verify_native(rows, reference, cold_events, phase):
    native = rows.loc[rows["scale_m"].eq(5)]
    matched = native.loc[native["scope"].eq("cd_spatial")].merge(
        reference, left_on=["day", "event_id", "source_row", "arm"],
        right_on=["day", "event_id", "source_row", "model"], validate="one_to_one")
    assert len(matched) == len(reference) == 278
    for a, b in (("nll_mass", "nll_location"), ("nll_density_x", "nll_density_y")):
        np.testing.assert_allclose(matched[a], matched[b], rtol=0, atol=1e-11)
    np.testing.assert_array_equal(matched["hit_credit"], matched["hit_top_5pct_volume"])
    static = native.loc[native["scope"].eq("d_cold_static")].merge(
        cold_events, on="event_id", validate="many_to_one")
    assert len(static) == 26
    phase_events = native.loc[native["scope"].eq("d_cold_phase")]
    comparison = phase.loc[phase["selection"].eq("threshold_figure")].iloc[0]
    for arm, prefix, phase_prefix in (("geometry", "geometry", "baseline"),
                                      ("transfer", "threshold_figure_selected", "candidate")):
        arm_static = static.loc[static["arm"].eq(arm)]
        np.testing.assert_allclose(arm_static["nll_mass"], arm_static[f"{prefix}_nll"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(arm_static["hit_credit"], arm_static[f"{prefix}_top20_credit"], atol=1e-11, rtol=0)
        arm_phase = phase_events.loc[phase_events["arm"].eq(arm)]
        np.testing.assert_allclose([arm_phase["nll_mass"].mean(), arm_phase["hit_credit"].sum()],
                                   comparison[[f"{phase_prefix}_mean_nll", f"{phase_prefix}_top20_hits"]]
                                   .to_numpy(float), rtol=0, atol=1e-11)


def summarize(rows):
    summaries = []
    for (scope, scale, dimension, budget), group in rows.groupby(
        ["scope", "scale_m", "dimension", "budget_fraction"], sort=False
    ):
        ref, model = ("single_view", "three_view") if scope == "cd_spatial" else ("geometry", "transfer")
        table = group.pivot(index=["day", "event_id", "source_row"], columns="arm",
                            values=["nll_density", "nll_mass", "hit_credit"])
        assert not table.isna().any().any()
        dates = pd.to_datetime(table.index.get_level_values("day"))
        blocks = (dates - dates.min()).days // 14
        vector = table["nll_density"][model] - table["nll_density"][ref]
        group_stats = vector.groupby(blocks).agg(["sum", "size"]).to_numpy()
        rng = np.random.default_rng(6306)
        samples = group_stats[rng.integers(len(group_stats), size=(BOOTSTRAP_DRAWS, len(group_stats)))].sum(axis=1)
        low, high = np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975])
        summaries.append({
            "scope": scope, "scale_m": scale, "dimension": dimension, "budget_fraction": budget,
            "events": len(table), "event_bearing_14day_blocks": len(group_stats),
            "ref": ref, "model": model, "ref_density_nll": table["nll_density"][ref].mean(),
            "model_density_nll": table["nll_density"][model].mean(), "delta_nll": vector.mean(),
            "delta_95_low": low, "delta_95_high": high,
            "ref_hit_count": table["hit_credit"][ref].sum(),
            "model_hit_count": table["hit_credit"][model].sum(),
        })
    return pd.DataFrame(summaries)


def run(output):
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    data = load_data()
    v3_rows, ref, v3_inputs = read_frozen_v3(data, REPLAY / "6306_main")
    cold_rows, cold_events, phase, cold_inputs = read_frozen_cold(REPLAY / "d_cold", data)
    rows = pd.DataFrame(v3_rows + cold_rows)
    verify_native(rows, ref, cold_events, phase)
    summary = summarize(rows)
    assert len(summary) == 9
    output.mkdir(parents=True, exist_ok=False)
    rows.to_csv(output / "event_scores.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    sources = [*v3_inputs, *cold_inputs, Path(__file__), Path(__file__).with_name("spatial.py"),
               REPO / "config/domain.json", REPO / "data/source/events_local.csv"]
    (output / "protocol.json").write_text(json.dumps({
        "purpose": "Prespecified 5/25/50 m sensitivity on previously inspected outcome sets. No model tuning.",
        "aggregation": "Sum fixed-grid probability mass into cell groups anchored on the original domain origin. "
                       "Evaluation grid extents and event identities are unchanged. Marginal cells retain physical measure.",
        "native_verified": "All 278 XYZ event/model scores plus cold static and known-phase native matches verified.",
        "scores": "Density NLL uses actual cell area/volume, three-view comparison uses 5% volume and the crossing cell, "
                  "cold comparison uses 20% area with fractional tie/crossing credit. Read each model pair at a common scale.",
        "interval": f"Descriptive paired 14-day event-bearing block bootstrap, {BOOTSTRAP_DRAWS} resamples.",
        "inputs": {str(p): sha(p) for p in sources},
        "outputs": {name: sha(output / name) for name in ("event_scores.csv", "summary.csv")},
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().out)
