"""Run frozen engineering field models on matched, donor-observed advance controls."""

import argparse
from dataclasses import dataclass
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from engineering_scenarios import scenario_table
from faces import load_all
from fixed_protocol import engineering_inputs, threshold_for
from run_engineering_additive import FEATURES, MODEL as ADDITIVE, SpatialGrid
from run_engineering_neural import ARMS, FRONT_COLUMNS, InputFit, ScenarioScene, scenario_model
from scenario_rate import encoded, rate_options, scenario_columns
from spatial_net import features


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE / "next_experiments" / "engineering_scenarios"
OUTPUT = EXPERIMENT / "controls"
ANCHOR_FRACTIONS = (0.10, 0.50, 0.90)
ANCHOR_LABELS = ("early_observed_clock", "middle_observed_clock", "late_observed_clock")
ADVANCE = ("advance_d2_m", "advance_recent_3d_m", "advance_7d_m")
RATE_FIELDS = ("day_rate_m_day", "early_rate_m_day", "late_rate_m_day", "week_rate_m_day", "shift_rate_m_day")
RATE_DIVISORS = np.array([1.0, 3.0, 7.0])
CONTROLS = ("steady_zero", "steady_slow", "steady_rapid", "slow_to_rapid", "rapid_to_slow")


@dataclass(frozen=True)
class AdvanceProfile:
    name: str
    donor: str
    donor_date: str
    triplet: np.ndarray
    rate_fields: dict
    pool_by_donor: dict
    exact_matches_by_donor: dict
    same_progress_pool: pd.DataFrame


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def engineering_packet(site):
    pure = engineering_inputs(site)
    pure.eligible = np.asarray(site.eligible, dtype=bool)
    return pure


def additive_grid(site):
    # The existing SpatialGrid constructor shares a supervised packet interface.
    # Only empty placeholder arrays satisfy it here; no event can enter an offline control.
    empty = engineering_packet(site)
    empty.event_energy = np.empty(0, dtype=float)
    empty.event_day = np.empty(0, dtype=int)
    empty.event_cells = np.empty((0, 2), dtype=int)
    empty.event_xy = np.empty((0, 2), dtype=float)
    return SpatialGrid(empty)


def donor_pool(donors, tables):
    rows = []
    for site in donors:
        table = tables[site.name].copy()
        table[ADVANCE[0]] = site.advance[:, 0]
        table[ADVANCE[1]] = site.advance[:, 1]
        table[ADVANCE[2]] = site.advance[:, 2]
        usable = table.eligible & table.windows_known & np.isfinite(table.day_rate_m_day)
        rows.append(table.loc[usable, ["site", "date", "panel_progress", *ADVANCE, *RATE_FIELDS]])
    return pd.concat(rows, ignore_index=True).sort_values(["site", "date"], ignore_index=True)


def profiles(donors, tables):
    pool = donor_pool(donors, tables)
    early, late, day = (pool[key] for key in ("early_rate_m_day", "late_rate_m_day", "day_rate_m_day"))
    shift = (late - early).round(9)
    steady = shift.abs().lt(.5) & (day - late).round(9).abs().lt(.5)
    positive_slow = (early.gt(0) & early.lt(2), late.gt(0) & late.lt(2), day.gt(0) & day.lt(2))
    rapid = (early.ge(2), late.ge(2), day.ge(2))
    selections = {
        "steady_zero": early.eq(0) & late.eq(0) & day.eq(0),
        "steady_slow": steady & positive_slow[0] & positive_slow[1] & positive_slow[2],
        "steady_rapid": steady & rapid[0] & rapid[1] & rapid[2],
        "slow_to_rapid": positive_slow[0] & rapid[1] & rapid[2] & shift.ge(.5),
        "rapid_to_slow": rapid[0] & positive_slow[1] & positive_slow[2] & shift.le(-.5),
    }
    result = []
    for name in CONTROLS:
        group = pool.loc[selections[name]]
        if group.empty:
            continue
        coordinates = group[["day_rate_m_day", "early_rate_m_day", "late_rate_m_day"]].to_numpy()
        center = np.median(coordinates, axis=0)
        spread = np.maximum(np.ptp(np.quantile(coordinates, [.25, .75], axis=0), axis=0), .25)
        # A single donor issue nearest the marginal engineering medians. Never assemble a triplet from separate rows.
        distance = np.square((coordinates - center) / spread).sum(axis=1)
        example = group.iloc[int(distance.argmin())]
        triplet = example[list(ADVANCE)].to_numpy(dtype=float)
        matches = np.isclose(group[list(ADVANCE)].to_numpy(dtype=float), triplet, rtol=0, atol=1e-8).all(axis=1)
        result.append(AdvanceProfile(name, example.site, example.date, triplet,
                                     {key: float(example[key]) for key in RATE_FIELDS},
                                     group.site.value_counts().to_dict(),
                                     group.loc[matches, "site"].value_counts().to_dict(), group))
    return result


def anchors(table):
    """Use the observed engineering front calendar without catalogue eligibility or outcomes."""
    known = table.loc[table.front_known, "day"].to_numpy(dtype=int)
    if len(known) < len(ANCHOR_FRACTIONS):
        raise ValueError(f"Insufficient observed-front calendar for {table.site.iloc[0]}")
    selected = known[np.rint(np.asarray(ANCHOR_FRACTIONS) * (len(known) - 1)).astype(int)]
    return list(zip(ANCHOR_LABELS, selected, strict=True))


def state_rows(site, table, day, patterns):
    start = table.iloc[day].to_dict()
    original = site.advance[day].copy()
    rows = [start.copy(), {**start, "operations_state": "missing"}]
    names = ["archived_engineering", "archived_advance_status_unknown"]
    triplets = [original, original]
    for item in patterns:
        rows.append({**start, **item.rate_fields, "operations_state": "missing"})
        names.append(item.name)
        triplets.append(item.triplet)
    return tuple(names), pd.DataFrame(rows), np.asarray(triplets, dtype=float)


def rate_artifact(root, name, donors):
    path = root / "neural" / name / "rate_fit.json"
    data = read_json(path)
    expected = {site.name: threshold_for(site) for site in donors}
    if data["source_faces"] != expected:
        raise ValueError(f"Rate checkpoint donor or threshold mismatch: {path}")
    fit = (float(data["source_rate"]), np.asarray(data["coefficients"]), np.asarray(data["location"]),
           np.asarray(data["scale"]), np.asarray(data["source_supported_columns"], dtype=bool))
    return data, fit


def load_models(site, donors, tables, root, device):
    additive_path = root / "additive" / site.name / "shape_fit.json"
    shape = read_json(additive_path)
    thresholds = {source.name: threshold_for(source) for source in donors}
    if tuple(shape["shape_features"]) != FEATURES or {key: val["threshold_j"] for key, val in shape["donors"].items()} != thresholds:
        raise ValueError(f"Incompatible additive experiment: {additive_path}")
    fold = read_json(root / "neural" / site.name / "fold.json")
    rate_data, rate_fit = rate_artifact(root, site.name, donors)
    input_fit = InputFit(rate_fit[2], rate_fit[3], rate_fit[4], fold["geometry_layers_in_source"])
    if fold["donors"] != thresholds or not np.array_equal(input_fit.support, fold["extra_context_columns_in_source"]):
        raise ValueError(f"Mismatch in neural source engineering availability for {site.name}")
    networks = {}
    for arm, expanded in ARMS.items():
        path = root / "neural" / site.name / f"{arm}.pt"
        saved = torch.load(path, map_location="cpu")
        if saved["source_thresholds_j"] != thresholds:
            raise ValueError(f"Unexpected fitted neural sources: {path}")
        model = scenario_model(saved["channels"]).to(device)
        model.load_state_dict(saved["weights"])
        scene = ScenarioScene(site, device, saved["loc"], saved["scale"], tables[site.name], input_fit, expanded)
        networks[arm] = (model.eval(), scene, np.asarray(saved["loc"]), np.asarray(saved["scale"]))
    return additive_grid(site), np.asarray(shape["coefficients"]), networks, input_fit, rate_data, rate_fit


@torch.inference_mode()
def neural_fields(site, networks, fit, day, rows, triplets):
    scaled = triplets / RATE_DIVISORS
    raw = np.repeat(features(site)[[day]], len(rows), axis=0)
    raw[:, :3] = np.log1p(np.where(scaled >= 0, scaled, np.nan))
    known = np.isfinite(raw)
    extra = encoded(scenario_columns(rows), fit.loc, fit.scale, fit.support)
    values = {}
    for arm, (model, scene, location, scale) in networks.items():
        grid, original = scene.inputs(np.array([day]))
        base = np.where(known, (raw - location) / scale, 0).clip(-3, 3)
        context = scene.tensor(np.column_stack((base, ~known, extra if scene.expanded else np.zeros_like(extra))))
        torch.testing.assert_close(context[0], original[0], atol=2e-6, rtol=2e-6)
        # Change contextual advance while keeping every spatial tensor identical.
        nodes = model(grid.expand(len(rows), -1, -1, -1), context)[:, 0]
        values[arm] = scene.mass(nodes).cpu().numpy()
    return values


def observed_reference(root, site, arm, date, mass, expected):
    family = "additive" if arm == ADDITIVE else "neural"
    fold = root / family / site
    with np.load(fold / "daily_index.npz") as index:
        where = np.flatnonzero(index["dates"].astype(str) == date)
        if not len(where):
            return {"site": site, "date": date, "model": arm, "in_archived_issue_index": False}
        position = int(where[0])
        saved_expected = float(index["expected_count"][position])
    saved = np.load(fold / f"daily_{arm}.npy", mmap_mode="r")[position]
    tv = float(np.abs(mass.astype(float) - saved).sum() / 2)
    if tv > .001 or abs(expected - saved_expected) > 1e-6:
        raise ValueError(f"Reconstructed archive issue differs for {site} {date} {arm}: TV={tv:g}")
    return {"site": site, "date": date, "model": arm, "in_archived_issue_index": True,
            "archived_conditional_total_variation": tv, "archived_expected_count_absolute_error": abs(expected - saved_expected)}


def pairwise_metrics(site, phase, date, area, names, fields, expected):
    influence = []
    grid_area = float(area.sum())
    for arm, stack in fields.items():
        any_event = -np.expm1(-expected[:, None, None] * stack)
        for i, j in combinations(range(len(names)), 2):
            delta = stack[j].astype(float) - stack[i]
            density = delta * grid_area / area
            prob = any_event[j] - any_event[i]
            ranked_a = np.unravel_index(np.argmax(stack[i] / area), area.shape)
            ranked_b = np.unravel_index(np.argmax(stack[j] / area), area.shape)
            centroids = tuple((axis[:-1] + axis[1:]) / 2 for axis in site.edges)
            peak = np.hypot(*(center[a] - center[b] for center, a, b in zip(centroids, ranked_a, ranked_b, strict=True)))
            influence.append({"site": site.name, "anchor_phase": phase, "anchor_date": date, "model": arm,
                              "reference": names[i], "candidate": names[j],
                              "conditional_total_variation": float(np.abs(delta).sum() / 2),
                              "conditional_mass_rms_per_cell": float(np.sqrt(np.square(delta).mean())),
                              "conditional_density_rms_in_uniform_units": float(np.sqrt((area * density**2).sum() / grid_area)),
                              "expected_count_reference": expected[i], "expected_count_candidate": expected[j],
                              "expected_count_change": expected[j] - expected[i],
                              "any_event_cell_rms_percentage_points": float(100 * np.sqrt((area * prob**2).sum() / grid_area)),
                              "modal_shift_m": float(peak)})
    return influence


def overlays_for(geometry, date):
    dated = geometry.raster(date) is geometry.dated
    return {key: geometry.overlays.get(f"dated_{key}", lines) if dated else lines
            for key, lines in geometry.overlays.items() if not key.startswith(("dated_", "reference_"))}


def profile_support(site, phase, date, table, names, rows, triplets, patterns, expected, variant):
    opportunities = {item.name: item for item in patterns}
    output = []
    for j, name in enumerate(names):
        row = rows.iloc[j]
        selected = opportunities.get(name)
        same_stage = None
        if selected is not None:
            same_stage = int(selected.same_progress_pool.panel_progress.sub(row.panel_progress).abs().le(.10).sum())
        output.append({"site": site.name, "anchor_phase": phase, "anchor_date": date, "scenario": name,
                       "panel_progress": row.panel_progress, "observed_front_age_days": row.front_age_days,
                       "fault_map_source": row.fault_map_source, "goaf_map_source": row.goaf_map_source,
                       "operations_state": row.operations_state, "archived_operations_state": table.operations_state,
                       **dict(zip(ADVANCE, triplets[j], strict=True)), **{key: row[key] for key in RATE_FIELDS},
                       "frozen_rate_variant": variant, "expected_count": expected[j],
                       "prob_any_in_domain": -np.expm1(-expected[j]),
                       "selected_donor_face": selected.donor if selected else "",
                       "selected_donor_issue": selected.donor_date if selected else "",
                       "donor_profile_postdates_anchor": selected.donor_date > date if selected else None,
                       "profile_pool_days": sum(selected.pool_by_donor.values()) if selected else None,
                       "profile_pool_by_donor": json.dumps(selected.pool_by_donor) if selected else "",
                       "exact_source_triplet_matches_by_donor": json.dumps(selected.exact_matches_by_donor) if selected else "",
                       "profile_pool_issues_within_10pct_panel_progress_of_anchor": same_stage})
    return output


def save_case(output, site, day, phase, rows, names, triplets, fields, expected, geometry, patterns):
    date = str(site.dates[day])
    mode = rows.iloc[0]
    fronts = mode[list(FRONT_COLUMNS)].to_numpy(dtype=float).reshape(1, 2, 2)
    folder = output / site.name
    folder.mkdir(parents=True, exist_ok=True)
    cutoff = str(np.datetime64(date, "D") - np.timedelta64(2, "D"))
    lookup = {item.name: item for item in patterns}
    sources = [lookup[name].donor if name in lookup else "" for name in names]
    dates = [lookup[name].donor_date if name in lookup else "" for name in names]
    np.savez_compressed(folder / f"{date}.npz", site=site.name, anchor_phase=phase, date=date,
                        engineering_cutoff=cutoff, threshold_j=threshold_for(site), front_segments=fronts,
                        x_edges=site.edges[0], y_edges=site.edges[1], face_x=site.face_x[day],
                        archived_front_age_days=mode.front_age_days, anchor_panel_progress=mode.panel_progress,
                        archived_operations_state=mode.operations_state,
                        scenario_names=np.asarray(names), advance_triplets_m=triplets,
                        window_rates_m_day=rows[["early_rate_m_day", "late_rate_m_day"]].to_numpy(dtype=float),
                        scenario_donor_faces=np.asarray(sources), scenario_donor_dates=np.asarray(dates),
                        expected_count=expected, operations_state=rows.operations_state.to_numpy(dtype=str),
                        **overlays_for(geometry, date),
                        **{f"{arm}_xy": mass for arm, mass in fields.items()},
                        **{f"{arm}_prob_any_xy": -np.expm1(-expected[:, None, None] * mass).astype(np.float32)
                           for arm, mass in fields.items()})


def run(output, checkpoint_root, faces, device):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    sites = {name: engineering_packet(site) for name, site in load_all().items()}
    tables = {name: scenario_table(site) for name, site in sites.items()}
    output.mkdir(parents=True, exist_ok=True)
    field_rows, context_rows, parity = [], [], []
    manifest = {}
    for name in faces:
        site, table = sites[name], tables[name]
        donors = [source for key, source in sites.items() if key != name]
        patterns = profiles(donors, tables)
        grid, coefficients, networks, fit, rate_data, rate_fit = load_models(site, donors, tables, checkpoint_root, device)
        active_anchors = anchors(table)
        manifest[name] = {"donors": [source.name for source in donors],
                          "control_profiles": {item.name: {"face": item.donor, "issue": item.donor_date,
                                                            "advance_triplet_m": item.triplet.tolist(),
                                                            "source_profile_issue_counts": item.pool_by_donor}
                                               for item in patterns},
                          "unavailable_profiles": [item for item in CONTROLS if item not in {row.name for row in patterns}],
                          "rate_variant": rate_data["chosen_variant"],
                          "anchor_issues": {phase: str(site.dates[day]) for phase, day in active_anchors}}
        for phase, day in active_anchors:
            date = str(site.dates[day])
            names, rows, triplets = state_rows(site, table, day, patterns)
            expected = rate_options(rate_fit, scenario_columns(rows))[rate_data["chosen_variant"]]
            fields = neural_fields(site, networks, fit, day, rows, triplets)
            stack = [grid.mass(coefficients, day), grid.mass(coefficients, day)]
            for profile in patterns:
                early = (profile.triplet[2] - profile.triplet[1]) / 4
                late = profile.triplet[1] / 3
                stack.append(grid.mass(coefficients, day, window_rates=(early, late)))
            fields[ADDITIVE] = np.stack(stack)
            for arm, mass in fields.items():
                if (mass < 0).any() or not np.isfinite(mass).all() or not np.allclose(mass.sum(axis=(1, 2)), 1, atol=2e-6, rtol=0):
                    raise ValueError(f"Invalid control probability mass for {name} {date} {arm}")
                parity.append(observed_reference(checkpoint_root, name, arm, date, mass[0], expected[0]))
            field_rows.extend(pairwise_metrics(site, phase, date, grid.area, names, fields, expected))
            context_rows.extend(profile_support(site, phase, date, table.iloc[day], names, rows, triplets,
                                                patterns, expected, rate_data["chosen_variant"]))
            save_case(output, site, day, phase, rows, names, triplets, fields, expected, grid.geometry, patterns)
            print(f"{name} {date}: {len(names)} matched engineering contexts", flush=True)

    pd.DataFrame(field_rows).to_csv(output / "field_changes.csv", index=False)
    pd.DataFrame(context_rows).to_csv(output / "anchor_state_support.csv", index=False)
    pd.DataFrame(parity).to_csv(output / "archive_parity.csv", index=False)
    notes = {
        "folds": manifest,
        "scope": "Offline counterfactual comparison of fixed, previously fitted engineering models. No target event arrays are used or exported, no source or target model is refitted, and no location or rate forecast evaluation is reported.",
        "anchor_selection": "Pick dates at the 10th, 50th and 90th percentiles of the observed engineering-front calendar, independent of catalogue eligibility or event outcomes. Keep D−2 geometry, front position and age, map publication eligibility, actual previously available crossing context and grid fixed at each date.",
        "controls": "Each archetype specifies late/prior mean and D−2 advance in m/day. Steady means changes remain below .5 m/day. Zero is all seven lagged advances zero; slow is strictly positive and below 2; rapid is at least 2. Slow/rapid transitions require at least .5 m/day change and D−2 consistent with the late regime. Select one actual eligible donor issue, closest to pooled engineering medians of that archetype under IQR scaling with a .25 m/day minimum scale. The original report [D−2, D−4..D−2 total, D−8..D−2 total] is transferred intact. It is not projected target production or a planned halt.",
        "reference_context": "archived_engineering reproduces the actual issue engineering inputs. archived_advance_status_unknown keeps the actual advance while suppressing the operations opinion. All substituted scenarios use operations unknown. The paired comparisons among substituted scenarios differ only in advance-related variables. On 7303 the archived advance is missing, so archived versus donor results additionally change the availability of advance variables.",
        "kinematic_scope": "The rate substitution holds the issue front and past-crossing geometry fixed. These are partial sensitivity controls; an alternative multi-day extraction trajectory would require recomputing the front history and engineering inputs from that trajectory.",
        "source_support": "The source count in each category uses its fold's full eligible donor dates; this is within the existing mixed-time leave-face-out training setup. When an example donor issue postdates the anchor, the archive field marks it explicitly. Same-source observation or coarse anchor progress overlap does not establish support for the joint target geology, front timing and lag path.",
        "mass_and_probability": "The *_xy arrays are conditional normalized spatial mass. The common frozen count estimate multiplies conditional mass, and *_prob_any_xy is 1−exp(−expected_count × mass), a Poisson model transform. This reflects the existing count model and no target calibration is implied.",
        "metrics": "Conditional TV is half the total absolute difference between mass fields. Conditional RMS per cell is the root mean square raw mass change. The density RMS is area-weighted after dividing by uniform areal density. Any-event RMS is area-weighted in percentage points, and modal shift is Euclidean peak-cell displacement. These are response measures with no observed target outcomes and do not rank predictive skill.",
        "persisted_checkpoint_root": checkpoint_root.as_posix(),
    }
    (output / "protocol.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", default=("6306", "1208", "7303", "7304"), choices=("6306", "1208", "7303", "7304"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint-root", type=Path, default=EXPERIMENT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    options = parser.parse_args()
    run(options.output, options.checkpoint_root, options.faces, options.device)
