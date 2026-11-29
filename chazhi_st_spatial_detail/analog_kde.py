"""Whole-face, engineering-only forecasts using historical engineering analogues."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label, map_coordinates


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chazhi_st_four_face_engineering"))
from evaluate import Evaluator
from faces import load_all
from field_net import features, standardization
from fixed_protocol import engineering_inputs, source_count_model, source_priors, threshold_for
from model import axis_mass, physical_uniform
from report_plots import morphology as shared_morphology
from run_loo import CASES, days_split


SPACING = 12.5
ACROSS_SCALE = 280.0
STATIC_ALONG_SCALE = 1500.0
WIDTHS = (24.0, 45.0, 72.0, 105.0)
K_VALUES = (24, 64, 128)
FLOOR = 0.05
FEATURE_WEIGHTS = np.array([0.65, 0.85, 1.0, 1.4, 0.2, 0.2, 0.2])
ARMS = ("gaussian", "pooled_kde", "analog_kde")


def available_fronts(site):
    return np.isfinite(site.face_x + site.y_center + site.y_width) & (site.y_width > 0)


def frame(site, day, moving):
    """Origin and scales for registered panel coordinates or the available front."""
    if moving:
        return np.array([site.face_x[day], site.y_center[day]]), np.array([1.0, ACROSS_SCALE / site.y_width[day]])
    left, right, low, high = site.panel_bounds
    return np.array([left, (low + high) / 2]), np.array([STATIC_ALONG_SCALE / (right - left), ACROSS_SCALE / (high - low)])


def labeled_days(site, mask, threshold):
    threshold = threshold_for(site) if threshold is None else threshold
    keep = np.flatnonzero(mask[site.event_day] & (site.event_energy >= threshold))
    days = site.event_day[keep]
    return {int(day): keep[days == day] for day in np.unique(days)}


@dataclass(frozen=True)
class Choice:
    neighbors: int
    width: float
    across_ratio: float = 1.0


class SourcePool:
    """Positively observed source days and their registered target-event clouds."""

    def __init__(self, items, threshold, moving):
        mean, scale = standardization(items)
        self.mean, self.scale = mean, scale
        rows, points, lengths = [], [], []
        for site, mask in items:
            selected_days = mask & available_fronts(site) if moving else mask
            context = features(site)
            for day, records in labeled_days(site, selected_days, threshold).items():
                origin, factors = frame(site, day, moving)
                rows.append(context[day])
                points.append((site.event_xy[records] - origin) * factors)
                lengths.append(len(records))
        self.size = len(rows)
        if not self.size:
            return
        self.features = np.clip((np.asarray(rows) - mean) / scale, -4, 4)
        self.known = np.isfinite(self.features)
        points = np.concatenate(points)
        padding = np.ceil(4 * max(WIDTHS) * 1.5 / SPACING) * SPACING
        self.origin = np.floor(points.min(axis=0) / SPACING) * SPACING - padding
        upper = np.ceil(points.max(axis=0) / SPACING) * SPACING + padding
        self.shape = tuple(np.rint((upper - self.origin) / SPACING + 1).astype(int))
        # Bilinear deposition avoids quantizing source events to a single kernel center.
        indices = (points - self.origin) / SPACING
        lower = np.floor(indices).astype(int)
        fraction = indices - lower
        offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        corners = lower[:, None, :] + offsets
        self.indices = np.ravel_multi_index((corners[:, :, 0], corners[:, :, 1]), self.shape)
        self.corner_weights = np.where(offsets == 1, fraction[:, None, :], 1 - fraction[:, None, :]).prod(axis=2)
        self.groups = np.repeat(np.arange(self.size), lengths)
        self.pooled = {}

    def nearest(self, context):
        query = np.clip((context - self.mean) / self.scale, -4, 4)
        known = np.isfinite(query)
        overlap = self.known & known
        shared = overlap @ FEATURE_WEIGHTS
        delta = np.where(overlap, self.features - query, 0)
        squared = (delta ** 2) @ FEATURE_WEIGHTS / np.maximum(shared, 1e-6)
        missing_disagreement = (self.known ^ known) @ FEATURE_WEIGHTS / FEATURE_WEIGHTS.sum()
        distance = np.where(shared > 0, squared + 0.8 * missing_disagreement, 16.0)
        return distance, np.argsort(distance, kind="stable")

    def histogram(self, day_weights):
        weights = day_weights[self.groups]
        if weights.min() == 0:
            retained = weights > 0
            indices, pieces, weights = self.indices[retained], self.corner_weights[retained], weights[retained]
        else:
            indices, pieces = self.indices, self.corner_weights
        counts = np.bincount(indices.ravel(), weights=(pieces * weights[:, None]).ravel(), minlength=np.prod(self.shape))
        n_eff = weights.sum() ** 2 / np.square(weights).sum()
        return counts.reshape(self.shape), n_eff

    def neighborhood(self, ranked, k):
        distance, order = ranked
        closest = order[:k]
        delta = distance[closest] - distance[closest[0]]
        bandwidth = max(float(np.quantile(delta, 0.75)), 0.15)
        weights = np.zeros(self.size)
        weights[closest] = np.exp(-delta / bandwidth)
        return self.histogram(weights)

    def smooth(self, hist, choice, adaptive):
        counts, n_eff = hist
        scale = np.clip((100.0 / n_eff) ** (1 / 6), 0.75, 1.5) if adaptive else 1.0
        along = choice.width * scale / SPACING
        return gaussian_filter(counts, sigma=(along, along * choice.across_ratio), mode="constant"), float(scale)

    def pooled_density(self, choice):
        if choice not in self.pooled:
            self.pooled[choice], _ = self.smooth(self.histogram(np.ones(self.size)), choice, adaptive=False)
        return self.pooled[choice]


def integration_weights(pixels, coordinates, grid_size):
    left = np.floor(coordinates).astype(int)
    fraction = coordinates - left
    good = (coordinates >= 0) & (coordinates <= grid_size - 1)
    return np.bincount(left[good], weights=(pixels * (1 - fraction))[good], minlength=grid_size) + np.bincount(
        left[good & (left < grid_size - 1)] + 1, weights=(pixels * fraction)[good & (left < grid_size - 1)],
        minlength=grid_size,
    )


class Projection:
    """Return density to native cells, and integrate their actual physical areas."""

    def __init__(self, site, day, pool, moving, uniform):
        self.uniform = uniform
        origin, scale = frame(site, day, moving)
        self.coordinates = tuple((((edges[1:] + edges[:-1]) / 2 - origin[i]) * scale[i] - pool.origin[i]) / SPACING
                                 for i, edges in enumerate(site.edges))
        lengths = [np.diff(edges) for edges in site.edges]
        self.area = lengths[0][:, None] * lengths[1][None, :]
        self.integral = tuple(integration_weights(pixels, coordinates, size)
                              for pixels, coordinates, size in zip(lengths, self.coordinates, pool.shape, strict=True))

    def at_events(self, density, cells):
        normalization = self.integral[0] @ density @ self.integral[1]
        x, y = cells.T
        if normalization <= 0:
            return self.uniform[x, y]
        sampled = map_coordinates(density, np.array([self.coordinates[0][x], self.coordinates[1][y]]), order=1,
                                  mode="constant", prefilter=False)
        return (1 - FLOOR) * sampled * self.area[x, y] / normalization + FLOOR * self.uniform[x, y]

    def field(self, density):
        coordinates = np.meshgrid(*self.coordinates, indexing="ij")
        mass = map_coordinates(density, coordinates, order=1, mode="constant", prefilter=False) * self.area
        normalization = mass.sum()
        if normalization <= 0:
            return self.uniform
        return (1 - FLOOR) * mass / normalization + FLOOR * self.uniform


def prior_field(site, day, priors, moving, uniform):
    prior = priors[1] if moving else priors[0]
    if prior is None:
        return uniform
    x, y = site.edges
    if moving:
        axes = x - site.face_x[day], (y - site.y_center[day]) / site.y_width[day]
    else:
        left, right, low, high = site.panel_bounds
        axes = (x - left) / (right - left), (y - (low + high) / 2) / (high - low)
    gx, gy = [axis_mass(axis, mean, scale) for axis, mean, scale in zip(axes, prior.means, prior.scales, strict=True)]
    if gx.sum() * gy.sum() <= 0:
        return uniform
    return (1 - FLOOR) * (gx / gx.sum())[:, None] * (gy / gy.sum())[None, :] + FLOOR * uniform


def source_validation(sources, threshold, across_ratios):
    """Leave one more face out and score only its trailing source validation segment."""
    analog_choices = [Choice(k, width, ratio) for k in K_VALUES for width in WIDTHS for ratio in across_ratios]
    pooled_choices = [Choice(0, width, ratio) for width in WIDTHS for ratio in across_ratios]
    choices = pooled_choices + analog_choices
    rows = []
    for held_source in sources:
        held_threshold = threshold_for(held_source) if threshold is None else threshold
        _, validation_days = days_split(held_source)
        fit = [(other, days_split(other)[0]) for other in sources if other.name != held_source.name]
        pools = {moving: SourcePool(fit, threshold, moving) for moving in (False, True)}
        available = available_fronts(held_source)
        context = features(held_source)
        uniform = physical_uniform(held_source.edges)
        loss = dict.fromkeys(choices, 0.0)
        n_events = 0
        for day, records in labeled_days(held_source, validation_days, threshold).items():
            moving = bool(available[day] and pools[True].size)
            pool = pools[moving]
            cells = held_source.event_cells[records, :2]
            n_events += len(records)
            if not pool.size:
                const = -np.log(uniform[cells[:, 0], cells[:, 1]]).sum()
                for choice in loss:
                    loss[choice] += const
                continue
            project = Projection(held_source, day, pool, moving, uniform)
            ranked = pool.nearest(context[day])
            hists = {k: pool.neighborhood(ranked, k) for k in K_VALUES}
            for choice in choices:
                density = (pool.smooth(hists[choice.neighbors], choice, adaptive=True)[0] if choice.neighbors
                           else pool.pooled_density(choice))
                loss[choice] -= np.log(project.at_events(density, cells)).sum()
        for choice in choices:
            rows.append({"inner_held_face": held_source.name, "threshold_j": held_threshold, "events": n_events, "neighbors": choice.neighbors,
                         "kernel_width_m": choice.width, "across_ratio": choice.across_ratio, "nll_sum": loss[choice]})
    table = pd.DataFrame(rows)
    by_choice = table.groupby(["neighbors", "kernel_width_m", "across_ratio"])[["nll_sum", "events"]].sum().reset_index()
    if not by_choice.events.iloc[0]:
        return Choice(0, 72.0), Choice(64, 72.0), table
    by_choice["nll_per_event"] = by_choice.nll_sum / by_choice.events
    by_choice = by_choice.sort_values(["nll_per_event", "kernel_width_m", "neighbors"])
    pooled = by_choice.loc[by_choice.neighbors.eq(0)].iloc[0]
    analog = by_choice.loc[by_choice.neighbors.gt(0)].iloc[0]
    return (Choice(0, float(pooled.kernel_width_m), float(pooled.across_ratio)),
            Choice(int(analog.neighbors), float(analog.kernel_width_m), float(analog.across_ratio)), table)


def top_region(field, site):
    dx, dy = (np.diff(edge) for edge in site.edges)
    area = dx[:, None] * dy[None, :]
    ranks = np.argsort(-(field / area).ravel(), kind="stable")
    chosen = ranks[:np.searchsorted(np.cumsum(area.ravel()[ranks]), 0.05 * area.sum()) + 1]
    included = np.zeros(field.size, dtype=bool)
    included[chosen] = True
    mask = included.reshape(field.shape)
    components, _ = label(mask)
    distribution = np.bincount(components.ravel(), weights=area.ravel())[1:]
    major = components == (1 + distribution.argmax())
    framed = np.pad(major.astype(np.int8), 1)
    perimeter = ((np.abs(np.diff(framed, axis=0))[:, 1:-1] @ dy).sum()
                 + (np.abs(np.diff(framed, axis=1))[1:-1, :].T @ dx).sum())
    return {"components_ge_100m2": int((distribution >= 100).sum()),
            "largest_component_share": float(distribution.max() / distribution.sum()),
            "largest_component_grid_compactness": float(4 * np.pi * distribution.max() / perimeter ** 2),
            "top_area_m2": float(distribution.sum()), "mass_in_top_5pct_area": float(field[mask].sum())}


def showcase_days(site, threshold):
    """Calendar snapshots, plus the first evaluable event day for illustration."""
    eligible = np.flatnonzero(site.eligible)
    fixed = np.flatnonzero(np.asarray(site.dates) == CASES[site.name])
    quartiles = eligible[np.rint(np.array([0.25, 0.5, 0.75]) * (len(eligible) - 1)).astype(int)]
    dates_with_events = np.setdiff1d(list(labeled_days(site, site.eligible, threshold)), fixed)
    return np.unique(np.r_[quartiles, fixed, dates_with_events[:1]]).astype(int), str(CASES[site.name])


def case_maps(site, day, threshold, prediction, rate):
    keep = (site.event_day == day) & (site.event_energy >= threshold)
    x, y = site.edges
    known = available_fronts(site)[day]
    _, _, low, high = site.panel_bounds
    if known:
        low, high = site.y_center[day] + np.array([-0.5, 0.5]) * site.y_width[day]
    record = {"date": np.asarray(site.dates[day]), "site": np.asarray(site.name), "threshold_j": np.asarray(threshold),
              "x_edges": x, "y_edges": y,
              "face_x": np.asarray(site.face_x[day]), "face_y_bounds": np.array([low, high]),
              "observed_xy": site.event_xy[keep]}
    for arm, field in prediction.items():
        record[f"{arm}_xy"] = field
        record[f"{arm}_expected_count"] = np.asarray(rate)
        record[f"{arm}_prob_any_xy"] = -np.expm1(-rate * field)
    return record


def run(target, sources, output, metrics, across_ratios):
    target_threshold = threshold_for(target)
    fold = output / target.name
    cases = fold / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    pooled, analog, validation = source_validation(sources, None, across_ratios)
    validation.to_csv(fold / "source_validation.csv", index=False)
    full = [(source, source.eligible) for source in sources]
    pools = {moving: SourcePool(full, None, moving) for moving in (False, True)}
    priors = source_priors(full)
    count_model = source_count_model(full)
    engineering = engineering_inputs(target)
    context = features(engineering)
    rates = count_model.forecast(context)
    available = available_fronts(engineering)
    uniform = physical_uniform(engineering.edges)
    showcase, example_date = showcase_days(target, target_threshold)
    evaluation_dates = np.flatnonzero(target.eligible)
    season_sample = set(evaluation_dates[np.rint(np.linspace(0, len(evaluation_dates) - 1, 25)).astype(int)])
    morphology_dates = season_sample | set(showcase)
    morphology = []
    for day in evaluation_dates:
        moving = bool(available[day] and pools[True].size)
        pool = pools[moving]
        baseline = prior_field(engineering, day, priors, bool(available[day] and priors[1] is not None), uniform)
        rate = float(rates[day])
        fields = {"gaussian": baseline, "pooled_kde": uniform, "analog_kde": uniform}
        if pool.size:
            project = Projection(engineering, day, pool, moving, uniform)
            ranked = pool.nearest(context[day])
            density, adaptive_factor = pool.smooth(pool.neighborhood(ranked, analog.neighbors), analog, adaptive=True)
            fields["pooled_kde"] = project.field(pool.pooled_density(pooled))
            fields["analog_kde"] = project.field(density)
        else:
            adaptive_factor = np.nan
        for arm, field in fields.items():
            metrics.score(target, day, arm, field, rate)
            if day in morphology_dates:
                morphology.append({"site": target.name, "date": target.dates[day], "model": arm, "cohort": "main",
                                   "threshold_j": target_threshold, "season_sample": day in season_sample,
                                   "front_available": bool(available[day]), **top_region(field, target),
                                   **shared_morphology(field, *target.edges)})
        if day in showcase:
            case = case_maps(target, day, target_threshold, fields, rate)
            case["analog_kernel_effective_m"] = np.asarray(analog.width * adaptive_factor)
            case["analog_across_kernel_effective_reference_m"] = np.asarray(analog.width * adaptive_factor * analog.across_ratio)
            date = str(target.dates[day])
            np.savez_compressed(cases / f"{date}.npz", **case)
            if date == example_date:
                np.savez_compressed(fold / "example.npz", **case)
    source_thresholds = {site.name: threshold_for(site) for site in sources}
    source_events = {site.name: int(np.count_nonzero(mask[site.event_day] & (site.event_energy >= source_thresholds[site.name])))
                     for site, mask in full}
    packet = {"target": target.name, "source_faces": [site.name for site in sources], "threshold_j": target_threshold,
              "source_thresholds_j": source_thresholds, "source_threshold_events": source_events,
              "pooled_kernel_m": pooled.width, "pooled_across_to_along_ratio": pooled.across_ratio,
              "analog_neighbors": analog.neighbors, "analog_kernel_m": analog.width, "analog_across_to_along_ratio": analog.across_ratio,
              "positive_source_days_static": pools[False].size, "positive_source_days_moving": pools[True].size,
              "target_days_with_front": int((available & target.eligible).sum()),
              "holdout_calibration": "Rotating one of the three source faces out for validation; test the held source's trailing 20% dates. The other two use their early 80% of engineering and event labels.",
              "inputs": "Lagged engineering advances and availability, panel progress/dimensions, age of engineering front. Past target events or model-generated events never enter a forecast.",
              "coordinate_registration": "Native signed X distance from the dated front (positive along increasing retreat chainage), centered Y divided by current width times 280 m. Missing front: centered panel-relative Y and X as normalized panel progress times 1500 m.",
              "bandwidth": "Nearest-day event weights and effective sample size adjust the base kernel by clip((100/n_eff)^(1/6),0.75,1.5) in the registered frame. Pooled KDE uses a fixed validated kernel and no daily similarity.",
              "rate": "Identical source-only engineering Poisson count forecast in all three arms; all spatial masses conditional on an event.",
              "distance_feature_weights": FEATURE_WEIGHTS.tolist(), "uniform_area_mass_fraction": FLOOR,
              "temporal_scope": "Descriptive whole-face transfer, allowing overlap with or later source dates than the outer target. Showcase dates are the previous fixed example, calendar quartiles, and the first eligible day with an observed threshold event distinct from that example. This last choice is only for plot display and depends on event occurrence, never checking model accuracy."}
    (fold / "frozen_source.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"E≥{target_threshold} | held out {target.name} | {len(evaluation_dates)} days | {analog.neighbors} days, {analog.width:g} m / lateral ratio {analog.across_ratio:g} | pooled {pooled.width:g} m / {pooled.across_ratio:g}", flush=True)
    return morphology


def directional_illustration(root, site):
    from geometry_data import load_geometry
    from report_plots import LABELS, draw_plate, match_xy, read_archive

    fixed = CASES[site.name]
    filename = Path("e5000") / site.name / "cases" / f"{fixed}.npz"
    normal = read_archive(root / filename)
    directional = read_archive(root / "directional" / filename)
    match_xy(normal, directional)
    normal.update(load_geometry(site).overlays)
    normal["directional_analog_kde_xy"] = directional["analog_kde_xy"]
    LABELS["directional_analog_kde"] = "相似工况 KDE（横向核更窄）"
    arms = ("gaussian", "analog_kde", "directional_analog_kde")
    path = root / "directional" / "6306_directional_comparison"
    caption = "6306 留面实验 · 横向核带宽与高密度区形状"
    records = draw_plate([(site.name, normal)], arms, 5000, path, caption)
    pd.DataFrame(records).to_csv(path.with_suffix(".csv"), index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--directional", action="store_true", help="Also validate narrower cross-panel kernels, in an independent output subdirectory")
    parser.add_argument("--plot-directional", action="store_true", help="Plot the matched 6306 example from the two finished runs")
    args = parser.parse_args()
    if args.plot_directional:
        directional_illustration(args.output or HERE / "analog", load_all(("6306",))["6306"])
        return
    sites = load_all()
    root = args.output or HERE / "fixed" / "analog"
    if args.directional:
        root /= "directional"
    across_ratios = (0.35, 0.6, 1.0) if args.directional else (1.0,)
    for name, target in sites.items():
        directory = root / name
        metrics = Evaluator(directory, threshold=threshold_for(target))
        morphology = run(target, [site for key, site in sites.items() if key != name], root, metrics, across_ratios)
        metrics.finish(reference="gaussian")
        pd.DataFrame(morphology).to_csv(directory / "morphology_sample.csv", index=False)


if __name__ == "__main__":
    main()
