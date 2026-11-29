"""Fit conservative energy marks over a frozen count-location probability field."""

from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from direct_energy_data import VIEWS, load_site
from predict import ROOT, write_json
from summarize_energy_spatial_comparison import score_one
from train_energy_spatial_head import BUDGETS, budget_hits, curve_records, factory, verify_anchor


OUTPUT = ROOT / "energy_optimization"
SITES = ("6306", "1208")
Z_BANDS = 5
STRENGTHS = (.125, .25, .5)
MIN_GAIN = .0005
GLOBAL_PSEUDOCOUNT = 20.
LOCAL_PSEUDOCOUNT = 6.
SMOOTH_XYZ_M = (100., 100., 35.)
MARK_QUANTILES = (.5, .85)
CAP_QUANTILE = .95


def train_events(site):
    rows = site.cohort.loc[site.cohort.split.eq("train"), "day"].to_numpy()
    used = np.isin(site.event_day, rows) & (site.event_energy_j >= site.threshold_j)
    return site.event_xyz[used], site.event_energy_j[used]


class PooledMarks:
    def __init__(self, site):
        self.site = site
        xyz, energy = train_events(site)
        self.cuts = np.quantile(energy, MARK_QUANTILES)
        self.cap = float(np.quantile(energy, CAP_QUANTILE))
        self.bands = len(self.cuts) + 1
        grades = self.grades(energy)
        sizes = np.bincount(grades, minlength=self.bands)
        if (sizes == 0).any():
            raise ValueError(f"Each fixed mark bin needs training observations for {site.name}")
        self.means = np.bincount(grades, weights=np.minimum(energy, self.cap)) / sizes
        self.prior = (sizes + .5) / (sizes.sum() + .5 * self.bands)
        z = site.edges_xyz[2]
        z_bands = np.linspace(z[0], z[-1], Z_BANDS + 1)
        z_group = np.minimum(np.searchsorted(z_bands, xyz[:, 2], side="right") - 1, Z_BANDS - 1)
        count_z = np.zeros((Z_BANDS, self.bands), dtype=float)
        np.add.at(count_z, (z_group, grades), 1.)
        p_z = (count_z + GLOBAL_PSEUDOCOUNT * self.prior) / (count_z.sum(axis=1, keepdims=True) + GLOBAL_PSEUDOCOUNT)
        overlap = np.minimum(z[1:, None], z_bands[None, 1:]) - np.maximum(z[:-1, None], z_bands[None, :-1])
        fractions = np.maximum(overlap, 0.) / np.diff(z)[:, None]
        np.testing.assert_allclose(fractions.sum(axis=1), 1., atol=1e-12, rtol=0.)
        height_ratio = (fractions @ (p_z @ self.means)) / (self.prior @ self.means)
        self.height = np.log(height_ratio).astype(np.float32)[:, None, None]
        spacing_zyx = np.array([np.median(np.diff(axis)) for axis in site.edges_xyz[::-1]])
        self.sigma_zyx = np.array(SMOOTH_XYZ_M[::-1]) / spacing_zyx

    def grades(self, energy):
        return np.searchsorted(self.cuts, energy, side="right")

    def recent(self, day):
        cells, energy = self.site.history_events(day.date, scope="target")
        grades = self.grades(energy)
        sizes = np.bincount(grades, minlength=self.bands)
        prior = (sizes + GLOBAL_PSEUDOCOUNT * self.prior) / (sizes.sum() + GLOBAL_PSEUDOCOUNT)
        regional_mean = float(prior @ self.means)
        planes = {}
        for view, axes in VIEWS.items():
            shape = self.site.view_shapes[view]
            sigma = self.sigma_zyx[list(axes)]
            # Set a single isolated kernel's peak to approximately one event.
            kernel_scale = 2. * np.pi * np.prod(sigma)
            index = tuple(cells[:, axes].T)
            counts = np.zeros(shape, dtype=np.float32)
            marks = np.zeros(shape, dtype=np.float32)
            np.add.at(counts, index, 1.)
            np.add.at(marks, index, self.means[grades])
            counts = gaussian_filter(counts, sigma, mode="constant", truncate=3.5) * kernel_scale
            marks = gaussian_filter(marks, sigma, mode="constant", truncate=3.5) * kernel_scale
            relative = (marks + LOCAL_PSEUDOCOUNT * regional_mean) / (counts + LOCAL_PSEUDOCOUNT) / regional_mean
            planes[view] = np.log(relative)
        recent = planes["XZ"][:, None, :] + planes["YZ"][:, :, None]
        recent += planes["XY"][None, :, :]
        recent /= 3.
        return recent

    def responses(self, day):
        recent = self.recent(day)
        return {"height_marks": self.height, "recent_marks": recent,
                "height_recent_marks": .5 * (self.height + recent)}


def candidate_nll(base, response, strength, cells, base_nll, work):
    np.multiply(response, np.float64(strength), out=work)
    np.exp(work, out=work)
    np.multiply(work, base, out=work)
    normalizer = work.sum(dtype=np.float64)
    event_response = response[cells[0], 0, 0] if response.shape[1:] == (1, 1) else response[cells]
    return base_nll - strength * event_response + np.log(normalizer)


def validate(adapter, site, marks):
    records, baselines = [], []
    work = np.empty(site.shape, dtype=np.float64)
    dates = site.cohort.loc[site.cohort.split.eq("validation") & site.cohort.n_cd.gt(0), "date"]
    for i, date in enumerate(dates, 1):
        day = site.day(date)
        base = adapter.prepare(date).fields().probability
        cells = tuple(day.targets_zyx.T)
        base_nll = -np.log(base[cells])
        for event_id, energy, nll in zip(day.event_ids, day.energy_j, base_nll, strict=True):
            baselines.append({"date": date, "event_id": event_id, "observed_j": energy, "mass_nll": nll})
        for name, response in marks.responses(day).items():
            for strength in STRENGTHS:
                nll = candidate_nll(base, response, strength, cells, base_nll, work)
                records.append({"date": date, "arm": name, "strength": strength, "energy_j": day.actual_j,
                                "energy_nll_gain_times_j": float(day.energy_j @ (base_nll - nll))})
        if i % 10 == 0 or i == len(dates):
            print(f"{site.name} hybrid validation {i}/{len(dates)}", flush=True)
    return pd.DataFrame(records), pd.DataFrame(baselines)


def select(validation):
    totals = validation.drop_duplicates("date").set_index("date").energy_j
    extremes = set(totals.nlargest(3).index)
    ranked = []
    for (arm, strength), rows in validation.groupby(["arm", "strength"], sort=False):
        loss = rows.energy_nll_gain_times_j.to_numpy()
        energy = rows.energy_j.to_numpy()
        keep = ~rows.date.isin(extremes).to_numpy()
        all_j = float(loss.sum() / energy.sum())
        equal_day = float(np.mean(loss / energy))
        trimmed_j = float(loss[keep].sum() / energy[keep].sum())
        # All three must be positive by more than floating-point noise.
        gains = (all_j, equal_day, trimmed_j)
        ranked.append({"arm": arm, "strength": float(strength), "validation_j_gain": all_j,
                       "validation_equal_day_gain": equal_day, "validation_ex_top3_days_gain": trimmed_j,
                       "min_validation_gain": min(gains), "passes_guard": min(gains) > MIN_GAIN})
    table = pd.DataFrame(ranked).sort_values(["min_validation_gain", "strength"], ascending=[False, True], kind="stable")
    active = table.iloc[0].to_dict()
    baseline = {"arm": "count_share", "strength": 0., "validation_j_gain": 0., "validation_equal_day_gain": 0.,
                "validation_ex_top3_days_gain": 0., "min_validation_gain": 0., "passes_guard": True}
    selected = active if active["passes_guard"] else baseline
    return table, baseline, selected, active, float(totals.loc[list(extremes)].sum() / totals.sum())


def adjusted(base, response, strength):
    mass = np.empty(base.shape, dtype=np.float64)
    np.multiply(response, np.float64(strength), out=mass)
    np.exp(mass, out=mass)
    np.multiply(mass, base, out=mass)
    mass /= mass.sum(dtype=np.float64)
    return mass


def evaluate(adapter, site, marks, selected, active):
    dx, dy, dz = map(np.diff, site.edges_xyz)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    rows = site.cohort.loc[site.cohort.split.eq("evaluation") & site.cohort.n_cd.gt(0)]
    events = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        day = site.day(row.date)
        field = adapter.prepare(day.date).fields()
        base = field.probability
        anchor_hits = budget_hits(base, day.targets_zyx, volume, site.name)
        verify_anchor(base, field.reference, day.targets_zyx, anchor_hits, adapter, day.date, day.event_ids)
        response = marks.responses(day)
        active_map = adjusted(base, response[active["arm"]], active["strength"])
        selected_map = active_map if selected["strength"] else base
        active_hits = budget_hits(active_map, day.targets_zyx, volume, site.name)
        cells = tuple(day.targets_zyx.T)
        for name, mass, hits in (("count_share", base, anchor_hits), ("guarded_marks", selected_map,
                                 active_hits if selected["strength"] else anchor_hits), ("active_marks_sensitivity", active_map, active_hits)):
            np.testing.assert_allclose(mass.sum(dtype=np.float64) * day.recent9_j, day.recent9_j, atol=1e-8, rtol=1e-12)
            events.append(curve_records(site.name, row, name, hits, mass[cells], day.energy_j,
                                        volume[cells], day.event_ids))
        if i % 15 == 0 or i == len(rows):
            print(f"{site.name} hybrid evaluation {i}/{len(rows)}", flush=True)
    return pd.concat(events, ignore_index=True)


def summarize(site, events):
    calendar = site.splits["evaluation"]
    scores = events.set_index(["date", "event_id"]).sort_index()
    anchor = scores[scores.model.eq("count_share")]
    largest_events = anchor.nlargest(3, "observed_j").index
    metrics, budgets = [], []
    for scope, keys in (("all", anchor.index), ("without_three_largest_events", anchor.index.difference(largest_events))):
        for model in scores.model.unique():
            subset = scores[scores.model.eq(model)].loc[keys]
            result, capture = score_one(subset, anchor.loc[keys], calendar, site.name, scope)
            metrics.append(result)
            budgets.extend(capture)
    return pd.DataFrame(metrics), pd.DataFrame(budgets)


def run(name, evaluation_only):
    folder = OUTPUT / f"hybrid_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    site = load_site(name)
    adapter = factory(name)
    if not all(np.array_equal(left, right) for left, right in zip(site.edges_xyz, adapter.edges_xyz, strict=True)):
        raise ValueError(f"Energy targets and archived count field differ in native grid for {name}")
    marks = PooledMarks(site)
    protocol = {"site": name, "grid_zyx": list(site.shape), "energy_threshold_j": site.threshold_j,
                "anchor": "same exact archived thesis-corrected count probability, with nine-day rolling daily energy held fixed",
                "mark_band_edges_j": [site.threshold_j, *marks.cuts.tolist()], "mark_cap_j": marks.cap,
                "train_mark_means_j": marks.means.tolist(), "train_mark_probs": marks.prior.tolist(),
                "height_bands": Z_BANDS, "global_pseudocount": GLOBAL_PSEUDOCOUNT, "local_pseudocount": LOCAL_PSEUDOCOUNT,
                "smoothing_xyz_m": list(SMOOTH_XYZ_M), "candidate_strengths": [0., *STRENGTHS],
                "validation_gate": f"pooled J, equal positive day and pooled J without the top 3 days gains all > {MIN_GAIN:g}",
                "budget_fractions": list(BUDGETS), "source_hashes": {**site.provenance, **adapter.archive.provenance},
                "status": "historical follow-up on previously studied splits; no evaluation labels used to choose an arm"}
    selection_path = folder / "selection.json"
    if evaluation_only:
        locked = json.loads(selection_path.read_text(encoding="utf-8"))
        if any(locked.get(key) != value for key, value in protocol.items()):
            raise ValueError(f"Hybrid validation lock no longer matches the frozen inputs for {name}")
        selected, active = locked["selected"], locked["active_sensitivity"]
        concentration = locked["largest_three_validation_dates_share_j"]
    else:
        validation, validation_baseline = validate(adapter, site, marks)
        candidates, baseline, selected, active, concentration = select(validation)
        validation.to_csv(folder / "validation_daily.csv", index=False)
        validation_baseline.to_csv(folder / "validation_baseline.csv", index=False)
        pd.concat([pd.DataFrame([baseline]), candidates], ignore_index=True).to_csv(folder / "validation_candidates.csv", index=False)
        write_json(selection_path, {**protocol, "largest_three_validation_dates_share_j": concentration,
                                    "selected": selected, "active_sensitivity": active})
    print(name, "locked", selected, "three largest days share", round(concentration, 3), flush=True)
    events = evaluate(adapter, site, marks, selected, active)
    events.to_csv(folder / "evaluation_events.csv", index=False)
    metrics, capture = summarize(site, events)
    metrics.to_csv(folder / "evaluation_metrics.csv", index=False)
    capture.to_csv(folder / "evaluation_capture.csv", index=False)
    print(metrics.loc[metrics.scope.eq("all"), ["model", "energy_nll_gain", "equal_day_nll_gain"]].to_string(index=False), flush=True)
    print(capture.loc[capture.scope.eq("all"), ["model", "volume_fraction", "energy_capture_gain", "events_hit"]].to_string(index=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=SITES, nargs="+")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    for site in args.only or SITES:
        run(site, args.evaluation_only)


if __name__ == "__main__":
    main()
