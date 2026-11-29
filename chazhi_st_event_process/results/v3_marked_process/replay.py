"""Train and score the locked midnight three-dimensional mark experiment."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammaln


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))

from activity import MarkModel, fit_activity
from catalog import load_site
from face import load_face
from generative import count_distribution, sample_catalog, select_shape
from kernels import KernelLibrary


SITES = {"6306": "strict", "1208": "primary"}
MODELS = ("direct_cd", "all_fixed", "all_dynamic", "matched_ab", "history9_ab", "energy_kernel", "unweighted_kernel")
PAIRS = (("all_dynamic", "all_fixed"), ("all_dynamic", "direct_cd"), ("all_dynamic", "matched_ab"),
         ("direct_cd", "matched_ab"), ("direct_cd", "history9_ab"), ("energy_kernel", "unweighted_kernel"))
BUDGETS = (0.01, 0.05)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock():
    record = json.loads((OUT / "protocol_lock.json").read_text(encoding="utf-8-sig"))
    if sha(OUT / record["protocol"]) != record["sha256"]:
        raise RuntimeError("The locked protocol has changed")
    return record


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serialize(path, record):
    def numpy_scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    path.write_text(json.dumps(record, default=numpy_scalar, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def count_loss(mu, n):
    return mu - n * np.log(mu) + gammaln(n + 1)


def coverage(field, cells, edges):
    dx, dy, dz = [np.diff(axis) for axis in edges]
    if not (np.allclose(dx, dx[0]) and np.allclose(dy, dy[0])):
        raise ValueError("Expected regular horizontal spacing")
    horizontal_area = dx[0] * dy[0]
    n_xyz = field.shape
    keys = np.ravel_multi_index(cells.T, n_xyz)
    if np.allclose(dz, dz[0]):
        flat = field.ravel()
        ranks = [1 + np.count_nonzero(flat > flat[key]) + np.count_nonzero(flat[:key] == flat[key]) for key in keys]
        limits = [math.floor(budget * flat.size) for budget in BUDGETS]
        return [(np.asarray(ranks) <= limit, limit / flat.size) for limit in limits]
    density = (field / dz.astype(field.dtype, copy=False)).ravel()
    volume = horizontal_area * np.prod(n_xyz[:2]) * dz.sum()
    # All thin cells plus the largest possible number of full-thickness cells.
    thick = dz.max()
    thin_cells = int(np.count_nonzero(~np.isclose(dz, thick))) * n_xyz[0] * n_xyz[1]
    needed = min(density.size, thin_cells + math.floor(BUDGETS[-1] * volume / (horizontal_area * thick)) + 1)
    rank_boundary = density.size - needed
    threshold = np.partition(density, rank_boundary)[rank_boundary]
    high = np.flatnonzero(density > threshold)
    tied = np.flatnonzero(density == threshold)[:needed - len(high)]
    shortlist = np.r_[high, tied]
    shortlist = shortlist[np.lexsort((shortlist, -density[shortlist]))]
    budget_volume = np.r_[0.0, np.cumsum(dz[shortlist % len(dz)] * horizontal_area)]
    answer = []
    for budget in BUDGETS:
        limit = np.searchsorted(budget_volume, budget * volume + 1e-8, side="right") - 1
        answer.append((np.isin(keys, shortlist[:limit]), budget_volume[limit] / volume))
    return answer


def day_scores(mu, mass, n, correction):
    if not (np.isfinite(mu) and mu > 0 and np.all(np.isfinite(mass)) and np.all(mass > 0)):
        raise ValueError("Invalid positive day mean or target mass")
    spatial = -np.log(mass)
    count = count_loss(mu, n)
    return count, spatial, count + spatial.sum() + correction


def summaries(groups, metrics):
    for (split, method), rows in sorted(groups.items()):
        record = {"split": split, "method": method, "n": len(rows)}
        for metric in metrics:
            available = [row[metric] for row in rows if row[metric] != ""]
            record[metric] = float(np.mean(available)) if available else ""
        yield record


def pair_summary(groups, pairs, metrics, event=False):
    rng = np.random.default_rng(63061208)
    for split in ("validation", "evaluation"):
        for name, ref in pairs:
            left, right = [sorted(groups[split, key], key=lambda row: (row["date"], row.get("event_id", "")))
                           for key in (name, ref)]
            match = ["date", "event_id"] if event else ["date"]
            if [tuple(row[key] for key in match) for row in left] != [tuple(row[key] for key in match) for row in right]:
                raise ValueError(f"Unpaired timestamps/events for {split}/{name}/{ref}")
            for metric in metrics:
                scores = [(a["date"], a[metric] - b[metric]) for a, b in zip(left, right)
                          if a[metric] != "" and b[metric] != ""]
                if not scores:
                    continue
                dates = [day for day, _ in scores]
                deltas = np.array([value for _, value in scores], dtype=float)
                ordinals = np.array([date.fromisoformat(day).toordinal() for day in dates])
                schemes = {"14_calendar_days": (ordinals - ordinals[0]) // 14,
                           "calendar_month": [day[:7] for day in dates]}
                for block, key in schemes.items():
                    _, indices = np.unique(key, return_inverse=True)
                    sizes = np.bincount(indices)
                    sums = np.bincount(indices, weights=deltas)
                    draws = rng.integers(len(sizes), size=(5000, len(sizes)))
                    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
                    lo, hi = np.quantile(boot, [0.025, 0.975]) if len(sizes) >= 4 else ("", "")
                    yield {"split": split, "method": name, "reference": ref, "metric": metric,
                           "n": len(scores), "block": block, "blocks": len(sizes),
                           "delta": deltas.mean(), "lo95": lo, "hi95": hi}


def new_example(path, day, site, components, h, mu_all, mu_cd, mark, finite_shape):
    rng = np.random.default_rng(3821)
    events, catalogues, audit = [], [], {}
    for name, shape in (("poisson", None), ("gamma_poisson", finite_shape)):
        tally = []
        for draw in range(2048):
            simulated = sample_catalog(rng, mu_all, components, h, site.edges, mark.energy_by_mark, shape)
            high = np.count_nonzero(simulated["high"])
            tally.append(high)
            if draw < 16:
                common = {"date": site.dates[day].isoformat(), "generator": name, "simulation_id": draw}
                catalogues.append({**common, "n_all_simulated": len(simulated), "n_cd_simulated": high})
                for event in simulated:
                    events.append({**common, **{field: event[field].item() for field in simulated.dtype.names}})
        total = np.asarray(tally)
        predicted = count_distribution(mu_cd, shape=shape)
        for truth, key in ((total == 0, "p0"), (total == 1, "p1"), (total >= 2, "p_ge2")):
            probability = float(predicted[key])
            allowance = 5 * np.sqrt(probability * (1 - probability) / len(total)) + 0.005
            if abs(truth.mean() - probability) > allowance:
                raise ValueError(f"Simulated {name} {key} does not match the analytic law")
        audit[name] = {"n_catalogues": len(total), "analytic_mu_cd": mu_cd, "simulation_mean_cd": float(total.mean()),
                       "analytic_p_ge2": float(predicted["p_ge2"]), "simulation_p_ge2": float((total >= 2).mean()),
                       "analytic_p0": float(predicted["p0"]), "simulation_p0": float((total == 0).mean())}
    write_csv(path / "simulated_catalogues.csv", catalogues)
    if events:
        write_csv(path / "simulated_events.csv", events)
    return audit


def site_run(name, protocol, skip_volume=False):
    path = OUT / name
    path.mkdir(exist_ok=True)
    site = load_site(name)
    eligibility = getattr(site, SITES[name])
    train, validation, evaluation = [eligibility & (site.split == split) for split in ("train", "validation", "evaluation")]
    face, face_audit = load_face(site)
    rates, observed, rate_audit = fit_activity(site, face, train, validation)
    mark = MarkModel(site, face, observed, train, validation)
    kernels = KernelLibrary(site, train)
    spatial_options = {group: kernels.choose(group, validation, target) for group, target in
                       (("CD", "CD"), ("AB", "CD"), ("all", "all"))}
    print(f"{name}: trained and validation-locked count, mark, and XYZ kernel models", flush=True)

    targets = np.flatnonzero(validation | evaluation)
    examples = int(np.flatnonzero(evaluation)[0])
    fixed = mark.fixed
    dynamic_mu = np.full(len(site.dates), np.nan)
    day_start = np.searchsorted(site.times, np.arange(len(site.dates) + 1))
    daily, event_rows, mark_rows, population_days = [], [], [], []
    example = None
    dynamic_space_offset = np.full(len(site.dates), np.nan)
    for position, day in enumerate(targets):
        meta = {"split": site.split[day], "date": site.dates[day].isoformat()}
        a, b = day_start[day:day + 2]
        ordered = np.arange(a, b)
        cd = site.energy_j[ordered] >= 1e4
        all_cells = site.voxels[ordered]
        target_cells = all_cells[cd]
        n = len(target_cells)
        count_per_cell = Counter(map(tuple, target_cells))
        correction = float(gammaln(np.array(list(count_per_cell.values()), dtype=int) + 1).sum() - gammaln(n + 1))
        h = mark.grid(day)
        components = {key: kernels.components(day, key, spatial_options[key][0]) for key in spatial_options}
        energy = kernels.components(day, "energy", spatial_options["all"][0])
        high_factor = components["all"].integrate_xz(h)
        if not 0.0 < high_factor < 1.0:
            raise ValueError("Expected finite high-energy thinning fraction")
        dynamic_mu[day] = rates["all"][day] * high_factor
        all_spatial = components["all"].at_cells(all_cells)
        probabilities = {key: components[key].at_cells(target_cells) for key in ("CD", "AB")}
        probabilities["all"] = all_spatial[cd]
        probabilities["energy"] = energy.at_cells(target_cells)
        mark_probability = h[all_cells[:, 0], all_cells[:, 2]]
        probabilities["dynamic"] = probabilities["all"] * mark_probability[cd] / high_factor
        models = {
            "direct_cd": (rates["cd"][day], "CD"), "all_fixed": (rates["all"][day] * fixed, "all"),
            "all_dynamic": (dynamic_mu[day], "dynamic"), "matched_ab": (rates["cd"][day], "AB"),
            "history9_ab": (rates["history9"][day], "AB"), "energy_kernel": (rates["cd"][day], "energy"),
            "unweighted_kernel": (rates["cd"][day], "all"),
        }
        tight = {}
        require_volumes = not skip_volume and evaluation[day] and n > 0
        if require_volumes or day == examples:
            field = components["all"].density_field()
            if require_volumes:
                tight["all"] = coverage(field, target_cells, site.edges)
            field *= h[:, None, :].astype(field.dtype, copy=False)
            field /= high_factor
            if require_volumes:
                tight["dynamic"] = coverage(field, target_cells, site.edges)
            if day == examples:
                np.testing.assert_allclose(field.sum(dtype=np.float64), 1, atol=2e-7, rtol=0)
                np.testing.assert_allclose(field[tuple(target_cells.T)], probabilities["dynamic"], atol=1e-11, rtol=2e-5)
                np.savez_compressed(path / "example_xyz.npz", date=meta["date"], p_xyz=field.astype(np.float32),
                                    x_edges_m=site.edges[0], y_edges_m=site.edges[1], z_edges_m=site.edges[2],
                                    mu_cd=dynamic_mu[day], mu_all=rates["all"][day])
                example = day, components["all"], h
            del field
        if require_volumes:
            for key in ("CD", "AB", "energy"):
                source = energy if key == "energy" else components[key]
                tight[key] = coverage(source.density_field(), target_cells, site.edges)
        for method, (mu, kernel) in models.items():
            count, spatial, joint = day_scores(mu, probabilities[kernel], n, correction)
            if method == "all_dynamic":
                dynamic_space_offset[day] = spatial.sum() + correction
            hits, realized = ([tip[0] for tip in tight[kernel]], [tip[1] for tip in tight[kernel]]) if kernel in tight else (
                [[""] * n, [""] * n], ["", ""])
            daily.append({**meta, "method": method, "n_cd": n, "mu_cd": mu, "count_nll": count,
                          "spatial_nll_sum": spatial.sum(), "factorial_correction": correction, "joint_nll": joint,
                          "realized_volume_1": realized[0], "realized_volume_5": realized[1]})
            for i, (event_index, xyz) in enumerate(zip(ordered[cd], target_cells)):
                event_rows.append({**meta, "method": method, "event_id": site.event_ids[event_index],
                                   "ix": xyz[0], "iy": xyz[1], "iz": xyz[2], "spatial_nll": spatial[i],
                                   "hit_1": int(hits[0][i]) if hits[0][i] != "" else "",
                                   "hit_5": int(hits[1][i]) if hits[1][i] != "" else ""})
        for i, event_index in enumerate(ordered):
            target = int(cd[i])
            for label, p in (("all_fixed", fixed), ("all_dynamic", mark_probability[i])):
                loss = -np.log(p) if target else -np.log1p(-p)
                mark_rows.append({**meta, "method": label, "event_id": site.event_ids[event_index],
                                  "high": target, "p_high_given_cell": p, "mark_nll": loss, "mark_brier": (p - target)**2})
        population_days.append({**meta, "n_all_catalogue": b - a, "n_cd": n, "mu_all": rates["all"][day],
                                "all_count_nll": count_loss(rates["all"][day], b - a),
                                "all_spatial_nll_sum": -np.log(all_spatial).sum(), "fixed_fraction": fixed,
                                "dynamic_integrated_fraction": high_factor, "d2_face_x_m": face[day] if np.isfinite(face[day]) else ""})
        if (position + 1) % 75 == 0:
            print(f"{name}: scored {position + 1}/{len(targets)} common dates", flush=True)

    selected, dispersion = select_shape(dynamic_mu, observed["cd"], validation)
    finite = dispersion["selected_finite_shape"]
    distribution_rows = []
    for label, shape in (("poisson", None), ("gamma_poisson", finite)):
        scores = count_distribution(dynamic_mu[targets], observed["cd"][targets], shape)
        for j, day in enumerate(targets):
            n = observed["cd"][day]
            distribution_rows.append({"split": site.split[day], "date": site.dates[day].isoformat(), "method": label,
                                      "shape": shape, "n": n, "mu_cd": dynamic_mu[day], "observed_zero": int(n == 0),
                                      "observed_one": int(n == 1), "observed_ge2": int(n >= 2), "observed_any": int(n >= 1),
                                      "joint_nll": scores["count_nll"][j] + dynamic_space_offset[day],
                                      **{key: value[j] for key, value in scores.items()}})
    example_day, example_components, example_h = example
    simulation = new_example(path, example_day, site, example_components, example_h,
                             rates["all"][example_day], dynamic_mu[example_day], mark, finite)
    coverage_dates = []
    for i, day in enumerate(site.dates):
        coverage_dates.append({"date": day.isoformat(), "split": site.split[i], "eligible": int(eligibility[i]),
                               "observe_proxy": int(site.observed[i]), "target_ok": int(site.target_ok[i]),
                               "n_all_catalogue": observed["all"][i], "n_cd": observed["cd"][i],
                               "d2_face_observed": int(np.isfinite(face[i]))})
    blocks = {
        "daily": (daily, ("mu_cd", "n_cd", "count_nll", "joint_nll", "realized_volume_1", "realized_volume_5"),
                  PAIRS, ("count_nll", "joint_nll"), False),
        "event": (event_rows, ("spatial_nll", "hit_1", "hit_5"), PAIRS, ("spatial_nll", "hit_1", "hit_5"), True),
        "mark": (mark_rows, ("high", "p_high_given_cell", "mark_nll", "mark_brier"),
                 (("all_dynamic", "all_fixed"),), ("mark_nll", "mark_brier"), True),
        "generative": (distribution_rows, ("mu_cd", "observed_zero", "observed_one", "observed_ge2", "observed_any",
                                             "p0", "p1", "p_ge2", "p_any", "count_nll", "three_class_nll", "brier_any",
                                             "brier_zero", "brier_one", "brier_multi", "brier_three_class", "joint_nll"),
                       (("gamma_poisson", "poisson"),),
                       ("count_nll", "three_class_nll", "brier_any", "brier_three_class", "joint_nll"), False),
    }
    for label, (records, metrics, pairs, pair_metrics, event) in blocks.items():
        groups = defaultdict(list)
        for row in records:
            groups[row["split"], row["method"]].append(row)
        write_csv(path / f"{label}_scores.csv", records)
        write_csv(path / f"{label}_summary.csv", list(summaries(groups, metrics)))
        write_csv(path / f"{label}_pairs.csv", list(pair_summary(groups, pairs, pair_metrics, event)))
    write_csv(path / "cohort.csv", coverage_dates)
    write_csv(path / "activity_days.csv", population_days)
    split_info = {}
    for key, mask in (("train", train), ("validation", validation), ("evaluation", evaluation)):
        split_info[key] = {"days": mask.sum(), "all_events": observed["all"][mask].sum(),
                           "cd_events": observed["cd"][mask].sum(), "known_face": np.sum(mask & np.isfinite(face))}
    serialize(path / "run_audit.json", {
        "site": name, "cohort": SITES[name], "protocol_lock": protocol, "split": split_info,
        "source_hashes": site.source_hashes, "face": face_audit, "activity_rate": rate_audit, "mark": mark.info,
        "spatial": {key: meta for key, (_, meta) in spatial_options.items()}, "dispersion": dispersion,
        "selected_with_poisson_limit": selected, "example": site.dates[example_day].isoformat(),
        "example_simulation": simulation, "volumes_run": not skip_volume,
        "code_sha256": {file.relative_to(ROOT).as_posix(): sha(file) for file in
                        [*_local_sources(), ROOT / "catalog.py", ROOT / "temporal.py", ROOT / "spatial.py"]},
    })
    print(f"{name}: wrote all scored tables to {path}", flush=True)


def _local_sources():
    return list(OUT.glob("*.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES)
    parser.add_argument("--skip-volume", action="store_true", help="Skip costly event-day ranking for a development run")
    args = parser.parse_args()
    protocol = lock()
    for site in ((args.site,) if args.site else SITES):
        site_run(site, protocol, args.skip_volume)


if __name__ == "__main__":
    main()
