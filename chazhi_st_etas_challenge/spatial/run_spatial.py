"""Fit and evaluate a marked three-dimensional ETAS on the v5 replay support."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
import torch

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parents[1]
ROUTE = PROJECTS / "chazhi_st_event_process"
sys.path[:0] = [str(ROUTE), str(ROUTE / "results/v5_end_to_end"), str(ROUTE / "results/v3_marked_process")]
from catalog import load_site, read_csv
from face import load_face
from windows import load_windows


LOOKBACK = 9.0
THRESHOLD = 10_000.0
BUDGETS = (0.01, 0.025)
METHODS = ("etas_xyz_direct", "etas_xyz_cascade", "etas_xyz_background")
PROTOCOL = HERE / "protocol.md"


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cauchy_cdf(s):
    return 0.5 + np.arctan(s) / np.pi


def axis_mass(edge, center, width):
    return normalized_band(edge[:-1], edge[1:], edge, np.asarray(center)[..., None], width)


def normalized_band(low, high, edge, center, width):
    # Subtracting arctangents preserves precision in distant tails.
    aperture = np.arctan((edge[-1] - center) / width) - np.arctan((edge[0] - center) / width)
    return (np.arctan((high - center) / width) - np.arctan((low - center) / width)) / aperture


def g_cdf(lag, c, p):
    lag = np.clip(lag, 0.0, LOOKBACK)
    denom = -np.expm1((1.0 - p) * np.log1p(LOOKBACK / c))
    return -np.expm1((1.0 - p) * np.log1p(lag / c)) / denom


def g_density(lag, c, p):
    denom = -np.expm1((1.0 - p) * np.log1p(LOOKBACK / c))
    return (p - 1.0) / c / denom * np.exp(-p * np.log1p(lag / c))


def g_inverse(uniform, c, p):
    denom = -np.expm1((1.0 - p) * np.log1p(LOOKBACK / c))
    return c * np.expm1(np.log1p(-uniform * denom) / (1.0 - p))


@dataclass(frozen=True)
class Estimate:
    threshold_j: float
    bandwidth_xy_m: float
    bandwidth_z_m: float
    log_background: float
    advance_effect: float
    branching: float
    c_days: float
    p: float
    alpha_per_log10_energy: float
    mark_mean_factor: float
    train_nll: float
    gradient_norm: float
    fit_success: bool
    validation_nll: float

    @property
    def width(self):
        return (self.bandwidth_xy_m, self.bandwidth_xy_m, self.bandwidth_z_m)


class SiteModel:
    def __init__(self, site, threshold):
        self.site = site
        self.threshold = threshold
        self.face, self.face_audit = load_face(site)
        keep = site.energy_j >= threshold
        self.times = site.times[keep]
        self.days = self.times.astype(int)
        self.xyz = site.xyz[keep]
        self.voxels = site.voxels[keep]
        self.log_marks = np.log10(site.energy_j[keep] / threshold)
        self.train_days = np.flatnonzero(site.strict & (site.split == "train"))
        self.train_ids = np.flatnonzero(np.isin(self.days, self.train_days))
        self.q_high = float(np.mean(site.energy_j[keep][self.train_ids] >= THRESHOLD))
        train_xyz = self.xyz[self.train_ids]
        train_face = self.face[self.days[self.train_ids]]
        self.offset = train_xyz[np.isfinite(train_face), 0] - train_face[np.isfinite(train_face)]
        spreads = (90.0, 55.0, 35.0)
        self.absolute_axes = tuple(
            axis_mass(edge, coords, width).mean(axis=0)
            for edge, coords, width in zip(site.edges, train_xyz.T, spreads, strict=True)
        )
        self.uniform_axes = tuple(np.diff(edge) / (edge[-1] - edge[0]) for edge in site.edges)
        advance = np.log1p(site.mining[:, 1])
        train_advance = advance[self.train_days]
        self.advance_center = float(np.nanmedian(train_advance)) if np.isfinite(train_advance).any() else 0.0
        self.advance_scale = max(float(np.nanstd(train_advance)) if np.isfinite(train_advance).any() else 0.0, 0.1)
        self.advance = np.clip(
            (np.where(np.isfinite(advance), advance, self.advance_center) - self.advance_center) / self.advance_scale,
            -3.0, 3.0,
        )
        self._train_setup()

    @lru_cache(maxsize=600)
    def background_axes(self, day):
        x, y, z = self.absolute_axes
        if len(self.offset) and np.isfinite(self.face[day]):
            normalized = axis_mass(self.site.edges[0], self.face[day] + self.offset, 65.0).mean(axis=0)
            x = 0.30 * x + 0.70 * normalized
        return tuple(0.95 * learned + 0.05 * uniform
                     for learned, uniform in zip((x, y, z), self.uniform_axes, strict=True))

    def background_mass(self, day, voxels):
        return np.prod([axis[voxels[:, dim]] for dim, axis in enumerate(self.background_axes(day))], axis=0)

    def _train_setup(self):
        times = self.times
        lo = np.searchsorted(times, times[self.train_ids] - LOOKBACK)
        hi = np.searchsorted(times, times[self.train_ids])
        self.train_child = np.repeat(np.arange(len(self.train_ids)), hi - lo)
        self.train_parent = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
        self.train_delay = times[self.train_ids[self.train_child]] - times[self.train_parent]
        self.train_child_voxel = self.voxels[self.train_ids[self.train_child]]
        self.train_bg_mass = np.empty(len(self.train_ids))
        for day in self.train_days:
            mask = self.days[self.train_ids] == day
            self.train_bg_mass[mask] = self.background_mass(day, self.voxels[self.train_ids[mask]])
        lo = np.searchsorted(times, self.train_days - LOOKBACK)
        hi = np.searchsorted(times, self.train_days + 1)
        self.exposed_parent = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)])
        exposure_day = np.repeat(self.train_days, hi - lo)
        lag_start = exposure_day - times[self.exposed_parent]
        self.exposed_low = np.clip(lag_start, 0.0, LOOKBACK)
        self.exposed_high = np.clip(lag_start + 1.0, 0.0, LOOKBACK)

    def fit(self, width_xy, width_z, validation_events):
        width = (width_xy, width_xy, width_z)
        pair_mass = np.ones(len(self.train_parent))
        for dim, (edge, scale) in enumerate(zip(self.site.edges, width, strict=True)):
            cell = self.train_child_voxel[:, dim]
            pair_mass *= normalized_band(edge[cell], edge[cell + 1], edge, self.xyz[self.train_parent, dim], scale)
        at_events = self.advance[self.days[self.train_ids]]
        at_exposure = self.advance[self.train_days]

        def nll(theta):
            background, mining, eta, log_c, p, alpha = theta
            c = np.exp(log_c)
            mark = np.exp(alpha * self.log_marks)
            mark /= mark[self.train_ids].mean()
            contributions = eta * pair_mass * mark[self.train_parent] * g_density(self.train_delay, c, p)
            local_trigger = np.bincount(self.train_child, weights=contributions, minlength=len(self.train_ids))
            event_rate = np.exp(background + mining * at_events) * self.train_bg_mass + local_trigger
            trigger_exposure = g_cdf(self.exposed_high, c, p) - g_cdf(self.exposed_low, c, p)
            exposure = np.exp(background + mining * at_exposure).sum()
            exposure += eta * np.dot(mark[self.exposed_parent], trigger_exposure)
            penalty = 2.0 * mining**2 + 0.01 * alpha**2
            return (exposure - np.log(event_rate).sum() + penalty) / len(self.train_ids)

        mean = len(self.train_ids) / len(self.train_days)
        initial = [np.log(mean * 0.65), 0.15, 0.35, np.log(0.05), 1.25, 0.35]
        bounds = [(-8, 6), (-2, 2), (0.0, 0.88), (np.log(0.003), np.log(2.0)), (1.02, 2.8), (0.0, 1.6)]
        fit = minimize(nll, initial, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 95, "ftol": 3e-9})
        if not fit.success or not np.isfinite(fit.fun):
            raise RuntimeError(f"Spatial fit failed {self.site.name}/{self.threshold}/{width}: {fit.message}")
        log_bg, mining, eta, log_c, p, alpha = fit.x.tolist()
        mean_factor = float(np.exp(alpha * self.log_marks[self.train_ids]).mean())
        params = [self.threshold, width_xy, width_z, log_bg, mining, eta, float(np.exp(log_c)),
                  p, alpha, mean_factor, float(fit.fun), float(np.linalg.norm(fit.jac)), bool(fit.success)]
        estimate = Estimate(*params, validation_nll=0.0)
        mass = []
        for day, voxels in validation_events.items():
            expectation = self.components(day, estimate)
            mass.extend(self.score_cells(day, voxels, estimate, expectation))
        return Estimate(*params, validation_nll=float(-np.log(mass).mean()))

    def components(self, day, est):
        recent = slice(np.searchsorted(self.times, day - LOOKBACK), np.searchsorted(self.times, day))
        parent_lag = day - self.times[recent]
        mean_bg = np.exp(est.log_background + est.advance_effect * self.advance[day])
        factors = np.exp(est.alpha_per_log10_energy * self.log_marks[recent]) / est.mark_mean_factor
        weights = est.branching * factors * (
            g_cdf(parent_lag + 1.0, est.c_days, est.p) - g_cdf(parent_lag, est.c_days, est.p)
        )
        return float(mean_bg), self.xyz[recent], weights, parent_lag

    def score_cells(self, day, cells, est, components):
        bg, xyz, weight, _ = components
        bg_mass = bg * self.background_mass(day, cells)
        for start in range(0, len(weight), 3000):
            pos = xyz[start:start + 3000]
            probability = np.ones((len(pos), len(cells)))
            for dim, (edge, width) in enumerate(zip(self.site.edges, est.width, strict=True)):
                index = cells[:, dim]
                probability *= normalized_band(edge[index], edge[index + 1], edge, pos[:, dim, None], width)
            bg_mass += weight[start:start + 3000] @ probability
        return bg_mass / (bg + weight.sum())

    def cascade(self, day, est, direct, draw_count, seed):
        bg, old_xyz, weights, lag = direct
        rng = np.random.default_rng(seed)
        width = np.asarray(est.width)
        box = np.array([(axis[0], axis[-1]) for axis in self.site.edges])
        n_bg = rng.poisson(draw_count * bg)
        immigrant_xyz = np.column_stack([
            rng.uniform(edge[index], edge[index + 1])
            for edge, probability in zip(self.site.edges, self.background_axes(day), strict=True)
            for index in [rng.choice(len(probability), n_bg, p=probability)]
        ])
        bg_time = rng.random(n_bg)

        def sample_direct_children(parent, start, end):
            flo, fhi = g_cdf(start, est.c_days, est.p), g_cdf(end, est.c_days, est.p)
            offspring_lag = g_inverse(rng.uniform(flo, fhi), est.c_days, est.p)
            low = cauchy_cdf((box[:, 0] - parent) / width)
            high = cauchy_cdf((box[:, 1] - parent) / width)
            xyzh = parent + width * np.tan(np.pi * (rng.uniform(low, high) - 0.5))
            return offspring_lag, xyzh

        roots = np.repeat(np.arange(len(lag)), rng.poisson(draw_count * weights))
        triggered_lag, first_xyz = sample_direct_children(old_xyz[roots], lag[roots], lag[roots] + 1.0)
        future_time = np.r_[bg_time, triggered_lag - lag[roots]]
        future_time = np.clip(future_time, 0.0, np.nextafter(1.0, 0.0))
        future_xyz = np.vstack([immigrant_xyz, first_xyz])
        positions, contribution = [], []
        people = len(future_time)
        train_marks = self.log_marks[self.train_ids]
        depth = 0
        while len(future_time):
            mark = rng.choice(train_marks, len(future_time))
            production = np.exp(est.alpha_per_log10_energy * mark) / est.mark_mean_factor
            expected = est.branching * production * g_cdf(1.0 - future_time, est.c_days, est.p)
            if np.any(expected):
                positions.append(future_xyz)
                contribution.append(expected / draw_count)
            children = np.repeat(np.arange(len(future_time)), rng.poisson(expected))
            wait, future_xyz = sample_direct_children(
                future_xyz[children], np.zeros(len(children)), 1.0 - future_time[children]
            )
            future_time = future_time[children] + wait
            people += len(children)
            depth += 1
            if people > 400_000 or depth > 150:
                raise RuntimeError("Spatial ETAS forecast exceeded its simulation guard")
        extra_xyz = np.vstack(positions) if positions else np.empty((0, 3))
        extra_mean = np.concatenate(contribution) if contribution else np.empty(0)
        return (bg, np.vstack([old_xyz, extra_xyz]), np.r_[weights, extra_mean], lag), {
            "simulated_future_events": people,
            "max_generation_depth": depth,
            "extra_expected_events": float(extra_mean.sum()),
        }


def make_field(model, day, est, components, device):
    bg, xyz, weights, _ = components
    ax, ay, az = [torch.as_tensor(axis, device=device, dtype=torch.float32) for axis in model.background_axes(day)]
    field = bg * az[:, None, None] * ay[None, :, None] * ax[None, None, :]
    flat = field.reshape(len(az), -1)
    for start in range(0, len(xyz), 160):
        centers = xyz[start:start + 160]
        weight = weights[start:start + 160]
        mx, my, mz = (
            torch.as_tensor(axis_mass(edge, pos, width), dtype=torch.float32, device=device)
            for edge, pos, width in zip(model.site.edges, centers.T, est.width, strict=True)
        )
        left = (my[:, :, None] * mx[:, None, :]).flatten(1)
        right = mz.T * torch.as_tensor(weight, dtype=torch.float32, device=device)
        flat.addmm_(right, left)
    field /= bg + weights.sum()
    if not torch.isclose(field.sum(), torch.ones((), device=device), atol=2e-6, rtol=0):
        raise ValueError("Spatial field does not sum to one")
    return field


def budget_hits(field, cells, volumes_by_z, site_name):
    z, y, x = field.shape
    n_xy = x * y
    flat = cells[:, 2] * n_xy + cells[:, 1] * x + cells[:, 0]
    density = (field / volumes_by_z[:, None, None]).flatten()
    device = field.device
    included = []
    realized = []
    if site_name == "6306":
        _, order = torch.sort(density, descending=True, stable=True)
        cum = torch.cumsum(volumes_by_z[order // n_xy], dim=0)
        total = volumes_by_z.sum() * n_xy
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=device)
        target_rank = rank[torch.as_tensor(flat, device=device)]
        for budget in BUDGETS:
            last = torch.searchsorted(cum, budget * total).item()
            included.append((target_rank <= last).cpu().numpy())
            realized.append(float(cum[last] / total))
        rule = "first_crossing_zyx"
    else:
        if not torch.all(volumes_by_z == volumes_by_z[0]):
            raise ValueError("Equal cell volume required by 1208 budget rule")
        flat_ranks = []
        for index in flat:
            value = density[int(index)]
            better = torch.count_nonzero(density > value)
            prior_ties = torch.count_nonzero(density[:int(index)] == value)
            flat_ranks.append(int(better + prior_ties))
        compound_ranks = np.asarray(flat_ranks)
        for budget in BUDGETS:
            n_inside = int(len(density) * budget)
            included.append(compound_ranks < n_inside)
            realized.append(n_inside / len(density))
        rule = "complete_cells_zyx"
    return included, realized, rule


def validation_targets(site):
    indices = np.flatnonzero((site.energy_j >= THRESHOLD) & (site.split == "validation")[site.times.astype(int)]
                             & site.strict[site.times.astype(int)])
    days = site.times[indices].astype(int)
    return {day: site.voxels[indices[days == day]] for day in np.unique(days)}


def estimate_site(site, output):
    targets = validation_targets(site)
    models, candidates = {}, []
    for threshold in (1000.0, THRESHOLD):
        model = SiteModel(site, threshold)
        models[threshold] = model
        for xy in (10.0, 25.0, 50.0, 100.0, 200.0):
            for ratio in (0.5, 1.0):
                choice = model.fit(xy, xy * ratio, targets)
                candidates.append(choice)
                print(site.name, "fit", threshold, xy, ratio,
                      f"NLL={choice.validation_nll:.4f} branch={choice.branching:.3f}", flush=True)
    selected = min(candidates, key=lambda arm: arm.validation_nll)
    save_csv(output / "validation_candidates.csv", [asdict(arm) for arm in sorted(candidates, key=lambda arm: arm.validation_nll)])
    model = models[selected.threshold_j]
    save_json(output / "fit_lock.json", {
        "site": site.name,
        "protocol_sha256": sha(PROTOCOL),
        "code_sha256": sha(Path(__file__)),
        "catalog_sources": site.source_hashes,
        "workface_sources": model.face_audit["sources_sha256"],
        "fit": asdict(selected),
        "validation_target_events": sum(map(len, targets.values())),
        "training_exposure_days": len(model.train_days),
        "training_fit_events": len(model.train_ids),
        "fixed_high_energy_fraction": model.q_high,
        "mining_covariate": "log1p D−4 … D−2 sums, train median for missing",
        "mining_scale": [model.advance_center, model.advance_scale],
        "input_lookback_days": LOOKBACK,
        "spatial_kernel": "discrete observation, exact separable Cauchy mass and per-parent domain normalization",
    })
    return model, selected


def score_site(site, output, device, draws, reuse_fit):
    if reuse_fit:
        lock = json.loads((output / "fit_lock.json").read_text(encoding="utf-8"))
        if (lock["protocol_sha256"] != sha(PROTOCOL) or lock["code_sha256"] != sha(Path(__file__))
                or lock["catalog_sources"] != site.source_hashes):
            raise ValueError("Spatial model and locked inputs changed")
        est = Estimate(**lock["fit"])
        model = SiteModel(site, est.threshold_j)
    else:
        model, est = estimate_site(site, output)
    windows, _, evidence = load_windows(site)
    cohorts = [name for name in ("common", "report_assisted") if name in windows]
    source = PROJECTS / f"chazhi_{site.name}_new6/data/source/events_local.csv"
    source_rows = {row["event_id"]: int(row["source_row"]) for row in read_csv(source)}
    volume_by_z = np.diff(site.edges[2]) * (site.edges[0][1] - site.edges[0][0]) * (site.edges[1][1] - site.edges[1][0])
    if any(not np.allclose(np.diff(edge), np.diff(edge)[0]) for edge in site.edges[:2]):
        raise ValueError("Horizontal supports must have equal cell areas for this budget scorer")
    volumes = torch.as_tensor(volume_by_z, dtype=torch.float64, device=device)
    event_day = site.times.astype(int)
    targets = site.energy_j >= THRESHOLD
    rows, checks = [], []
    for day, date in enumerate(site.dates):
        issue = date.isoformat()
        use = [cohort for cohort in cohorts if windows[cohort].get(issue, 0)]
        if not use:
            continue
        indices = np.flatnonzero(targets & (event_day == day))
        for scope in use:
            if len(indices) != windows[scope][issue]:
                raise ValueError("Spatial event count and scoring window disagree")
        cells = site.voxels[indices]
        direct = model.components(day, est)
        seed = 71831 + int(site.name) * 1000 + day
        cascade, audit = model.cascade(day, est, direct, draws, seed)
        checks.append({
            "site": site.name, "date": issue, "seed": seed, "catalogue_draws": draws,
            "direct_high_expected_count": model.q_high * float(direct[0] + direct[2].sum()),
            "cascade_high_expected_count": model.q_high * float(cascade[0] + cascade[2].sum()), **audit,
        })
        background = (direct[0], np.empty((0, 3)), np.empty(0), np.empty(0))
        for key, forecast in zip(METHODS, (direct, cascade, background), strict=True):
            masses = model.score_cells(day, cells, est, forecast)
            field = make_field(model, day, est, forecast, device)
            tensor_mass = field[cells[:, 2], cells[:, 1], cells[:, 0]].cpu().numpy()
            np.testing.assert_allclose(masses, tensor_mass, rtol=5e-5, atol=1e-12,
                                       err_msg=f"Exact cell and field mass differ on {site.name}/{issue}/{key}")
            hits, realized, rule = budget_hits(field, cells, volumes, site.name)
            del field
            for position, index in enumerate(indices):
                event_id = str(site.event_ids[index])
                ix, iy, iz = cells[position]
                mass = float(masses[position])
                nll = -np.log(mass)
                voxel_volume = volume_by_z[iz]
                for scope in use:
                    rows.append({
                        "site": site.name, "cohort": scope, "method": key, "date": issue,
                        "event_id": event_id, "source_row": source_rows[event_id],
                        "ix": ix, "iy": iy, "iz": iz, "voxel_volume_m3": voxel_volume,
                        "energy_j": site.energy_j[index], "mass_nll": nll,
                        "density_nll": nll + np.log(voxel_volume), "hit_1": int(hits[0][position]),
                        "hit_2p5": int(hits[1][position]), "realized_1": realized[0],
                        "realized_2p5": realized[1], "budget_rule": rule,
                        "source_budget_rule": "exact_materialized_" + rule, "mass": mass,
                    })
        if len(checks) % 10 == 0:
            print(site.name, "score dates", len(checks), issue, flush=True)
    for scope in cohorts:
        expected = sum(windows[scope].values())
        for key in METHODS:
            used = [row for row in rows if row["cohort"] == scope and row["method"] == key]
            if expected != len(used) or expected != len({row["event_id"] for row in used}):
                raise ValueError("Model scored an incomplete or duplicate event support")
    save_csv(output / "event_scores.csv", rows)
    save_csv(output / "cascade_audit.csv", checks)
    save_json(output / "score_audit.json", {
        "site": site.name, "coverage": evidence["support"], "input_hashes": evidence["source_sha256"],
        "fit_lock": sha(output / "fit_lock.json"), "monte_carlo_catalogues_per_date": draws,
        "event_scores_sha256": sha(output / "event_scores.csv"),
    })
    return rows


def main():
    parser = ArgumentParser()
    parser.add_argument("--site", choices=("6306", "1208", "both"), default="both")
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--reuse-fit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using", device, flush=True)
    sites = ("6306", "1208") if args.site == "both" else (args.site,)
    all_rows = []
    for name in sites:
        output = HERE / name
        output.mkdir(exist_ok=True)
        all_rows.extend(score_site(load_site(name), output, device, args.draws, args.reuse_fit))
    if args.site == "both":
        save_csv(HERE / "event_scores.csv", all_rows)


if __name__ == "__main__":
    main()
