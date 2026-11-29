"""Full-field coal-relative probability replay against an independently audited seven-hole surface."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import gammaln
import torch

from calibrate import (HERE, OLD, SHARED, MARGIN, VOXEL_GUARD, STRENGTHS,
                       archive, digest, effect, make_day_metadata, npz,
                       observed_counts, replay, write_json)

SYS = HERE.parents[2] / "chazhi_st_geology_graph"
sys.path.insert(0, str(SYS))
from strata_audit import roof_proxy, ANCHOR_PATH
from geology_features import COAL_CUTS

CHECKPOINT_DIR = HERE.parents[1] / "trained_optimization/6306/extended"
SHIFTS = (-20., 0., 20., "fixed_170")
LABELS = ("lt_-150", "-150_to_-50", "-50_to_-15", "-15_to_15",
          "15_to_50", "50_to_150", "ge_150", "outside_support")


@dataclass
class Bands:
    projection: csr_matrix
    event_labels: np.ndarray

    @classmethod
    def build(cls, site, shift, grid_roof, event_roof):
        x_edges, y_edges, z_edges = site.edges
        if shift == "fixed_170":
            roof_fixed = pd.read_csv(ANCHOR_PATH).loc[lambda f: f.borehole_id.eq("170"), "roof_z_proxy_m"].item()
            grid_roof = np.where(np.isfinite(grid_roof), roof_fixed, np.nan)
            event_roof = np.where(np.isfinite(event_roof), roof_fixed, np.nan)
        else:
            grid_roof = grid_roof + shift
            event_roof = event_roof + shift
        low = z_edges[:-1][None, None, :] - grid_roof[:, :, None]
        high = z_edges[1:][None, None, :] - grid_roof[:, :, None]
        start = np.digitize(low, COAL_CUTS)
        stop = np.digitize(high, COAL_CUTS)
        support = np.isfinite(low)
        assert (stop[support] - start[support] <= 1).all()
        split = support & (stop != start)
        idx = np.arange(low.size)
        first_mass = np.ones_like(low)
        cut = np.array(COAL_CUTS)
        widths = np.broadcast_to(np.diff(z_edges), low.shape)
        first_mass[split] = (cut[start[split]] - low[split]) / widths[split]
        start[~support] = len(LABELS) - 1
        contents = np.r_[first_mass.ravel(), 1 - first_mass[split]]
        column = np.r_[idx, idx[split.ravel()]]
        group = np.r_[start.ravel(), stop[split]]
        dims = (len(LABELS), low.size)
        projection = csr_matrix((contents, (group, column)), shape=dims)
        np.testing.assert_allclose(np.asarray(projection.sum(axis=0)).ravel(), 1.)
        bands_at_event = np.digitize(site.xyz[:, 2] - event_roof, COAL_CUTS)
        bands_at_event[~np.isfinite(event_roof)] = len(LABELS) - 1
        return cls(projection, bands_at_event)

    def mass(self, field):
        mass = self.projection @ field.ravel()
        np.testing.assert_allclose(mass.sum(), 1., atol=1e-9, rtol=0.)
        return mass


def site_bands(site):
    x, y, _ = [(edge[:-1] + edge[1:]) * 0.5 for edge in site.edges]
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)
    grid_roof, _, _ = roof_proxy(xy)
    event_roof, _, _ = roof_proxy(site.xyz[:, :2])
    return {str(shift): Bands.build(site, shift, grid_roof, event_roof) for shift in SHIFTS}


def stage_days(site, split, forward):
    dates, release, strict, cd = make_day_metadata(site)
    use = strict & (site.split == split)
    if split == "train":
        days = forward["days"]
        assert np.all(use[days])
        return days
    pack = npz((SHARED / "validation_marginals.npz") if split == "validation"
               else (OLD / "probability_marginals.npz"))
    days = np.flatnonzero(use)
    np.testing.assert_array_equal(dates[days], pack["dates"])
    return days


def prepare(split):
    site = replay.frozen_replay.load_site("6306")
    frozen = replay.frozen_replay.load_frozen(site)
    trainer = None
    if split != "train":
        lock = json.loads((CHECKPOINT_DIR / "validation_lock.json").read_text(encoding="utf-8"))
        checkpoint = CHECKPOINT_DIR / f"decoder_e{lock['epoch']}.pt"
        assert replay.sha(checkpoint) == lock["checkpoint_sha256"]
        trainer = replay.Trainer()
        trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        trainer.model.eval()
    projection = site_bands(site)
    forward = npz(HERE / "forward_training_z.npz")
    dates, release, strict, cd = make_day_metadata(site)
    days = stage_days(site, split, forward)
    event_index = np.flatnonzero(np.isin(release, days) & cd)
    cells = site.voxels[event_index]
    event_groups = {day: np.flatnonzero(release[event_index] == day) for day in days}
    keys = ("reference", "corrected") if trainer else ("reference",)
    state = {f"{key}_{s}": [] for key in keys for s in projection}
    raw_scores = {key: [] for key in keys}
    available = {k: measure.projection[:, np.ravel_multi_index(cells.T, tuple(len(e) - 1 for e in site.edges))].T.toarray()
                 for k, measure in projection.items()}
    prefixes = {}
    start = perf_counter()
    for j, day in enumerate(days, 1):
        if split == "train":
            prefix = 112 + (day - 112) // 56 * 56
            if prefix not in prefixes:
                prefixes[prefix] = replay.prior_for_prefix(site, frozen, prefix)
            prior = prefixes[prefix]
        else:
            prior = frozen
        pieces = prior.day(day, ("raw_dynamic",))["raw_dynamic"]
        field = pieces.density_field().astype(np.float64)
        field /= field.sum()
        fields = {"reference": field}
        if trainer:
            field = field * np.exp(lock["strength"] * trainer.exact_delta(day))
            field /= field.sum()
            fields["corrected"] = field
            trainer.cache.pop(day, None)
        event = event_groups[day]
        for k, field in fields.items():
            raw_scores[k].extend(-np.log(field[tuple(cells[event].T)]))
            for s, measurement in projection.items():
                state[f"{k}_{s}"].append(measurement.mass(field))
        if j == 1 or j % 40 == 0 or j == len(days):
            print(f"{split}: {j}/{len(days)} in {perf_counter() - start:.1f}s", flush=True)
    np.savez(HERE / f"coal_{split}_probabilities.npz", dates=dates[days], days=days, event_index=event_index,
             event_day=np.searchsorted(days, release[event_index]), event_id=site.event_ids[event_index],
             **{f"event_label_{k}": measure.event_labels[event_index] for k, measure in projection.items()},
             **{f"all_label_{k}": measure.event_labels for k, measure in projection.items()},
             **{f"within_voxel_{k}": mass for k, mass in available.items()},
             **{f"raw_nll_{k}": v for k, v in raw_scores.items()},
             **{k: np.stack(v) for k, v in state.items()})


def fit(train, shift):
    labels = train[f"event_label_{shift}"]
    p = train[f"reference_{shift}"][train["event_day"]]
    keep = labels < len(LABELS) - 1
    p = p[keep, :-1]
    p = p / p.sum(axis=1, keepdims=True)
    y = labels[keep]
    counts = np.bincount(y, minlength=p.shape[1]) / len(y)
    ridge = 0.04

    def objective(beta):
        mass = p * np.exp(beta)
        total = mass.sum(axis=1)
        return (np.log(total).mean() - counts @ beta + .5 * ridge * (beta @ beta),
                (mass / total[:, None]).mean(axis=0) - counts + ridge * beta)

    model = minimize(objective, np.zeros(p.shape[1]), jac=True, method="L-BFGS-B",
                     options={"gtol": 1e-8, "maxiter": 200})
    if not model.success:
        raise RuntimeError(model.message)
    return np.exp(model.x), (counts * len(y) + 1.) / (len(y) + len(counts))


def recent_bands(pack, shift, site, train_shares, range_days):
    pool = (site.energy_j >= 1e4) & (pack[f"all_label_{shift}"] < len(LABELS) - 1)
    events = site.times[pool]
    label = pack[f"all_label_{shift}"][pool]
    distributions = []
    for day in pack["days"]:
        start, stop = np.searchsorted(events, [day - range_days, day])
        weights = np.exp((events[start:stop] - day) / (range_days / 3.))
        recent = np.bincount(label[start:stop], weights=weights, minlength=len(train_shares))
        distributions.append((recent + 8 * train_shares) / (recent.sum() + 8.))
    return np.stack(distributions)


def candidates(pack, shift, site, train):
    factors, train_shares = fit(train, shift)
    candidate_shares = {}
    windows = {f"recent_{n}d": recent_bands(pack, shift, site, train_shares, n) for n in (28, 84)}
    for base in ("reference", "corrected"):
        old = pack[f"{base}_{shift}"]
        candidate_shares[base] = (base, old)
        mass = old[:, :-1].sum(axis=1)
        calibration = old[:, :-1] * factors
        calibration /= calibration.sum(axis=1, keepdims=True)
        for trial, shares in {"train": calibration, **windows}.items():
            for strength in STRENGTHS:
                new = (1 - strength) * old[:, :-1] + strength * shares * mass[:, None]
                candidate_shares[f"{base}_{trial}_{strength:g}"] = base, np.column_stack((new, old[:, -1]))
    return candidate_shares


def scores(shared, pack, shift, site, train, chosen=None):
    np.testing.assert_array_equal(shared["dates"], pack["dates"])
    target = observed_counts(pack["event_day"], pack[f"event_label_{shift}"], len(pack["days"]), len(LABELS))
    active = target > 0
    mu = shared["mu"]
    labels = pack[f"event_label_{shift}"]
    scores, columns, mass_pack = [], {}, candidates(pack, shift, site, train)
    for name, (base, prob) in mass_pack.items():
        if chosen is not None and name not in chosen:
            continue
        old = pack[f"{base}_{shift}"]
        ratio = np.ones_like(old)
        np.divide(prob, old, out=ratio, where=old > 0)
        assert np.isfinite(prob).all() and (prob >= 0).all()
        np.testing.assert_allclose(prob.sum(axis=1), 1.)
        expected = mu[:, None] * prob
        band_nll = -np.log(prob[pack["event_day"], labels])
        fine = pack[f"raw_nll_{base}"] - np.log((pack[f"within_voxel_{shift}"]
                                               * ratio[pack["event_day"]]).sum(axis=1))
        daily = np.bincount(pack["event_day"], weights=band_nll, minlength=len(pack["days"]))
        pois = expected + gammaln(target + 1)
        pois[active] -= target[active] * np.log(expected[active])
        absolute = np.abs(expected - target).sum(axis=1)
        columns[name] = (daily, fine, pois.sum(axis=1), absolute, prob)
        scores.append({"candidate": name, "band_nll": band_nll.mean(), "voxel_nll": fine.mean(),
                       "band_poisson_nll": pois.sum(axis=1).mean(), "absolute_error": absolute.mean()})
    return pd.DataFrame(scores).set_index("candidate").sort_values("band_nll"), columns, target


def analytical_replay(phase):
    site = replay.frozen_replay.load_site("6306")
    validate = phase == "select"
    split = "validation" if validate else "evaluation"
    train = npz(HERE / "coal_train_probabilities.npz")
    held = npz(HERE / f"coal_{split}_probabilities.npz")
    shared = npz(SHARED / "validation_marginals.npz" if validate else OLD / "probability_marginals.npz")
    protocol_hash = digest(HERE / "STRUCTURAL_PROTOCOL.md")
    mode = "0.0"
    if validate:
        original = pd.read_csv(SHARED / "validation_events.csv", dtype={"event_id": str})
        original = original.set_index("event_id").loc[held["event_id"]]
        for base in ("reference", "corrected"):
            np.testing.assert_allclose(original[f"mass_nll_{base}"], held[f"raw_nll_{base}"], rtol=0., atol=1e-5)
        tab, _, _ = scores(shared, held, mode, site, train)
        best_baseline = min(tab.loc["reference", "band_nll"], tab.loc["corrected", "band_nll"])
        pass_set = tab[(tab.band_nll <= best_baseline - MARGIN)
                       & (tab.voxel_nll <= tab.loc["corrected", "voxel_nll"] + VOXEL_GUARD)]
        diagnostics = tab.drop(index=["reference", "corrected"])
        selected = {
            "selected": pass_set.index[0] if len(pass_set) else "corrected",
            "diagnostic_if_rejected": None if len(pass_set) else diagnostics.index[0],
            "qualifying": pass_set.index.tolist(), "protocol_sha256": protocol_hash,
            "script_sha256": digest(Path(__file__)), "strict_days": len(held["dates"]),
            "strict_events": len(held["event_id"]), "anchor_sha256": digest(ANCHOR_PATH),
            "train_features_sha256": digest(HERE / "coal_train_probabilities.npz"),
            "validation_features_sha256": digest(HERE / "coal_validation_probabilities.npz"),
        }
        tab.to_csv(HERE / "coal_validation_scores.csv", encoding="utf-8-sig")
        write_json(HERE / "coal_validation_selection.json", selected)
        print(json.dumps(selected, indent=2), flush=True)
        return
    selected = json.loads((HERE / "coal_validation_selection.json").read_text(encoding="utf-8"))
    assert selected["protocol_sha256"] == protocol_hash and selected["script_sha256"] == digest(Path(__file__))
    assert selected["anchor_sha256"] == digest(ANCHOR_PATH)
    assert selected["train_features_sha256"] == digest(HERE / "coal_train_probabilities.npz")
    assert selected["validation_features_sha256"] == digest(HERE / "coal_validation_probabilities.npz")
    names = list(dict.fromkeys(filter(None, ["reference", "corrected", selected["selected"], selected["diagnostic_if_rejected"]])))
    _, original = archive()
    original = original.set_index("event_id").loc[held["event_id"]]
    for base in ("reference", "corrected"):
        np.testing.assert_allclose(original[f"mass_nll_{base}"], held[f"raw_nll_{base}"], rtol=0., atol=1e-5)
    output = {"validation_lock": selected, "shifts": {}}
    for shift in ("0.0", "-20.0", "20.0", "fixed_170"):
        tab, by_day, target = scores(shared, held, shift, site, train, names)
        number = target.sum(axis=1)
        pair = {}
        for method in names:
            if method == "reference":
                continue
            for base in ("reference", "corrected"):
                if method == base:
                    continue
                band, fine, pois, absolute, _ = [a - b for a, b in zip(by_day[method], by_day[base], strict=True)]
                fine = np.bincount(held["event_day"], weights=fine, minlength=len(number))
                pair[f"{method}_minus_{base}"] = {
                    "band_nll": effect(band, number, held["dates"]),
                    "voxel_nll": effect(fine, number, held["dates"]),
                    "band_count_nll": effect(pois, np.ones_like(number), held["dates"]),
                    "band_absolute_error": effect(absolute, np.ones_like(number), held["dates"]),
                }
        output["shifts"][shift] = {"paired": pair, "scores": tab.to_dict(orient="index"),
                                   "counts": dict(zip(LABELS, target.sum(axis=0).tolist(), strict=True))}
        if shift == "0.0":
            tab.to_csv(HERE / "coal_evaluation_scores.csv", encoding="utf-8-sig")
            daily = pd.DataFrame({"date": held["dates"], "observed": number, "mu": shared["mu"]})
            for j, label in enumerate(LABELS):
                daily[f"observed_{label}"] = target[:, j]
            for name, (band, fine, pois, absolute, prob) in by_day.items():
                daily[f"{name}_band_nll"] = band
                daily[f"{name}_voxel_nll"] = np.bincount(held["event_day"], weights=fine, minlength=len(number))
                daily[f"{name}_count_nll"] = pois
                daily[f"{name}_count_absolute"] = absolute
                for j, label in enumerate(LABELS):
                    daily[f"{name}_expected_{label}"] = shared["mu"] * prob[:, j]
            daily.to_csv(HERE / "coal_evaluation_daily.csv", encoding="utf-8-sig", index=False)
    write_json(HERE / "coal_evaluation_summary.json", output)
    print(json.dumps(output["shifts"]["0.0"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "validation", "select", "evaluation", "report"))
    phase = parser.parse_args().phase
    if phase in ("select", "report"):
        analytical_replay(phase)
    else:
        if phase == "evaluation" and not (HERE / "coal_validation_selection.json").is_file():
            raise ValueError("Lock validation before replaying the held-out window.")
        prepare(phase)
