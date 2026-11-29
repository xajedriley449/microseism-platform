"""Compare fine position likelihood and fixed physical multiscale likelihood."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_spatial import ROOT, evaluate_fold
from spatial_net import FLOOR, Scene, load_model, train_model
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator
from faces import load_all
from fixed_protocol import THRESHOLD_J, engineering_inputs, primary_event_mask, threshold_for


PARTITIONS = ((25, 0), (25, 10), (50, 0), (50, 25))
COARSE_WEIGHT = 0.5
MASS_LEVELS = (50, 80, 90)
AREA_BUDGETS = (1, 2.5, 5, 10, *range(15, 100, 5), 100)
ARMS = ("single_scale", "multi_scale")


def grouped_basis(edges, interpolation, width, offset):
    centers = (edges[:-1] + edges[1:]) / 2
    group = np.floor((centers - edges[0] + offset) / width).astype(np.int64)
    basis = np.zeros((group[-1] + 1, interpolation.shape[1]), dtype=np.float64)
    np.add.at(basis, group, np.diff(edges)[:, None] * interpolation)
    return group, basis


class MultiscalePositionLoss:
    """Fine point likelihood plus the same field integrated over fixed coarser bins."""

    def __init__(self, scene):
        self.scene = scene
        self.partitions = []
        x, y = scene.site.edges[:2]
        wx, wy = scene.wx.cpu().numpy(), scene.wy.cpu().numpy()
        for width, offset in PARTITIONS:
            ix, bx = grouped_basis(x, wx, width, offset)
            iy, by = grouped_basis(y, wy, width, offset)
            groups = tuple(torch.as_tensor(v, device=scene.device) for v in (ix, iy))
            bases = scene.tensor(bx), scene.tensor(by)
            cell_area = scene.tensor(bx.sum(axis=1)[:, None] * by.sum(axis=1)[None, :])
            self.partitions.append((*groups, *bases, cell_area))

    def __call__(self, nodes, events):
        scene = self.scene
        fine, count = scene.event_nll(nodes, events)
        factor = scene.factors(nodes)
        total = (factor * scene.node_area).sum(dim=(-2, -1))
        b, x, y = events[:3]
        losses = []
        for ix, iy, bx, by, area in self.partitions:
            u, v = ix[x], iy[y]
            cells = (bx @ factor @ by.T)[b, u, v]
            ratio = (1 - FLOOR) * scene.total_area * cells / (total[b] * area[u, v]) + FLOOR
            losses.append(-ratio.log().mean())
        return fine + COARSE_WEIGHT * torch.stack(losses).mean(), count

    @torch.inference_mode()
    def check(self):
        scene = self.scene
        nx, ny = scene.shape
        # A nonuniform positive field checks the interpolation and partial edge cells.
        grid_x = torch.linspace(-1, 1, nx, device=scene.device)
        grid_y = torch.linspace(-1, 1, ny, device=scene.device)
        nodes = (3 * grid_x[:, None] ** 2 - 2 * grid_y[None, :] + grid_x[:, None] * grid_y[None, :])[None]
        factor = scene.factors(nodes)[0]
        total = (factor * scene.node_area).sum()
        fine = scene.mass(nodes)[0].cpu().numpy()
        for ix, iy, bx, by, area in self.partitions:
            expected = np.zeros(tuple(area.shape), dtype=float)
            np.add.at(expected, (ix.cpu().numpy()[:, None], iy.cpu().numpy()[None, :]), fine)
            aggregate = (1 - FLOOR) * (bx @ factor @ by.T) / total + FLOOR * area / scene.total_area
            np.testing.assert_allclose(aggregate.cpu().numpy(), expected, rtol=4e-6, atol=1e-8)


class Calibration:
    def __init__(self, site):
        self.site = site
        self.area = np.multiply.outer(*(np.diff(edge) for edge in site.edges[:2])).T.ravel()
        indices = np.flatnonzero(primary_event_mask(site))
        self.events = {int(day): indices[site.event_day[indices] == day] for day in np.unique(site.event_day[indices])}
        self.rows = []

    def observe(self, day, fields):
        events = self.events.get(day)
        if events is None:
            return
        site = self.site
        cells = site.event_cells[events, :2]
        shape = tuple(len(edge) - 1 for edge in site.edges[:2])
        ix = np.ravel_multi_index(cells.T[::-1], shape[::-1])
        for name, field in fields.items():
            mass = field.T.ravel().astype(np.float64)
            mass /= mass.sum()
            order = np.argsort(-(mass / self.area), kind="stable")
            prior_mass = np.empty(len(mass))
            prior_mass[order] = np.r_[0., np.cumsum(mass[order[:-1]])]
            self.rows.append(pd.DataFrame({"site": site.name, "date": str(site.dates[day]), "model": name,
                                           "event_id": site.event_id[events], "mass_before": prior_mass[ix]}))

    def finish(self, output):
        events = pd.concat(self.rows, ignore_index=True)
        records = []
        origin = pd.Timestamp(str(self.site.dates[np.flatnonzero(self.site.eligible)[0]]))
        block = (pd.to_datetime(events.date) - origin).dt.days.to_numpy() // BLOCK_LENGTH
        n_blocks = int(block.max()) + 1
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        samples = rng.integers(n_blocks, size=(BOOTSTRAP_DRAWS, n_blocks))
        for arm, rows in events.groupby("model"):
            bins = block[rows.index]
            totals = np.bincount(bins, minlength=n_blocks)[samples].sum(axis=1)
            for level in MASS_LEVELS:
                hit = rows.mass_before.lt(level / 100)
                successes = np.bincount(bins, weights=hit, minlength=n_blocks)[samples].sum(axis=1)
                qlow, qhigh = np.quantile(successes[totals > 0] / totals[totals > 0], [0.025, 0.975])
                records.append({"site": self.site.name, "threshold_j": threshold_for(self.site), "model": arm,
                                "nominal_pct": level, "observed_pct": 100 * hit.mean(), "hits": int(hit.sum()),
                                "events": len(rows), "q025_pct": 100 * qlow, "q975_pct": 100 * qhigh})
        pd.DataFrame(records).to_csv(output / "calibration.csv", index=False)


def coverage_curves(output):
    events = pd.read_csv(output / "event_scores.csv", dtype={"site": str})
    summary = pd.read_csv(output / "summary.csv", dtype={"site": str})
    area = summary.area_m2.iloc[0]
    records = []
    for arm, rows in events.groupby("model"):
        for budget in AREA_BUDGETS:
            captured = rows.area_before_m2.lt(area * budget / 100)
            records.append({"site": rows.site.iloc[0], "threshold_j": rows.threshold_j.iloc[0], "model": arm,
                            "area_pct": budget, "capture_pct": 100 * captured.mean(),
                            "hits": int(captured.sum()), "events": len(rows)})
    pd.DataFrame(records).to_csv(output / "coverage_curve.csv", index=False)


def run(faces, epochs, seed, device, root, reuse):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    sites = load_all()
    root.mkdir(parents=True, exist_ok=True)
    protocol = {"face_thresholds_j": THRESHOLD_J, "seed": seed, "epoch_cap": epochs,
                "training_inputs": "Same U-Net topology, source dates, batch schedule and event labels. Auxiliary supervision disabled in both arms.",
                "coarse_partitions_m": [dict(width=width, shift=offset) for width, offset in PARTITIONS],
                "coarse_weight_total": COARSE_WEIGHT,
                "scale_basis": "5 m native grid. The 25 and 50 m bins resolve neighborhoods above the native grid; no common event-wise location-error estimate is assumed.",
                "selection": "Both arms early-stop on fine event NLL on final 20 percent of each donor's monitored dates, then refit all source dates.",
                "evaluation": "Full held-out face, fixed native domain, same rate forecast for every arm. Physical density ranks for alert budget and projected XY only.",
                "uncertainty": "Paired resampling of 14-day target blocks. The chosen dates are inherited fixed illustrations and the first scored event date."}
    protocol_path = root / "protocol.json"
    if reuse and protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf8")) != protocol:
        raise ValueError("The existing output directory contains a different multiscale protocol")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf8")
    for name in faces:
        target = sites[name]
        donors = [site for key, site in sites.items() if key != name]
        output = root / name
        output.mkdir(exist_ok=True)
        check_scene = Scene(engineering_inputs(target), device, np.zeros(7), np.ones(7))
        MultiscalePositionLoss(check_scene).check()
        del check_scene
        print(f"{name} held out at {threshold_for(target)} J", flush=True)
        models = {}
        for arm, factory in zip(ARMS, (None, MultiscalePositionLoss), strict=True):
            checkpoint = output / f"{arm}.pt"
            if reuse and checkpoint.is_file():
                donor_thresholds = {donor.name: threshold_for(donor) for donor in donors}
                loss_name = factory.__name__ if factory else "event_nll"
                models[arm] = load_model(checkpoint, device, donor_thresholds, seed=seed, primary_loss=loss_name)
            else:
                models[arm] = train_model(donors, None, False, epochs, seed, device, checkpoint,
                                          primary_loss_factory=factory)
        evaluator = Evaluator(output, threshold_for(target))
        calibration = Calibration(target)
        evaluate_fold(target, donors, models, device, output, evaluator, observe=calibration.observe)
        evaluator.finish(reference="single_scale")
        calibration.finish(output)
        coverage_curves(output)
        print(f"  scored {sum(target.eligible)} days", flush=True)
    for file in ("summary.csv", "paired_14d.csv", "calibration.csv", "coverage_curve.csv"):
        tables = [pd.read_csv(root / name / file, dtype={"site": str}) for name in faces]
        pd.concat(tables, ignore_index=True).to_csv(root / file, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", choices=THRESHOLD_J, default=list(THRESHOLD_J))
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=63077304)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "next_experiments" / "multiscale")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.faces, args.epochs, args.seed, args.device, args.output, args.reuse)
