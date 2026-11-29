"""Statistical spatial forecasts using exactly the daily voxel-band input of ConvGRU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr


HERE = Path(__file__).resolve().parent
SHAPE = (30, 23, 7)
WIDTHS_M = (80, 120, 180, 270)
PRIOR = 0.05
BAND_ENERGY = (316.2278, 3162.2777, 31622.7766, 316227.766)
ARMS = {
    "grid_unweighted": np.ones(4),
    "grid_band": 1.0 + np.log1p(np.array(BAND_ENERGY) / 10_000),
    "grid_recent_ab": np.array([1.0, 1.0, 0.0, 0.0]),
    "grid_direct_cd": np.array([0.0, 0.0, 1.0, 1.0]),
}


def load_days(path):
    with np.load(path, allow_pickle=False) as archive:
        dates, raw, targets = (archive[key] for key in ("dates", "history", "targets"))
        cohort = archive["cohort"].astype(str) if "cohort" in archive else None
    if (raw.shape != (len(dates), 9, 4, *SHAPE) or targets.shape != (len(dates), *SHAPE)
            or not np.isfinite(raw).all() or np.any(raw < 0) or np.any(raw != np.rint(raw))):
        raise ValueError(f"Expected raw integer-valued voxel histograms at {path}")
    # D-9 through D-1. The shared half-day bin-centre offset cancels in normalized weights.
    decay = np.exp(-np.arange(9, 0, -1) / 3.0)
    recent = np.tensordot(raw, decay, axes=(1, 0))
    return dates.astype(str), recent, targets, cohort


def axis_kernel(cells, width):
    edges = 100.0 * np.arange(cells + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mass = np.diff(ndtr((edges[:, None] - centers[None, :]) / width), axis=0)
    return mass / mass.sum(axis=0, keepdims=True)


def smoothed(source, width):
    kx, ky, kz = (axis_kernel(n, width) for n in SHAPE)
    mass = np.einsum("ai,nijk->najk", kx, source, optimize=True)
    mass = np.einsum("bj,najk->nabk", ky, mass, optimize=True)
    mass = np.einsum("ck,nabk->nabc", kz, mass, optimize=True)
    total = mass.sum(axis=(1, 2, 3), keepdims=True)
    normalized = np.divide(mass, total, out=np.full_like(mass, 1.0 / np.prod(SHAPE)), where=total > 0)
    return (1 - PRIOR) * normalized + PRIOR / np.prod(SHAPE)


def forecast(history, train_counts, width):
    fields = {name: smoothed(np.einsum("c,ncxyz->nxyz", band, history), width)
              for name, band in ARMS.items()}
    prior = smoothed(train_counts[None, :], width)
    fields["grid_static"] = np.repeat(prior, len(history), axis=0)
    return fields


def run(root):
    dates, history, target, split = load_days(root / "development.npz")
    train, validation = split == "train", split == "validation"
    if not np.any(train) or not target[validation].sum() or not target[train].sum():
        raise ValueError("No C+D events for fitting and validation")
    train_counts = target[train].sum(axis=0)
    validation_hist = history[validation]
    y = target[validation]
    total_history = validation_hist.sum(axis=1)
    losses = {width: float(-(y * np.log(smoothed(total_history, width))).sum() / y.sum()) for width in WIDTHS_M}
    width = min(losses, key=losses.__getitem__)
    config = {"width_m": width, "validation_mass_nll_by_width": losses, "prior_fraction": PRIOR,
              "weights": {name: w.tolist() for name, w in ARMS.items()}, "input": "same nine raw band-count grids",
              "protocol_sha256": hashlib.sha256((HERE / "head_to_head_protocol.json").read_bytes()).hexdigest()}
    freeze = root / "grid_validation_selection.json"
    encoded = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if freeze.exists() and freeze.read_text(encoding="utf-8") != encoded:
        raise ValueError("Grid predictor changed on validation")
    freeze.write_text(encoded, encoding="utf-8")

    validation_fields = forecast(validation_hist, train_counts, width)
    test_dates, test_history, _, _ = load_days(root / "test.npz")
    test_fields = forecast(test_history, train_counts, width)
    fields = {arm: np.concatenate((validation_fields[arm], test_fields[arm])).astype(np.float32)
              for arm in validation_fields}
    np.savez_compressed(root / "grid_fields.npz", dates=np.r_[dates[validation], test_dates], **fields)
    print(f"{root.name}, validation-selected shared width {width} m, {len(test_dates)} test dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    run(parser.parse_args().root.resolve())
