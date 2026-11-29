"""Replay the locked 6306 spatial pair and aggregate their mass to CAD regions."""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORKSPACE = PROJECT.parent
TRAINED = PROJECT / "trained_optimization"
MODEL_DIR = TRAINED / "6306" / "extended"
ARCHIVE = TRAINED / "results"
POLYGONS = WORKSPACE / "chazhi_6306_new2/stage05_domain/outputs/engineering_reference_polygons.geojson"
MINING = WORKSPACE / "chazhi_6306_new6/data/reference/mining_positions_calibrated.csv"
CATALOGUE = WORKSPACE / "chazhi_6306_new6/data/source/events_local.csv"
ZONES = ("front", "back", "neighbor_6305", "other")
PARITY_LIMIT = 1e-5

sys.path.insert(0, str(TRAINED / "6306"))
import train_residual as replay


def archive():
    counts_all = pd.read_csv(ARCHIVE / "count_forecasts.csv", dtype={"site": str})
    counts = counts_all.loc[
        counts_all.site.eq("6306") & counts_all.cohort.eq("common") & counts_all.method.eq("route3")
    ].sort_values("date").set_index("date", verify_integrity=True)
    if len(counts) != 254 or int(counts.n_cd.sum()) != 137 or not (counts.mu > 0).all():
        raise ValueError("Strict Route3 count archive differs from the locked cohort")
    scores = pd.read_csv(ARCHIVE / "space_forecasts.csv", dtype={"site": str, "event_id": str})
    scores = scores.loc[scores.site.eq("6306") & scores.cohort.eq("common")]
    key = ["date", "event_id", "source_row", "ix", "iy", "iz"]
    ref = scores.loc[scores.method.eq("route3"), key + ["mass_nll"]]
    new = pd.read_csv(MODEL_DIR / "evaluation_events.csv", dtype={"event_id": str})
    new = new.loc[new.cohort.eq("common"), key + ["mass_nll", "epoch", "strength"]]
    events = ref.merge(new, on=key, suffixes=("_reference", "_corrected"), validate="one_to_one")
    if len(ref) != 137 or len(new) != 137 or len(events) != 137 or not events.date.isin(counts.index).all():
        raise ValueError("Strict spatial archive is not an exact 137-event pair")
    catalogue = pd.read_csv(CATALOGUE, usecols=["event_id", "timestamp", "local_x_m", "local_y_m", "energy_j"])
    events = events.merge(catalogue, on="event_id", validate="one_to_one")
    if len(events) != 137 or not events.timestamp.str[:10].eq(events.date).all() or not events.energy_j.ge(1e4).all():
        raise ValueError("Forecast events do not match archived high-energy catalogue records")
    return counts, events


class Regions:
    def __init__(self, x_edges, y_edges):
        self.x_edges, self.y_edges = x_edges, y_edges
        self.x = 0.5 * (x_edges[:-1] + x_edges[1:])
        self.y = 0.5 * (y_edges[:-1] + y_edges[1:])
        fc = json.loads(POLYGONS.read_text(encoding="utf-8"))["features"]
        geometry = {item["properties"]["id"]: shape(item["geometry"]) for item in fc}
        self.panel = geometry["6306_reference"]
        self.neighbor = geometry["6305_mined_reference"].difference(self.panel)
        if not self.panel.is_valid or not self.neighbor.is_valid:
            raise ValueError("Study polygons are invalid")
        xx, yy = np.meshgrid(self.x, self.y, indexing="ij")
        centers = shapely.points(xx, yy)
        self.on_panel = shapely.covers(self.panel, centers)
        self.on_neighbor = shapely.covers(self.neighbor, centers) & ~self.on_panel
        self.outside = ~(self.on_panel | self.on_neighbor)

        boxes = shapely.box(x_edges[:-1, None], y_edges[None, :-1], x_edges[1:, None], y_edges[None, 1:])
        self.cell_area = np.diff(x_edges)[:, None] * np.diff(y_edges)[None, :]
        self.panel_area = shapely.area(shapely.intersection(self.panel, boxes))
        self.neighbor_fraction = shapely.area(shapely.intersection(self.neighbor, boxes)) / self.cell_area
        self.outside_fraction = np.clip(1 - self.panel_area / self.cell_area - self.neighbor_fraction, 0, 1)

    def labels(self, face):
        labels = np.full(self.on_panel.shape, 3, dtype=np.int8)
        labels[self.on_neighbor] = 2
        labels[self.on_panel & (self.x[:, None] > face)] = 0
        labels[self.on_panel & (self.x[:, None] <= face)] = 1
        return labels

    def fractional(self, face):
        front_area = np.where(self.x_edges[:-1, None] >= face, self.panel_area, 0.0)
        x_index = int(np.searchsorted(self.x_edges, face, side="right") - 1)
        if 0 <= x_index < len(self.x) and self.x_edges[x_index] < face:
            part = shapely.box(face, self.y_edges[:-1], self.x_edges[x_index + 1], self.y_edges[1:])
            front_area[x_index] = np.clip(shapely.area(shapely.intersection(self.panel, part)), 0, self.panel_area[x_index])
        return np.stack((front_area / self.cell_area, (self.panel_area - front_area) / self.cell_area,
                         self.neighbor_fraction, self.outside_fraction))

    def point_labels(self, x, y, face):
        points = shapely.points(x, y)
        panel = shapely.covers(self.panel, points)
        neighbor = shapely.covers(self.neighbor, points)
        return np.where(panel, np.where(x > face, 0, 1), np.where(neighbor, 2, 3))


def append(rows, day, face, mu, count, raw, new, ix_error):
    for shares in (raw, new):
        if (shares < 0).any() or not np.isclose(shares.sum(), 1.0, atol=1e-10, rtol=0):
            raise ValueError(f"Invalid probability mass across regions on {day}")
    rows.extend({
        "date": day, "zone": zone, "observed": int(count[i]), "mu_common": mu,
        "p_reference": raw[i], "p_corrected": new[i],
        "expected_reference": mu * raw[i], "expected_corrected": mu * new[i],
        "face_x_m": face, "archive_parity_max": ix_error,
    } for i, zone in enumerate(ZONES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "daily_regions.csv").exists():
        raise FileExistsError(f"Replay already exists in {out}; use a distinct output path")

    start = perf_counter()
    counts, events = archive()
    groups = {day: group for day, group in events.groupby("date")}
    positions = pd.read_csv(MINING)
    positions = positions.loc[positions.chainage_status.eq("reported_valid")].set_index("source_day", verify_integrity=True)
    lock = json.loads((MODEL_DIR / "validation_lock.json").read_text(encoding="utf-8"))
    checkpoint = MODEL_DIR / f"decoder_e{lock['epoch']}.pt"
    if replay.sha(checkpoint) != lock["checkpoint_sha256"]:
        raise ValueError("Decoder does not match the archived validation lock")
    if not events.epoch.eq(lock["epoch"]).all() or not events.strength.eq(lock["strength"]).all():
        raise ValueError("Archived evaluation used different model parameters")

    trainer = replay.Trainer()
    trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    trainer.model.eval()
    x, y, _ = trainer.site.edges
    regions = Regions(x, y)
    primary, sensitivity, event_assignments = [], [], []
    region_counts, fraction_counts = Counter(), Counter()
    parity_ref = parity_new = face_diff_max = 0.0
    for number, (day, count_row) in enumerate(counts.iterrows(), 1):
        day_index = trainer.index[day]
        lag_date = (date.fromisoformat(day) - timedelta(days=2)).isoformat()
        face = float(positions.loc[lag_date, "face_u_m"])
        model_face = float(trainer.r3.face[day_index])
        if not np.isfinite(face) or not np.isfinite(model_face):
            raise ValueError(f"Missing archived face location for {day}")
        face_diff_max = max(face_diff_max, abs(face - model_face))

        prior = trainer.r3.day(day_index, ("raw_dynamic",))["raw_dynamic"].density_field().astype(np.float64)
        prior /= prior.sum()
        delta = trainer.exact_delta(day_index)
        field = prior * np.exp(float(lock["strength"]) * delta)
        field /= field.sum()
        trainer.cache.pop(day_index, None)

        labels = regions.labels(face)
        fractions = regions.fractional(face)
        np.testing.assert_allclose(fractions.sum(axis=0), 1, atol=1e-10, rtol=0)
        raw_xy, new_xy = prior.sum(axis=2), field.sum(axis=2)
        labels_at_events, point_zones = np.empty(0, dtype=int), np.empty(0, dtype=int)
        day_error = 0.0
        sample = groups.get(day)
        if sample is not None:
            xi, yi, zi = (sample[k].to_numpy(dtype=int) for k in ("ix", "iy", "iz"))
            e1 = float(np.max(np.abs(-np.log(prior[xi, yi, zi]) - sample.mass_nll_reference)))
            e2 = float(np.max(np.abs(-np.log(field[xi, yi, zi]) - sample.mass_nll_corrected)))
            parity_ref, parity_new = max(parity_ref, e1), max(parity_new, e2)
            day_error = max(e1, e2)
            if day_error > PARITY_LIMIT:
                raise ValueError(f"Archived probability replay mismatch on {day}: {e1:g}, {e2:g}")
            labels_at_events = labels[xi, yi]
            point_zones = regions.point_labels(sample.local_x_m.to_numpy(), sample.local_y_m.to_numpy(), face)
            for event_id, cell_label, point_label in zip(sample.event_id, labels_at_events, point_zones, strict=True):
                event_assignments.append({"date": day, "event_id": event_id, "voxel_zone": ZONES[cell_label],
                                          "point_zone": ZONES[point_label], "face_x_m": face})
        if len(labels_at_events) != int(count_row.n_cd):
            raise ValueError(f"Observation count disagrees with strict archive on {day}")

        main_n = np.bincount(labels_at_events, minlength=4)
        frac_n = np.bincount(point_zones, minlength=4)
        main_raw = np.bincount(labels.ravel(), weights=raw_xy.ravel(), minlength=4)
        main_new = np.bincount(labels.ravel(), weights=new_xy.ravel(), minlength=4)
        frac_raw = np.sum(fractions * raw_xy, axis=(1, 2))
        frac_new = np.sum(fractions * new_xy, axis=(1, 2))
        append(primary, day, face, float(count_row.mu), main_n, main_raw, main_new, day_error)
        append(sensitivity, day, face, float(count_row.mu), frac_n, frac_raw, frac_new, day_error)
        region_counts.update(dict(zip(ZONES, map(int, main_n), strict=True)))
        fraction_counts.update(dict(zip(ZONES, map(int, frac_n), strict=True)))
        if number == 1 or number % 20 == 0 or number == len(counts):
            print(f"Replayed {number}/{len(counts)} dates ({perf_counter()-start:.1f}s)", flush=True)

    pd.DataFrame(primary).to_csv(out / "daily_regions.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "daily_regions_fractional.csv", index=False)
    pd.DataFrame(event_assignments).to_csv(out / "event_assignments.csv", index=False)
    audit = {
        "site": "6306", "calendar_days": len(counts), "events": len(events),
        "dates": [counts.index[0], counts.index[-1]],
        "map_reference": "frozen Route3 raw_dynamic",
        "map_corrected": "epoch 20 residual from the archived validation lock",
        "mask_main": "voxel XY center, identical rule used for observations",
        "mask_sensitivity": "exact CAD-cell XY area fractions under uniform cell density; original catalogue XY labels",
        "forecasts": "fixed Route3 calibrated day totals, including zero-record days",
        "face_inputs": "reported_valid D-2 CAD-calibrated positions, no target-day actual advance",
        "max_face_difference_vs_model_m": face_diff_max,
        "event_mass_nll_replay_abs_error": {"reference": parity_ref, "corrected": parity_new},
        "event_counts_main": dict(region_counts), "event_counts_fractional": dict(fraction_counts),
        "sha256": {item.name: replay.sha(item) for item in [POLYGONS, MINING, checkpoint, ARCHIVE / "count_forecasts.csv"]},
        "seconds": perf_counter() - start,
    }
    (out / "replay_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

