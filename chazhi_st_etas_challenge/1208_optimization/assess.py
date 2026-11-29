"""Check frozen 1208 candidate identities and compare their exact-grid predictions."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "results/event_forecasts.csv"
KEYS = ["date", "event_id"]
GEOMETRY = ["source_row", "ix", "iy", "iz", "voxel_volume_m3"]
METRICS = ["mass_nll", "hit_1", "hit_2p5"]


def read(path):
    return pd.read_csv(path, dtype={"site": str, "event_id": str})


def parse(source):
    name, fields = source.split("=", 1)
    path, method = fields.rsplit("@", 1)
    return name, Path(path).resolve(), method


def paired_intervals(dates, differences, family_size):
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    result = {}
    grouping = {"14d": (index - pd.Timestamp("1970-01-01")).days // 14, "month": index.to_period("M")}
    for label, block in grouping.items():
        _, inverse = np.unique(block, return_inverse=True)
        n = np.bincount(inverse)
        sums = np.bincount(inverse, weights=differences)
        draws = np.random.default_rng(1186306).integers(0, len(n), size=(20000, len(n)))
        values = sums[draws].sum(axis=1) / n[draws].sum(axis=1)
        result[f"interval_{label}_low"], result[f"interval_{label}_high"] = np.quantile(values, [0.025, 0.975])
        tail = 0.025 / family_size
        result[f"family_{label}_low"], result[f"family_{label}_high"] = np.quantile(values, [tail, 1-tail])
        result[f"blocks_{label}"] = len(n)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", type=parse, default=[])
    args = parser.parse_args()
    if not args.model:
        parser.error("Supply at least one frozen candidate as --model name=file@method")
    out = HERE / "assessment"
    out.mkdir(exist_ok=True)
    original = read(BASELINE)
    r3 = original[(original.site == "1208") & (original.cohort == "common") & (original.method == "route3")]
    r3 = r3[KEYS + GEOMETRY + METRICS].set_index(KEYS).sort_index()
    if not r3.index.is_unique or len(r3) != 105 or r3.hit_1.sum() != 100 or r3.hit_2p5.sum() != 102:
        raise ValueError("Frozen incumbent evaluation support changed")
    rows, measures, audits, predictions, independent = [], [], [], [], []
    names = set()
    for label, path, method in args.model:
        if label in names:
            raise ValueError(f"Duplicate candidate label {label}")
        names.add(label)
        frame = read(path)
        frame = frame[frame.method == method]
        if "site" in frame:
            frame = frame[frame.site == "1208"]
        if "cohort" in frame:
            frame = frame[frame.cohort == "common"]
        if "split" in frame:
            frame = frame[frame.split == "evaluation"]
        frame = frame.set_index(KEYS).sort_index()
        if not frame.index.equals(r3.index):
            missing = r3.index.difference(frame.index)
            extra = frame.index.difference(r3.index)
            raise ValueError(f"{label}: event identities changed, missing {len(missing)}, extra {len(extra)}")
        provided = [name for name in GEOMETRY if name in frame]
        if provided:
            np.testing.assert_allclose(frame[provided].to_numpy(float), r3[provided].to_numpy(float), rtol=0, atol=1e-10)
        candidate = frame[METRICS].astype(float)
        if (candidate.mass_nll <= 0).any() or not np.isfinite(candidate.to_numpy()).all():
            raise ValueError(f"{label}: candidate has invalid evaluation values")
        if not candidate[["hit_1", "hit_2p5"]].isin([0.0, 1.0]).all().all():
            raise ValueError(f"{label}: invalid hit indicators")
        duplicate = next((n for n, values in independent if np.allclose(values, candidate.to_numpy(), atol=5e-6, rtol=0)), None)
        if duplicate is None:
            independent.append((label, candidate.to_numpy()))
        predictions.append((label, candidate))
        audits.append({"method": label, "input_method": method, "source": str(path.relative_to(HERE)),
                       "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "geometry_fields_verified": provided, "duplicate_of": duplicate})
    distinct_count = len(independent)
    date_values = r3.index.get_level_values("date")
    for label, p in predictions:
        delta = p - r3[METRICS]
        for metric in METRICS:
            values = delta[metric].to_numpy()
            measures.append({"method": label, "metric": metric, "events": len(values), "delta": values.mean(),
                             **paired_intervals(date_values, values, distinct_count)})
        rows.append({"method": label, "events": len(p), "nll": p.mass_nll.mean(), "hit_1": int(p.hit_1.sum()),
                     "hit_2p5": int(p.hit_2p5.sum()), "rescued_1": int((delta.hit_1 > 0).sum()),
                     "lost_1": int((delta.hit_1 < 0).sum()), "rescued_2p5": int((delta.hit_2p5 > 0).sum()),
                     "lost_2p5": int((delta.hit_2p5 < 0).sum())})
    anchor = {"method": "route3", "events": len(r3), "nll": r3.mass_nll.mean(), "hit_1": int(r3.hit_1.sum()),
              "hit_2p5": int(r3.hit_2p5.sum()), "rescued_1": 0, "lost_1": 0, "rescued_2p5": 0, "lost_2p5": 0}
    pd.DataFrame([anchor, *rows]).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(measures).to_csv(out / "paired.csv", index=False)
    report = {"route3_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(), "distinct_score_series": distinct_count,
              "uncertainty": "individual and Bonferroni-adjusted paired percentile block intervals",
              "candidates": audits}
    (out / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(pd.DataFrame([anchor, *rows]).to_string(index=False))


if __name__ == "__main__":
    main()
