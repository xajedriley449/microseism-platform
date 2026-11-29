"""Replay 6306 fixed and moving KDE components on the conditional XYZ event set."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

import run_dual_clock_kde as clock

kde = clock.kde
ROOT = clock.HERE
OUT = ROOT / "results/statistical_forecast_v4"
ARCHIVE = ROOT / "results/kde_coordinate_ablation_v3"
LONG_PROTOCOL = kde.ROOT / "results/new6_long_term_kde_priors_v1/protocol.json"
FUSION_SELECTION = ROOT / "results/kde_fusion_v1/selection.json"
METHODS = ("matched_kde", "recent_shift", "long_fixed", "long_shift", "mix_ff", "mix_fs", "mix_sf", "mix_ss")
REUSED = {
    "recent": "matched_kde", "fixed_long": "long_fixed", "face_long": "long_shift",
    "fixed_mix": "mix_ff", "face_mix": "mix_fs",
}
SAME_WITHOUT_SHIFT = {"recent_shift": "matched_kde", "mix_sf": "mix_ff", "mix_ss": "mix_fs"}
EVENT_KEY = ("split", "date", "source_row", "event_id")
COORDS = ("x_m", "y_m", "z_m")
GRID_INDICES = ("ix", "iy", "iz")
SCORE_FIELDS = ("realized_budget", "density_nll", "hit", "distance_m")
MIXES = {"mix_ff": (0, 2), "mix_fs": (0, 3), "mix_sf": (1, 2), "mix_ss": (1, 3)}


def event_key(row):
    return tuple(row[field] for field in EVENT_KEY)


def source_digests(common, priors, include_archive):
    scripts = (
        Path(__file__), Path(clock.__file__), Path(kde.__file__), Path(common.__file__), Path(priors.__file__),
        kde.ROOT / "src/spatial_metric_repair.py", kde.ROOT / "scripts/plot_aligned_budget_coverage.py",
    )
    paths = [
        OUT / "实验方案.md", kde.DOMAIN, kde.EVENTS, kde.CANONICAL, clock.PRODUCTION,
        clock.SELECTION, LONG_PROTOCOL, FUSION_SELECTION, *scripts,
    ]
    if include_archive:
        paths.extend((ARCHIVE / "event_metrics.csv", ARCHIVE / "input_audit.json"))
    return {path.resolve().relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in paths}


class SpatialReplay:
    def __init__(self, common, priors):
        self.axes_xyz = kde.domain_axes(kde.DOMAIN)
        self.axes = self.axes_xyz[::-1]
        self.volume = kde.measures(*self.axes_xyz)["XYZ"]
        self.recent = kde.Candidate(**json.loads(clock.SELECTION.read_text(encoding="utf-8"))["selected_global"])
        long_protocol = json.loads(LONG_PROTOCOL.read_text(encoding="utf-8"))
        self.long = kde.Candidate("CD", **long_protocol["candidate"])
        assert self.recent == kde.Candidate("AB", 40, 80) and self.long == kde.Candidate("CD", 40, 80)
        self.weight = json.loads(FUSION_SELECTION.read_text(encoding="utf-8"))["selected_weight_long"]
        assert self.weight == .25 and common.REPORT_LAG == clock.LAG == 2
        self.reports = common.valid_reports()
        self.last_training_date = date.fromisoformat(long_protocol["prior_event_window"][1])
        self.points, train_anchors, cohort = priors.training_pool(
            self.axes_xyz, self.reports, *map(date.fromisoformat, long_protocol["prior_event_window"]),
        )
        assert len(self.points) == 513 and len(cohort) == 516
        self.training_excluded = len(cohort) - len(self.points)
        self.relative_x = self.points[:, 2] - train_anchors
        self.long_grid = priors.KernelGrid(self.points, self.axes, self.volume, self.long)
        self.catalog = kde.catalog_by_date(self.axes)
        self.targets = {split: kde.target_events(split, self.axes) for split in clock.SPLITS}
        self.check_target_alignment()

    def check_target_alignment(self):
        # Use continuous native event coordinates to audit the canonical event keys and the XYZ bins.
        raw = {}
        for row in kde.read_csv(kde.EVENTS):
            key = (row["source_row"], row["event_id"])
            assert key not in raw
            raw[key] = row
        for days in self.targets.values():
            for day, events in days.items():
                assert len(events) == len(self.catalog.get((np.datetime64(day), "CD"), ()))
                for event in events:
                    row = raw[event["source_row"], event["event_id"]]
                    assert row["timestamp"][:10] == event["date"] == day
                    assert row["energy_band"] == event["energy_band"] and float(row["energy_j"]) >= 10000
                    xyz = tuple(float(row[name]) for name in ("local_x_m", "local_y_m", "z_m"))
                    assert xyz == tuple(float(event[name]) for name in COORDS)
                    assert kde.cell_indices(xyz[::-1], self.axes) == kde.event_index(event, "XYZ")

    def day_inputs(self, split, day):
        assert day > self.last_training_date
        report_day = day - timedelta(days=clock.LAG)
        regime_start = day - timedelta(days=clock.LOOKBACK)
        report = self.reports.get(report_day)
        other = self.reports.get(regime_start)
        target_chainage = float(report["cumulative_m"]) if report else None
        regime_net = target_chainage - float(other["cumulative_m"]) if report and other else None
        if regime_net is None or regime_net < 0:
            regime = "unknown"
        elif regime_net == 0:
            regime = "zero"
        elif regime_net <= 7:
            regime = "low"
        else:
            regime = "active"
        statuses = Counter()
        pieces, shifted_pieces, trace = [], [], []
        for age in range(1, clock.LOOKBACK + 1):
            hist = day - timedelta(days=age)
            lagged = hist - timedelta(days=clock.LAG)
            points = np.asarray(self.catalog.get((np.datetime64(hist.isoformat()), "AB"), ())).reshape(-1, 3)
            assert lagged < report_day < day and hist < day
            old = self.reports.get(lagged)
            shift = target_chainage - float(old["cumulative_m"]) if report and old else None
            if shift is None:
                status = "missing_report"
            elif shift < 0:
                status = "negative_net"
            elif shift == 0:
                status = "valid_zero"
            else:
                status = "shifted"
            statuses[status] += len(points)
            moved = points.copy()
            if status == "shifted":
                moved[:, 2] += shift
            pieces.append(points)
            shifted_pieces.append(moved)
            trace.append({
                "history_day": str(hist), "n_ab": len(points), "source_report_day": str(lagged),
                "source_rows": old["source_rows"] if old else None, "x_shift_m": shift, "status": status,
            })
        fixed = np.concatenate(pieces)
        moved = np.concatenate(shifted_pieces)
        assert sum(statuses.values()) == len(fixed) == len(moved)
        n_cd = len(self.catalog.get((np.datetime64(day.isoformat()), "CD"), ()))
        assert n_cd == len(self.targets[split].get(day.isoformat(), ()))
        meta = {
            "split": split, "date": str(day), "n_cd": n_cd, "regime": regime,
            "Dminus2_report_day": str(report_day), "Dminus2_report_source_rows": report["source_rows"] if report else "",
            "Dminus2_chainage_m": target_chainage, "Dminus9_report_day": str(regime_start),
            "Dminus9_report_source_rows": other["source_rows"] if other else "",
            "Dminus9_to_Dminus2_net_m": regime_net, "recent_ab_events": len(fixed),
            "recent_shift_events": statuses["shifted"], "recent_valid_zero_events": statuses["valid_zero"],
            "recent_missing_report_fallback_events": statuses["missing_report"],
            "recent_negative_net_fallback_events": statuses["negative_net"],
            "recent_uniform_fallback": not len(fixed), "long_fixed_fallback": report is None,
            "history_input_trace": json.dumps(trace, ensure_ascii=False, separators=(",", ":")),
        }
        return meta, fixed, moved, target_chainage

    def component_inputs(self, fixed, moved, chainage, recent_events_shifted):
        if chainage is None:
            relative = self.points
        else:
            relative = self.long_points(chainage)
        return (fixed, moved if recent_events_shifted else fixed, self.points, relative)

    def long_points(self, chainage):
        relative = self.points.copy()
        relative[:, 2] = self.relative_x + chainage
        return relative

    @lru_cache(maxsize=3)
    def long_field(self, chainage):
        points = self.points if chainage is None else self.long_points(chainage)
        return self.long_grid.field(points, np.zeros((1, 3), dtype=int))

    def field_options(self, kernels, chainage, needed):
        # Reuse the most recently constructed short-term field across methods with the same short kernel.
        recent_fields = {}
        for method in needed:
            if method in MIXES:
                early, late = MIXES[method]
                if early not in recent_fields:
                    recent_fields[early] = kde.dense_mass(kernels[early], self.volume)
                field = (1-self.weight) * recent_fields[early] + self.weight * self.long_field(chainage if late == 3 else None)
            elif method == "long_fixed" or method == "long_shift":
                field = self.long_field(chainage if method == "long_shift" else None)
            else:
                early = int(method == "recent_shift")
                if early not in recent_fields:
                    recent_fields[early] = kde.dense_mass(kernels[early], self.volume)
                field = recent_fields[early]
            assert np.isfinite(field).all() and field.min() >= 0 and abs(float(field.sum()) - 1) < 1e-10
            yield method, field

    def kernels(self, component_points):
        return tuple(
            kde.kernel_axes(points, self.axes, candidate)
            for points, candidate in zip(component_points, (self.recent, self.recent, self.long, self.long), strict=True)
        )


def read_archive(targets, volume):
    path = ARCHIVE / "event_metrics.csv"
    audit = json.loads((ARCHIVE / "input_audit.json").read_text(encoding="utf-8"))
    assert kde.sha256(path) == audit["output_sha256"][path.name]
    canonical = {event_key(row): row for days in targets.values() for events in days.values() for row in events}
    archive = {}
    for row in kde.read_csv(path):
        if row["site"] != "6306":
            continue
        key = event_key(row)
        event = canonical[key]
        assert row["energy_band"] == event["energy_band"]
        assert all(float(row[field]) == float(event[field]) for field in COORDS)
        budget = float(row["budget"])
        method = REUSED[row["method"]]
        score = {name: (int(row[name]) if name == "hit" else float(row[name])) for name in SCORE_FIELDS}
        assert (method, key, budget) not in archive
        assert budget <= score["realized_budget"] <= budget + float(volume.max() / volume.sum()) + 1e-12
        archive[method, key, budget] = score
    assert set(archive) == {(m, k, b) for m in REUSED.values() for k in canonical for b in clock.BUDGETS}
    return archive


def validate_rebuilt(archive, method, rebuilt, errors):
    for row in rebuilt:
        saved = archive[method, event_key(row), row["budget"]]
        assert saved["hit"] == row["hit"]
        for field in ("realized_budget", "density_nll", "distance_m"):
            error = abs(saved[field] - row[field])
            assert error < 1e-10, (method, row["date"], field, error)
            errors[field] = max(errors[field], error)


def score_all(model, common, priors, temporary):
    hashes = source_digests(common, priors, include_archive=True)
    archive = read_archive(model.targets, model.volume)
    results, days = [], []
    max_errors = {field: 0.0 for field in ("realized_budget", "density_nll", "distance_m")}
    max_sparse_error, n_dense_archive_checks = 0.0, 0
    new_dense_days = Counter()
    for split, (start, stop) in clock.SPLITS.items():
        start, stop = map(date.fromisoformat, (start, stop))
        day_count = 0
        for offset in range((stop-start).days):
            day = start + timedelta(days=offset)
            meta, fixed, moved, chainage = model.day_inputs(split, day)
            days.append(meta)
            events = model.targets[split].get(day.isoformat(), ())
            if not events:
                continue
            spot_check = day_count == 0
            day_count += 1
            indices = np.array([kde.event_index(event, "XYZ") for event in events])
            cell_volume = model.volume[tuple(indices.T)]
            shifted = bool(meta["recent_shift_events"])
            kernels = model.kernels(model.component_inputs(fixed, moved, chainage, shifted))
            masses = [kde.cell_mass_at_events(k, indices, model.volume) for k in kernels]
            mixture_masses = {m: (1-model.weight)*masses[i] + model.weight*masses[j] for m, (i,j) in MIXES.items()}
            expected_nll = {m: -np.log(p / cell_volume) for m,p in zip(METHODS, [*masses, *mixture_masses.values()], strict=True)}
            rebuilt = {}
            requested = set(SAME_WITHOUT_SHIFT) if shifted else set()
            if spot_check:
                requested.update(REUSED.values())
            for method, field in model.field_options(kernels, chainage, [m for m in METHODS if m in requested]):
                scores = list(clock.score_xyz(field, events, method, model.axes, model.volume))
                if method in REUSED.values():
                    validate_rebuilt(archive, method, scores, max_errors)
                    n_dense_archive_checks += len(scores)
                else:
                    new_dense_days[method] += 1
                    rebuilt.update({(method, event_key(row), row["budget"]): row for row in scores})
            for event_index, event in enumerate(events):
                key = event_key(event)
                for method in METHODS:
                    source = archive if method in REUSED.values() else rebuilt
                    lookup_method = method
                    if not shifted and method in SAME_WITHOUT_SHIFT:
                        source, lookup_method = archive, SAME_WITHOUT_SHIFT[method]
                    for budget in clock.BUDGETS:
                        score = source[lookup_method, key, budget]
                        error = abs(score["density_nll"] - expected_nll[method][event_index])
                        assert error < 1e-10, (method, key, budget, error)
                        max_sparse_error = max(max_sparse_error, error)
                        results.append({
                            **dict(zip(EVENT_KEY, key, strict=True)),
                            **{col: event[col] for col in (*COORDS, *GRID_INDICES, "energy_band")},
                            "method": method, "budget": budget, **{col: score[col] for col in SCORE_FIELDS},
                            "cell_volume_m3": float(cell_volume[event_index]),
                        })
            if day_count == 1 or day_count % 15 == 0 or day_count == len(model.targets[split]):
                print(f"6306 {split}: {day_count}/{len(model.targets[split])} event days", flush=True)
        assert day_count == kde.EXPECTED[split][0]

    assert len(days) == 748 and len(results) == 175 * 8 * 4
    assert len({(row["method"], event_key(row), row["budget"]) for row in results}) == len(results)
    assert hashes == source_digests(common, priors, include_archive=True)
    events_file = temporary / "spatial_6306_events.csv"
    days_file = temporary / "spatial_6306_days.csv"
    kde.write_csv(events_file, results)
    kde.write_csv(days_file, days)
    audit = {
        "status": "completed_and_verified", "device": "cpu", "source_sha256": hashes,
        "output_sha256": {file.name: kde.sha256(file) for file in (events_file, days_file)},
        "forecast_issue": "D 00:00 Asia/Shanghai", "coverage": "validation and historical evaluation calendar",
        "target_key": EVENT_KEY, "target_coordinates": COORDS, "cell_axes": "ZYX",
        "methods": METHODS, "long_weight": model.weight, "bandwidth_xy_z_m": (40,80),
        "source_training_events": len(model.points), "training_events_excluded_missing_Dminus2": model.training_excluded,
        "volume_m3": float(model.volume.sum()), "cell_count": model.volume.size,
        "volume_rule": "stable descending density, first whole-cell prefix reaching budget",
        "historical_report_release_verified": False,
        "score_rows": len(results), "matched_reused_rows": len(archive), "reused_dense_budget_checks": n_dense_archive_checks,
        "reused_dense_max_absolute_error": max_errors, "sparse_max_absolute_nll_error": max_sparse_error,
        "new_dense_scoring_days_per_method": dict(new_dense_days),
        "splits": {},
    }
    for split in clock.SPLITS:
        period = [row for row in days if row["split"] == split]
        audit["splits"][split] = {
            "calendar_days": len(period), "event_days": sum(bool(row["n_cd"]) for row in period),
            "events": sum(row["n_cd"] for row in period),
            "regime_calendar_days": dict(Counter(row["regime"] for row in period)),
            "recent_no_history_days": sum(row["recent_uniform_fallback"] for row in period),
            "recent_no_history_event_days": sum(row["recent_uniform_fallback"] and row["n_cd"]>0 for row in period),
            "recent_missing_report_fallback_events": sum(row["recent_missing_report_fallback_events"] for row in period),
            "recent_negative_net_fallback_events": sum(row["recent_negative_net_fallback_events"] for row in period),
            "long_missing_report_days": sum(row["long_fixed_fallback"] for row in period),
            "long_missing_report_event_days": sum(row["long_fixed_fallback"] and row["n_cd"]>0 for row in period),
        }
    audit_file = temporary / "spatial_6306_audit.json"
    kde.write_json(audit_file, audit)
    for file in (events_file, days_file, audit_file):
        file.replace(OUT / file.name)


def write_case(model, common, priors, day, method, mu, temporary):
    matches = [split for split, (start, stop) in clock.SPLITS.items() if start <= day.isoformat() < stop]
    if not matches:
        raise ValueError("case date must fall within the 6306 validation or historical evaluation calendar")
    hashes = source_digests(common, priors, include_archive=False)
    meta, fixed, moved, chainage = model.day_inputs(matches[0], day)
    components = model.component_inputs(fixed, moved, chainage, meta["recent_shift_events"])
    _method, mass = next(model.field_options(model.kernels(components), chainage, (method,)))
    intensity = mu * mass
    assert abs(float(mass.sum()) - 1) < 1e-10
    assert math.isclose(float(intensity.sum()), mu, rel_tol=1e-10, abs_tol=1e-10)
    assert hashes == source_digests(common, priors, include_archive=False)
    stem = f"spatial_6306_case_{day}_{method}_mu{mu:g}"
    path = temporary / f"{stem}.npz"
    np.savez_compressed(
        path, p=mass, **{"lambda": intensity}, x_edges=model.axes_xyz[0],
        y_edges=model.axes_xyz[1], z_edges=model.axes_xyz[2],
    )
    case_file = temporary / f"{stem}.json"
    kde.write_json(case_file, {
        "date": str(day), "split": matches[0], "method": method, "mu": mu, "axes": "ZYX",
        "p_sum": float(mass.sum()), "lambda_sum": float(intensity.sum()),
        "n_cd": meta["n_cd"], "regime": meta["regime"], "mass_min": float(mass.min()),
        "source_sha256": hashes, "npz_sha256": kde.sha256(path), "archived_scores_used": False,
    })
    for file in (path, case_file):
        file.replace(OUT / file.name)
    print(OUT / case_file.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="score the frozen 6306 calendar")
    parser.add_argument("--case-date", type=date.fromisoformat)
    parser.add_argument("--case-method", choices=METHODS)
    parser.add_argument("--case-mu", type=float)
    args = parser.parse_args()
    case_args = (args.case_date, args.case_method, args.case_mu)
    if any(arg is not None for arg in case_args):
        if any(arg is None for arg in case_args) or not math.isfinite(args.case_mu) or args.case_mu < 0:
            parser.error("a case requires --case-date, --case-method and finite nonnegative --case-mu")
        if not any(start <= args.case_date.isoformat() < stop for start, stop in clock.SPLITS.values()):
            parser.error("--case-date must be in the 6306 validation or historical evaluation calendar")
    elif not args.run:
        parser.print_help()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="spatial_6306_", dir=OUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import run_new6_face_relative_kde as common
        import run_new6_long_term_kde_priors as priors

        model = SpatialReplay(common, priors)
        if args.run:
            score_all(model, common, priors, Path(cache))
        if args.case_date is not None:
            write_case(model, common, priors, *case_args, Path(cache))


if __name__ == "__main__":
    main()
