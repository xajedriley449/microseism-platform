"""Reissue two archived forecasts using pre-issue inputs, then verify their scores."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import gammainc, gammaln

from model import ENERGY_EDGES, INDEPENDENT, PROJECT, RESULTS, TIME_BINS, read_json, sha, write_json


CASES = (("6306", "2023-04-15"), ("1208", "2023-04-01"))
CELL_AXES = ("ix", "iy", "iz")
EDGE_ARRAYS = ("x_edges_m", "y_edges_m", "z_edges_m")
SUBPROCESS_ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

# The previous verification script imports a different replay.py by its bare name.
# Reuse the input builder in a separate interpreter to preserve module resolution.
BUILD_INPUTS = """
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np

from verify_release import load_frozen, load_site, prior_inputs

name, label, folder = sys.argv[1:]
site = load_site(name)
issue = date.fromisoformat(label)
history = prior_inputs(site, issue, Path(folder))
face = float(load_frozen(site).face[site.dates.index(issue)])
print(json.dumps({"history_count": len(history), "face_x_d2": face if np.isfinite(face) else None}))
"""


def build_inputs(site, date, folder):
    result = subprocess.run(
        [sys.executable, "-B", "-c", BUILD_INPUTS, site, date, str(folder)],
        cwd=INDEPENDENT, env=SUBPROCESS_ENV, check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def issue_command(site, date, folder, face, output):
    command = [
        sys.executable, "-B", str(PROJECT / "forecast.py"), "--site", site, "--date", date,
        "--events", str(folder / "events.csv"), "--coverage", str(folder / "coverage.csv"),
        "--count-history", str(folder / "counts.csv"), "--mining", str(folder / "mining.json"),
        "--historical-replay", "--output", str(output),
    ]
    if face is not None:
        command.extend(["--face-x-d2", str(face)])
    return command


def cases_for(table, site, date):
    return table[table.site.eq(site) & table.date.eq(date)]


def one_row(table, label):
    if len(table) != 1:
        raise ValueError(f"Expected one archived daily record for {label}")
    return table.iloc[0]


def likelihood_differences(arrays, archive_day, replay_day, targets):
    mu = float(arrays["mu_cd"])
    p_xyz = arrays["p_xyz"]
    expected_xyz = arrays["expected_count_xyz"]
    p_time = arrays["p_time"]
    p_energy = arrays["p_energy"]
    n_events = len(targets)
    shape = tuple(len(arrays[key]) - 1 for key in EDGE_ARRAYS)
    if p_xyz.shape != shape or expected_xyz.shape != shape:
        raise ValueError("Grid axes do not match the forecast array shapes")
    for edge_key in EDGE_ARRAYS:
        if not np.all(np.diff(arrays[edge_key]) > 0):
            raise ValueError(f"Grid {edge_key} is not strictly increasing")
    for p in (p_xyz, p_time, p_energy):
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise ValueError("The forecast must contain positive finite masses")
        np.testing.assert_allclose(p.sum(dtype=np.float64), 1.0, atol=2e-7, rtol=0)
    if p_time.shape != (4,) or p_energy.shape != (4,) or mu <= 0 or not np.isfinite(mu):
        raise ValueError("Unexpected time bins, energy bands, or Poisson rate")
    np.testing.assert_allclose(mu, [archive_day.mu_cd, replay_day.mu_cd], atol=1e-12, rtol=0)
    np.testing.assert_equal(n_events, int(archive_day.n_cd))
    np.testing.assert_equal(n_events, int(replay_day.n_cd))
    np.testing.assert_allclose(expected_xyz, mu * p_xyz, atol=1e-12, rtol=2e-7)
    np.testing.assert_allclose(expected_xyz.sum(dtype=np.float64), mu, atol=1e-10, rtol=5e-7)

    time_counts = mu * p_time
    energy_tails = np.cumsum(p_energy[::-1])[::-1]
    np.testing.assert_allclose(-np.expm1(-mu), replay_day.p_any, atol=1e-12, rtol=0)
    np.testing.assert_allclose(-np.expm1(-time_counts), replay_day[[f"p_time_{i}_any" for i in range(4)]].to_numpy(float), atol=1e-12, rtol=0)
    np.testing.assert_allclose(-np.expm1(-mu * energy_tails), replay_day[[f"p_ge_{j}_any" for j in ENERGY_EDGES]].to_numpy(float), atol=1e-12, rtol=0)

    indices = tuple(targets[axis].to_numpy(dtype=int) for axis in CELL_AXES)
    time_slots = targets.time_bin.to_numpy(dtype=int)
    energy_slots = targets.energy_bin.to_numpy(dtype=int)
    cell_loss = -np.log(p_xyz[indices].astype(float))
    time_loss = -np.log(p_time[time_slots])
    energy_loss = -np.log(p_energy[energy_slots])
    comparisons = {
        "max_grid_nll_difference": (cell_loss, targets.mass_nll.to_numpy(float), 2e-6),
        "max_time_nll_difference": (time_loss, targets.time_nll.to_numpy(float), 1e-12),
        "max_energy_nll_difference": (energy_loss, targets.energy_band_nll.to_numpy(float), 1e-12),
    }
    for actual, expected, tolerance in comparisons.values():
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)
    joint_cell_counts = targets.groupby([*CELL_AXES, "time_bin", "energy_bin"]).size().to_numpy()
    cell_rate = mu * p_xyz[indices].astype(float) * p_time[time_slots] * p_energy[energy_slots]
    joint = mu - np.log(cell_rate).sum() + gammaln(joint_cell_counts + 1).sum()
    count_loss = mu - n_events * np.log(mu) + gammaln(n_events + 1)
    np.testing.assert_allclose(count_loss, [archive_day.count_nll, replay_day.count_nll], atol=1e-12, rtol=0)
    np.testing.assert_allclose(joint, replay_day.joint_nll, atol=2e-6 * n_events, rtol=0)
    return {
        "count_model_mu": mu,
        "grid_probability_sum": float(p_xyz.sum(dtype=np.float64)),
        "time_probability_sum": float(p_time.sum(dtype=np.float64)),
        "energy_probability_sum": float(p_energy.sum(dtype=np.float64)),
        "expected_count_xyz_sum": float(expected_xyz.sum(dtype=np.float64)),
        "joint_nll_difference": float(abs(joint - replay_day.joint_nll)),
        **{label: float(abs(actual - expected).max()) for label, (actual, expected, _) in comparisons.items()},
    }


def verify_report(report, grid_path, arrays, site, date):
    if report["site"] != site or report["mode"] != "historical_replay" or report["forecast_hours"] != 24:
        raise ValueError("Unexpected replay metadata in the forecast report")
    if report["issue_at"] != f"{date}T00:00:00+08:00" or report["time_bins_beijing"] != list(TIME_BINS):
        raise ValueError("Report is not aligned with the Beijing issue clock and bin labels")
    if report["grid_sha256"] != sha(grid_path) or report["xyz"]["file"] != grid_path.name:
        raise ValueError("JSON report does not match the verified grid file")
    thresholds = [band["lower_j"] for band in report["energy_bands"]]
    np.testing.assert_array_equal(thresholds, arrays["energy_edges_j"])
    mu = float(arrays["mu_cd"])
    p_time, p_energy = arrays["p_time"], arrays["p_energy"]
    marks = report["forecast"]
    rates = mu * p_time
    tails = np.cumsum(p_energy[::-1])[::-1]
    p_at_least_one = -np.expm1(-mu)
    np.testing.assert_allclose(report["mu_cd"], mu, atol=1e-12, rtol=0)
    np.testing.assert_allclose(report["p_at_least_one"], p_at_least_one, atol=1e-12, rtol=0)
    np.testing.assert_allclose(report["p_at_least_two"], gammainc(2, mu), atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["time_mass"], p_time, atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["time_expected_count"], rates, atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["time_p_at_least_one"], -np.expm1(-rates), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.sum(marks["time_first_unconditional"]), p_at_least_one, atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["energy_band_mass_given_event"], p_energy, atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["energy_p_event_exceeds"], tails, atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["energy_p_day_has_exceedance"], -np.expm1(-mu * tails), atol=1e-12, rtol=0)
    np.testing.assert_allclose(marks["time_x_energy_expected_count"], mu * np.outer(p_time, p_energy), atol=1e-12, rtol=0)


def verify_late_history_rejected(command, folder, date):
    late_history = pd.read_csv(folder / "events.csv")
    late_history["available_at"] = ""
    late_history.loc[late_history.index[0], "available_at"] = f"{date} 00:00:01+08:00"
    late_path = folder / "events_late.csv"
    late_history.to_csv(late_path, index=False)
    late_command = command.copy()
    late_command[late_command.index("--events") + 1] = str(late_path)
    late_output = folder / "late_output"
    late_command[late_command.index("--output") + 1] = str(late_output)
    result = subprocess.run(late_command, cwd=PROJECT, env=SUBPROCESS_ENV, capture_output=True)
    diagnostic = result.stderr.decode("utf-8", errors="replace").lower()
    if not result.returncode or "was not available at release" not in diagnostic:
        raise ValueError(f"A record received after issue was not rejected at the cutoff. {diagnostic}")
    if any(late_output.glob("*")):
        raise ValueError("Late data produced a forecast output")


def verify_case(site, date, folder, output, archive_days, archive_events, replay_days, replay_events):
    folder.mkdir()
    inputs = build_inputs(site, date, folder)
    command = issue_command(site, date, folder, inputs["face_x_d2"], output)
    subprocess.run(command, cwd=PROJECT, env=SUBPROCESS_ENV, check=True)
    archive_day = one_row(cases_for(archive_days, site, date), f"previous {site} {date}")
    replay_day = one_row(cases_for(replay_days, site, date), f"new joint {site} {date}")
    old_events = cases_for(archive_events, site, date).sort_values("event_id")
    targets = cases_for(replay_events, site, date).sort_values("event_id")
    if targets.empty:
        raise ValueError(f"Case {site} {date} has no target events to verify")
    keys = ["event_id", "source_row", *CELL_AXES]
    np.testing.assert_array_equal(targets[keys], old_events[keys])
    np.testing.assert_allclose(targets.mass_nll, old_events.mass_nll, atol=1e-12, rtol=0)
    stem = f"{site}_{date}"
    grid_path = output / f"{stem}.npz"
    report = read_json(output / f"{stem}.json")
    with np.load(grid_path, allow_pickle=False) as arrays:
        scores = likelihood_differences(arrays, archive_day, replay_day, targets)
        verify_report(report, grid_path, arrays, site, date)
    verify_late_history_rejected(command, folder, date)
    return {
        "site": site, "date": date, "history_events": inputs["history_count"],
        "target_events_used_only_for_verification": len(targets),
        "report_matches_grid": True, "late_history_rejected": True, **scores,
    }


def main():
    source = INDEPENDENT / "results"
    archive_days = pd.read_csv(source / "daily.csv", dtype={"site": str})
    archive_days = archive_days[archive_days["count"].eq("independent") & archive_days.space.eq("local_marked")]
    archive_events = pd.read_csv(source / "events.csv", dtype={"site": str, "event_id": str})
    archive_events = archive_events[archive_events.space.eq("local_marked")]
    replay_days = pd.read_csv(RESULTS / "daily.csv", dtype={"site": str})
    replay_days = replay_days[replay_days.arm.eq("joint")]
    replay_events = pd.read_csv(RESULTS / "events.csv", dtype={"site": str, "event_id": str})
    replay_events = replay_events[replay_events.arm.eq("joint")]
    output = RESULTS / "cases"
    with TemporaryDirectory(prefix="verify_joint_", dir=PROJECT) as directory:
        scratch = Path(directory)
        checks = [
            verify_case(site, date, scratch / site, output, archive_days, archive_events, replay_days, replay_events)
            for site, date in CASES
        ]
    write_json(RESULTS / "release_checks.json", checks)
    print("Two historical CLI forecasts reproduce the archived counts, XYZ masses and new joint scores.")


if __name__ == "__main__":
    main()
