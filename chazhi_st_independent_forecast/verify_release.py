"""Exercise the public release entry point with pre-issue historical inputs."""

import csv
import json
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from compare import COHORTS, EVENT_PROCESS, MINING_COLUMNS, PROJECT, RESULTS, SPATIAL, actual_counts


sys.path[:0] = [str(EVENT_PROCESS), str(SPATIAL)]
from catalog import load_site
from frozen_v3 import load_frozen


BEIJING = timezone(timedelta(hours=8))
CASES = (("6306", "2023-04-15"), ("1208", "2023-04-01"))


def write_rows(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prior_inputs(site, issue, folder):
    issue_idx = site.dates.index(issue)
    d = site.times.astype(int)
    history_indices = np.flatnonzero((d >= issue_idx - 9) & (d < issue_idx))
    origin = datetime.combine(site.dates[0], time.min, tzinfo=BEIJING)
    coords = ("local_x_m", "local_y_m", "z_m")
    events = []
    for j in history_indices:
        timestamp = origin + timedelta(days=float(site.times[j]))
        events.append({"event_id": site.event_ids[j], "timestamp": timestamp.isoformat(sep=" "),
                       "energy_j": site.energy_j[j], **dict(zip(coords, site.xyz[j], strict=True))})
    write_rows(folder / "events.csv", events, ["event_id", "timestamp", "energy_j", *coords])

    common = pd.read_csv(COHORTS / "days.csv", dtype={"site": str})
    common = common[common.site.eq(site.name)].set_index("date")
    counts = actual_counts(site)
    history_rows = []
    for i, day in enumerate(site.dates[:issue_idx]):
        day_label = day.isoformat()
        row = common.loc[day_label]
        if row.catalog_records > 0:
            status = "recorded"
        elif row.sos_full_day_count == 0:
            status = "sos_confirmed_zero"
        else:
            status = "coverage_unknown"
        history_rows.append({"date": day_label, "n_cd": int(counts[i]), "status": status})
    write_rows(folder / "counts.csv", history_rows, ["date", "n_cd", "status"])
    write_rows(folder / "coverage.csv", [{k: row[k] for k in ("date", "status")} for row in history_rows[-9:]],
               ["date", "status"])
    mining = {key: float(value) if np.isfinite(value) else None
              for key, value in zip(MINING_COLUMNS, site.mining[issue_idx], strict=True)}
    mining["date"] = (issue - timedelta(days=2)).isoformat()
    (folder / "mining.json").write_text(json.dumps(mining), encoding="utf-8")
    return history_indices


def check_case(site_name, label, scratch, daily, events):
    site = load_site(site_name)
    issue = next(day for day in site.dates if day.isoformat() == label)
    issue_index = site.dates.index(issue)
    folder = scratch / site_name
    folder.mkdir()
    previous = prior_inputs(site, issue, folder)
    face = load_frozen(site).face[issue_index]
    commands = [
        sys.executable, "-B", str(PROJECT / "release.py"), "--site", site_name, "--date", label,
        "--events", str(folder / "events.csv"), "--coverage", str(folder / "coverage.csv"),
        "--count-history", str(folder / "counts.csv"), "--mining", str(folder / "mining.json"),
        "--output", str(folder),
    ]
    if np.isfinite(face):
        commands.extend(["--face-x-d2", str(face)])
    subprocess.run(commands, cwd=PROJECT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"}, check=True)
    reference = daily[daily.site.eq(site_name) & daily.date.eq(label)
                      & daily["count"].eq("independent") & daily.space.eq("local_marked")].iloc[0]
    target = events[events.site.eq(site_name) & events.date.eq(label) & events.space.eq("local_marked")]
    grid_path = folder / f"{site_name}_{label}_local_marked.npz"
    with np.load(grid_path, allow_pickle=False) as saved:
        mu = float(saved["mu_cd"])
        p = saved["p_xyz"]
        counts = saved["expected_count_xyz"]
        indices = tuple(target[axis].to_numpy(int) for axis in ("ix", "iy", "iz"))
        residual = float(abs(-np.log(p[indices].astype(float)) - target.mass_nll).max())
        np.testing.assert_allclose(mu, reference.mu_cd, rtol=0, atol=1e-12)
        np.testing.assert_allclose(p.sum(dtype=np.float64), 1.0, rtol=0, atol=2e-7)
        np.testing.assert_allclose(counts.sum(dtype=np.float64), mu, rtol=5e-7, atol=1e-10)
        np.testing.assert_allclose(counts[indices], mu * p[indices], rtol=2e-7, atol=1e-12)
        if residual > 2e-6:
            raise ValueError(f"Standalone spatial scores do not reproduce the batch on {site_name}")
        returned = {"site": site_name, "date": label, "history_event_count": len(previous),
                    "count_model_mu": mu, "probability_sum": float(p.sum(dtype=np.float64)),
                    "expected_count_sum": float(counts.sum(dtype=np.float64)),
                    "target_events_used_only_for_verification": len(target), "max_cell_nll_difference": residual}
    return returned


def main():
    daily = pd.read_csv(RESULTS / "daily.csv", dtype={"site": str})
    events = pd.read_csv(RESULTS / "events.csv", dtype={"site": str, "event_id": str})
    with TemporaryDirectory(prefix="standalone_verify_", dir=PROJECT) as path:
        scratch = Path(path).resolve()
        if scratch.parent != PROJECT:
            raise ValueError("Release verification scratch path must be in the dedicated project")
        checks = [check_case(site, label, scratch, daily, events) for site, label in CASES]
    (RESULTS / "release_case_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Standalone release reproduces both historical cases")


if __name__ == "__main__":
    main()
