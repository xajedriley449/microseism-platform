"""Transfer frozen time and energy heads to the CHIM 402 spatial replay events."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

import energy_head
import time_head
from model import INDEPENDENT, PROJECT, RESULTS, SITES, before_issue, read_json, sha, write_json


SOURCE = INDEPENDENT / "replacement_check" / "chim_402"
PROTOCOL_SHA = "0ac2898630387752b462dd1093076b9f35bd3920cd68b4d1977ec0a9f4e04fe9"
SPATIAL_SCORES_SHA = "bf2947c3fe05de748dc1d4315b8dba78ceb4d8b1cc6e45cc18fe355a5378fe03"
BOOTSTRAP_SEED = 402
BOOTSTRAP_REPLICATES = 10_000
BLOCK_DAYS = 14
LOSS_COLUMNS = (
    "time_nll", "uniform_time_nll", "source_clock_nll",
    "energy_band_nll", "source_energy_band_nll", "energy_log10_j_nll", "source_energy_log10_j_nll",
)


def load_targets():
    """Recover the exact spatial replay cohort and the input history."""
    module = importlib.util.spec_from_file_location("chim402_data", SOURCE / "replay.py")
    original = importlib.util.module_from_spec(module)
    module.loader.exec_module(original)
    locked = json.loads(original.verified_bytes(SOURCE / "protocol.json", PROTOCOL_SHA))
    source_frame = original.load_source(locked)
    early = original.dates(locked["development_dates_inclusive"])
    later = original.dates(locked["later_catalogue_dates_inclusive"])
    eligible = original.dates(locked["target_dates_inclusive"])
    if not early.isin(source_frame.day).all() or not later.isin(source_frame.day).all():
        raise ValueError("Source catalogue is missing a required day")
    domain_low, domain_high = original.configure_grid(
        SimpleNamespace(), source_frame.loc[source_frame.day.isin(early)], locked,
    )
    positions = source_frame[original.XYZ].to_numpy()
    in_domain = ((positions >= domain_low) & (positions < domain_high)).all(axis=1)
    frame = source_frame.loc[in_domain].rename(columns={"day": "date", "time": "event_time"})
    frame = frame.reset_index(drop=True)
    targets = frame.loc[frame.date.isin(eligible) & frame.energy_j.ge(locked["high_threshold_j"])]
    if len(targets) != 66 or targets.date.nunique() != 51:
        raise ValueError("Expected the frozen 66 targets in 51 days")
    expected_keys = targets[["date", "source_row"]].sort_values(["date", "source_row"]).reset_index(drop=True)
    spatial_path = SOURCE / "results" / "event_scores.csv"
    original.verified_bytes(spatial_path, SPATIAL_SCORES_SHA)
    spatial = pd.read_csv(spatial_path, parse_dates=["date"])
    for method in locked["methods"]:
        arm = spatial.loc[spatial.method.eq(method), ["date", "source_row"]]
        keys = arm.sort_values(["date", "source_row"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(keys, expected_keys)
    return locked, frame, targets, eligible


def load_heads(site):
    path = RESULTS / f"{site}_heads.json"
    state = read_json(path)
    if any(component["site"] != site for component in (state, state["time"], state["energy"])):
        raise ValueError(f"Unexpected head workface in {path}")
    for filename in ("time_head.py", "energy_head.py"):
        recorded = next(value for key, value in state["sources_sha256"].items()
                        if key.replace("\\", "/").endswith(f"/{filename}"))
        if recorded != sha(PROJECT / filename):
            raise ValueError(f"{site}: {filename} changed after source head calibration")
    return state, sha(path)


def score_site(site, packet, frame, targets):
    results = []
    for issue, observed in targets.groupby("date", sort=True):
        history = before_issue(frame, issue)
        if not history.event_time.lt(issue).all():
            raise ValueError(f"Target-window event in history for {issue.date()}")
        observed = observed.copy()
        observed["source_site"] = site
        observed["history_records"] = len(history)
        observed["time_model"] = packet["time"]["selected"]
        observed["energy_model"] = packet["energy"]["method"]
        clock_bin = observed.event_time.dt.hour.to_numpy() // 6
        energy_bins = energy_head.band_index(observed.energy_j.to_numpy())
        time_mass = time_head.predict(packet["time"], history, issue)
        clock_mass = time_head.predict(packet["time"], history, issue, model="clock_histogram")
        energy = energy_head.predict(packet["energy"], history, issue)
        source_energy = energy_head.predict_baseline(packet["energy"])
        observed["time_bin"] = clock_bin
        observed["energy_bin"] = energy_bins
        observed["time_nll"] = -np.log(time_mass[clock_bin])
        observed["uniform_time_nll"] = np.log(4.0)
        observed["source_clock_nll"] = -np.log(clock_mass[clock_bin])
        observed["energy_band_nll"] = -np.log(energy.band_probabilities[energy_bins])
        observed["source_energy_band_nll"] = -np.log(source_energy.band_probabilities[energy_bins])
        observed["energy_log10_j_nll"] = -energy.log_density(observed.energy_j)
        observed["source_energy_log10_j_nll"] = -source_energy.log_density(observed.energy_j)
        results.append(observed.drop(columns=["X", "Y", "Z"]))
    scores = pd.concat(results, ignore_index=True)
    if not np.isfinite(scores[list(LOSS_COLUMNS)]).all().all():
        raise ValueError(f"{site}: nonfinite conditional loss")
    return scores


def compare(scores, eligible):
    """Resample the same fixed calendar blocks for candidate and reference."""
    n_blocks = int((eligible[-1] - eligible[0]).days // BLOCK_DAYS + 1)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        n_blocks, size=(BOOTSTRAP_REPLICATES, n_blocks),
    )
    rows = []
    comparisons = (
        ("time_nll", "uniform_time_nll"), ("time_nll", "source_clock_nll"),
        ("energy_band_nll", "source_energy_band_nll"),
        ("energy_log10_j_nll", "source_energy_log10_j_nll"),
    )
    for site, events in scores.groupby("source_site"):
        blocks = (events.date - eligible[0]).dt.days.to_numpy() // BLOCK_DAYS
        counts = np.bincount(blocks, minlength=n_blocks)
        denominator = counts[draws].sum(axis=1)
        for selected, reference in comparisons:
            delta = events[selected] - events[reference]
            block_sums = np.bincount(blocks, weights=delta, minlength=n_blocks)
            valid = denominator > 0
            bootstrap = block_sums[draws].sum(axis=1)[valid] / denominator[valid]
            lo, hi = np.quantile(bootstrap, [0.025, 0.975])
            rows.append({
                "source_site": site, "selected_loss": selected, "reference_loss": reference,
                "delta_nll": delta.mean(), "ci025": lo, "ci975": hi, "event_blocks": int((counts > 0).sum()),
                "calendar_blocks": n_blocks, "valid_draws": int(valid.sum()),
            })
    return pd.DataFrame(rows)


def main():
    locked, frame, targets, eligible = load_targets()
    packets = {site: load_heads(site) for site in SITES}
    scores = pd.concat([score_site(site, packet, frame, targets)
                        for site, (packet, _) in packets.items()], ignore_index=True)
    summary = scores.groupby(["source_site", "time_model", "energy_model"], as_index=False).agg(
        events=("source_row", "size"), positive_days=("date", "nunique"),
        **{name: (name, "mean") for name in LOSS_COLUMNS},
    )
    paired = compare(scores, eligible)
    audit = {
        "source_url": locked["source_url"],
        "source_sha256": locked["source_sha256"],
        "source_protocol_sha256": PROTOCOL_SHA,
        "source_spatial_scores_sha256": SPATIAL_SCORES_SHA,
        "head_packets_sha256": {site: digest for site, (_, digest) in packets.items()},
        "eligible_dates_inclusive": locked["target_dates_inclusive"],
        "eligible_dates": len(eligible),
        "common_events": len(targets),
        "common_event_days": int(targets.date.nunique()),
        "observed_time_bin_counts": np.bincount(targets.event_time.dt.hour // 6, minlength=4).tolist(),
        "observed_energy_band_counts": np.bincount(energy_head.band_index(targets.energy_j), minlength=4).tolist(),
        "block_days": BLOCK_DAYS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "use": "Frozen cross-workface scoring conditional on a recorded high-energy event; no external fitting.",
        "limits": [
            "These dates were previously scored for conditional spatial forecasts.",
            "A source record on a day does not establish continuous monitoring or an observed zero.",
            "Workbook clock is interpreted as local China time; first-arrival times are unavailable.",
            "Workbook energy is interpreted as joules based on the associated figure; cross-mine calibration is unknown.",
            "The workbook has no blast or source-type labels.",
        ],
    }
    for name, table in (("events", scores), ("summary", summary), ("paired", paired)):
        table.to_csv(RESULTS / f"external_402_{name}.csv", index=False)
    write_json(RESULTS / "external_402_audit.json", audit)
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
