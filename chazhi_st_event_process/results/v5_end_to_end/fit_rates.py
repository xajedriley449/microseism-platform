"""Freeze independent C+D rate fits before the v5 spatial and count replay."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammaln


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog import load_site
from temporal import MINING_RIDGE, _fit_daily, _mining_design


HALF_LIVES = (0.5, 1.0, 2.0, 4.0, 9.0)
HEADS = ("recent", "advance_recent")
SUPPORT = {"6306": ("strict", (433, 415), (119, 33)),
           "1208": ("primary", (241, 83), (31, 56))}
LOOKBACK_DAYS = 9
THRESHOLD_J = 10000.0
BEIJING = timezone(timedelta(hours=8))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _protocol():
    locked = _read_json(OUT / "protocol_lock.json")
    if _sha(OUT / locked["protocol"]) != locked["sha256"]:
        raise ValueError("The v5 locked protocol changed")
    return locked


def _code_hashes():
    return {path.relative_to(ROOT).as_posix(): _sha(path)
            for path in (Path(__file__), ROOT / "catalog.py", ROOT / "temporal.py")}


def _history(site, stop):
    end = np.searchsorted(site.times, stop, side="left")
    available = site.times[:end][site.energy_j[:end] >= THRESHOLD_J]
    days = np.arange(stop)
    first = np.searchsorted(available, days - LOOKBACK_DAYS, side="left")
    before_release = np.searchsorted(available, days, side="left")
    return available, days, first, before_release


def _recent(history, half_life):
    available, days, first, before_release = history
    beta = np.log(2.0) / half_life
    return np.array([np.exp(-beta * (day - available[i:j])).sum()
                     for day, i, j in zip(days, first, before_release, strict=True)])


def _restore_design(mining, scalers):
    columns = [np.ones(len(mining))]
    for spec in scalers:
        feature = mining[:, spec["column"]]
        known = np.isfinite(feature)
        scale = spec["train_sd"]
        if scale > 1e-10:
            standardized = np.where(known, (feature - spec["train_median"]) / scale, 0.0)
            columns.append(np.clip(standardized, -8.0, 8.0))
        if spec["missing_indicator"]:
            columns.append((~known).astype(float))
    return np.column_stack(columns)


def _predict(design, recent, record):
    coefficients = np.asarray(record["background_coefficients"])
    rate = np.exp(np.clip(design @ coefficients, -24, 24))
    rate += record["recent_scale_per_history_mass"] * recent
    if (rate <= 0).any() or not np.isfinite(rate).all():
        raise ValueError("The frozen rate fit produced invalid means")
    return rate


def _nll(rate, counts):
    return float(np.mean(rate - counts * np.log(rate) + gammaln(counts + 1)))


def _rank(candidate):
    return candidate["validation_nll_scaled"], HEADS.index(candidate["head"]), -candidate["half_life_days"]


def fit_site(site, protocol):
    name = site.name
    scope, train_expected, validation_expected = SUPPORT[name]
    stop = int(np.flatnonzero(site.split == "validation")[-1]) + 1
    split = site.split[:stop]
    eligible = getattr(site, scope)[:stop]
    train = eligible & (split == "train")
    validation = eligible & (split == "validation")
    history = _history(site, stop)
    train_and_validation_events = history[0]
    counts = np.bincount(train_and_validation_events.astype(int), minlength=stop)
    if (int(train.sum()), int(counts[train].sum())) != train_expected or (
            int(validation.sum()), int(counts[validation].sum())) != validation_expected:
        raise ValueError(f"Training or validation support no longer matches the lock for {name}")

    mining = site.mining[:stop]
    advance_design, scalers = _mining_design(mining, train)
    np.testing.assert_array_equal(advance_design, _restore_design(mining, scalers))
    designs = {"recent": advance_design[:, :1], "advance_recent": advance_design}
    baseline = float(counts[train].mean())
    targets = counts[validation]
    candidates = []
    for half_life in HALF_LIVES:
        recent = _recent(history, half_life)
        for head, design in designs.items():
            unscaled, fitted = _fit_daily(design, counts, train, baseline, recent)
            state = {"head": head, "half_life_days": half_life, **fitted,
                     "validation_nll_unscaled": None, "validation_nll_scaled": None,
                     "validation_observed_total": int(targets.sum()), "validation_unscaled_total": None,
                     "scale": None, "validation_scaled_total": None}
            if fitted["converged"]:
                np.testing.assert_allclose(_predict(design, recent, state), unscaled, rtol=4e-14, atol=1e-15)
                mean = unscaled[validation]
                factor = float(targets.sum() / mean.sum())
                if not np.isfinite(factor) or factor <= 0.0:
                    raise ValueError(f"Invalid locked validation scale for {name}/{head}/{half_life}")
                calibrated = factor * mean
                state.update(validation_nll_unscaled=_nll(mean, targets),
                             validation_nll_scaled=_nll(calibrated, targets), scale=factor,
                             validation_unscaled_total=float(mean.sum()), validation_scaled_total=float(calibrated.sum()))
            candidates.append(state)
    ranked = sorted((candidate for candidate in candidates if candidate["converged"]), key=_rank)
    by_head = {head: next(candidate for candidate in ranked if candidate["head"] == head) for head in HEADS}
    ranks = {(row["head"], row["half_life_days"]): i for i, row in enumerate(ranked, start=1)}
    selected = ranked[0]

    path = OUT / name
    path.mkdir(exist_ok=True)
    scores_file = path / "validation_candidates.csv"
    with scores_file.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ("site", "rank", "selected", "best_in_head", "head", "half_life_days", "converged", "optimizer_message",
                  "validation_nll_unscaled", "validation_nll_scaled", "scale", "validation_observed_total",
                  "validation_unscaled_total", "validation_scaled_total")
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in ranked + [candidate for candidate in candidates if not candidate["converged"]]:
            writer.writerow({"site": name, "rank": ranks.get((row["head"], row["half_life_days"])),
                             "selected": int(row is selected), "best_in_head": int(row is by_head[row["head"]]), **row})

    state_file = path / "fit_state.json"
    state = {"site": name, "cohort": scope, "protocol_lock": protocol, "code_sha256": _code_hashes(),
             "site_source_sha256": site.source_hashes, "fit_natural_calendar_through": site.dates[stop - 1].isoformat(),
             "train_dates": [site.dates[i].isoformat() for i in np.flatnonzero(train)],
             "validation_dates": [site.dates[i].isoformat() for i in np.flatnonzero(validation)],
             "training_days": train_expected[0], "training_cd_events": train_expected[1],
             "validation_days": validation_expected[0], "validation_cd_events": validation_expected[1],
             "advance_scalers": scalers, "ridge": MINING_RIDGE, "history_days": LOOKBACK_DAYS,
             "energy_threshold_j": THRESHOLD_J, "candidate_half_lives_days": HALF_LIVES,
             "release_window": "Asia/Shanghai 00:00; use [D-9,D) catalogue history; site.mining already D-2 aligned",
             "scale_rule": "validation-only sum observed C+D / sum unscaled predicted means",
             "selection_rule": "minimum validation NLL after scaling; exact ties prefer recent then longer half-life",
             "converged_candidates": len(ranked), "selected": selected, "by_head": by_head}
    _write_json(state_file, state)
    locked = {"site": name, "protocol_sha256": protocol["sha256"], "locked_at_beijing": datetime.now(BEIJING).isoformat(timespec="seconds"),
              "sha256": {file.name: _sha(file) for file in (state_file, scores_file)}}
    _write_json(path / "fit_lock.json", locked)
    print(f"{name}: locked {selected['head']} half-life={selected['half_life_days']:g}d "
          f"scale={selected['scale']:.9g}, validation NLL={selected['validation_nll_scaled']:.9g}")


def predict_rates(site, state):
    """Use archived coefficients on causal windows without fitting or scaling anew."""
    if site.name != state["site"]:
        raise ValueError("The frozen rate parameters belong to a different site")
    history = _history(site, len(site.dates))
    design = _restore_design(site.mining, state["advance_scalers"])
    designs = {"recent": design[:, :1], "advance_recent": design}
    rates = {}
    raw = {}
    for head in HEADS:
        settings = state["by_head"][head]
        raw[head] = _predict(designs[head], _recent(history, settings["half_life_days"]), settings)
        rates[head] = settings["scale"] * raw[head]
    selected = state["selected"]
    if selected != state["by_head"][selected["head"]]:
        raise ValueError("The selected model does not match the frozen head winner")
    rates["selected"] = rates[selected["head"]]
    rates["selected_unscaled"] = raw[selected["head"]]
    rates["history9"] = (history[3] - history[2]) / LOOKBACK_DAYS + 1e-6
    return rates


def load_fit(site):
    """Verify locked fitting files and recover the five count forecasts."""
    path = OUT / site.name
    locked = _read_json(path / "fit_lock.json")
    protocol = _protocol()
    if (locked["site"] != site.name or locked["protocol_sha256"] != protocol["sha256"] or
            set(locked["sha256"]) != {"fit_state.json", "validation_candidates.csv"}):
        raise ValueError("The rate lock does not match the site or protocol")
    for name, expected in locked["sha256"].items():
        if _sha(path / name) != expected:
            raise ValueError(f"The locked fitting file changed: {path / name}")
    state = _read_json(path / "fit_state.json")
    if (state["site"] != site.name or state["protocol_lock"] != protocol or
            state["site_source_sha256"] != site.source_hashes or state["code_sha256"] != _code_hashes()):
        raise ValueError("The rate model no longer matches the locked catalog, protocol or implementation")
    meta = {**locked, "lock_sha256": _sha(path / "fit_lock.json"),
            "paths": {file.name: file.relative_to(ROOT).as_posix()
                      for file in (path / "fit_lock.json", path / "fit_state.json", path / "validation_candidates.csv")}}
    return predict_rates(site, state), state, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SUPPORT)
    args = parser.parse_args()
    protocol = _protocol()
    for name in (args.site,) if args.site else SUPPORT:
        fit_site(load_site(name), protocol)


if __name__ == "__main__":
    main()
