"""Test a fixed two-day-lag calibration of the frozen neural and Route 3 means."""

from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

import count_model as fit


ROOT = Path(__file__).resolve().parent
CHALLENGE = ROOT.parent
OUT = fit.OUT / "online"
sys.path.insert(0, str(fit.V5))
from fit_rates import load_fit
from windows import load_windows


HALF_LIFE = 28.0
PSEUDO_COUNT = 12.0
EARLIEST_LAG = 2
LIMITS = (0.5, 2.0)


def frozen_neural(site):
    path = fit.OUT / site.name
    lock = json.loads((path / "fit_lock.json").read_text(encoding="utf-8"))
    if lock["weights_sha256"] != fit.hashes(path / "weights.pt") or lock["source_sha256"] != site.source_hashes:
        raise ValueError("Frozen neural reduction was changed")
    cfg = lock["winners"]["overall"]
    raw, anchors, _, _, _ = fit.site_arrays(site, False)
    median, scale = np.asarray(lock["median"]), np.asarray(lock["scale"])
    std = np.clip((np.where(np.isfinite(raw), raw, median) - median) / scale, -5, 5)
    x = torch.from_numpy(std[:, :22] if cfg["kind"] == "daily" else std)
    anchor = torch.from_numpy(anchors[:, cfg["anchor"]]) if cfg["anchor"] >= 0 else torch.ones(len(x), dtype=x.dtype)
    states = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)["overall"]
    members = []
    for state in states:
        model = fit.CountNet(x.shape[1], cfg["anchor"] >= 0).to(dtype=torch.float64)
        model.load_state_dict(state)
        with torch.no_grad():
            members.append(model(x, anchor).numpy())
    return cfg["scale"] * np.mean(members, axis=0)


def factor(day, actual, predictions):
    # Reports for at most D−2 contribute; later entries may exist in the replay archive.
    origin = date.fromisoformat(day)
    earlier = [(origin - date.fromisoformat(past)).days for past in predictions]
    support = np.asarray(earlier) >= EARLIEST_LAG
    past = [key for key, use in zip(predictions, support, strict=True) if use]
    if not past:
        return 1.0
    weights = np.exp(-np.log(2.0) * np.asarray(earlier)[support] / HALF_LIFE)
    denominator = PSEUDO_COUNT + np.dot(weights, [predictions[key] for key in past])
    numerator = PSEUDO_COUNT + np.dot(weights, [actual[key] for key in past])
    return float(np.clip(numerator / denominator, *LIMITS))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"
    protocol = {"half_life_days": HALF_LIFE, "pseudo_count": PSEUDO_COUNT, "minimum_lag_days": EARLIEST_LAG,
                "limits": LIMITS, "rule": "fixed diagnostic set after initial neural experiment, no calibration-grid tuning",
                "coverage": "past valid strict validation days, strict test days, and 1208 SOS confirmed stress days",
                "code_sha256": fit.hashes(Path(__file__))}
    if not protocol_path.exists():
        fit.write_json(protocol_path, protocol)
    elif json.loads(protocol_path.read_text(encoding="utf-8")) != json.loads(json.dumps(protocol)):
        raise ValueError("Fixed calibration protocol changed")
    torch.set_num_threads(2)
    rows = []
    locked_dates = pd.read_csv(CHALLENGE / "results/count_forecasts.csv", dtype={"site": str})
    choices = pd.read_csv(CHALLENGE / "route3/mixture_scores.csv", dtype={"site": str})
    for name in fit.EXPECTED:
        site = fit.load_site(name)
        _, _, observed, _, validation = fit.site_arrays(site, False)
        pred_net = frozen_neural(site)
        rate, _, _ = load_fit(site)
        by_idx = {d.isoformat(): i for i, d in enumerate(site.dates)}
        scored, _, _ = load_windows(site)
        known = {day.isoformat(): int(observed[i]) for i, day in enumerate(site.dates) if validation[i]}
        known.update(scored["common"])
        if name == "1208":
            known.update(scored["zero_stress_57"])
        anchor = "HM_D2" if name == "6306" else "H0_thesis"
        fitted = choices[(choices.site == name) & (choices.part == "count") & (choices.scope == "common") &
                         (choices.anchor == anchor) & (choices.chosen_by_validation == 1)]
        if len(fitted) != 1:
            raise ValueError(f"Fixed mixture selection unavailable: {name}")
        stored = locked_dates[(locked_dates.site == name) & (locked_dates.method == anchor)]
        ref = {(row.cohort, row.date): row.mu for row in stored.itertuples()}
        for model, forecasts in (("neural_adaptive", pred_net), ("route3_adaptive_same_rule", rate["selected"])):
            old = dict((day, forecasts[by_idx[day]]) for day in known)
            for cohort, truth in scored.items():
                for day, count in truth.items():
                    mult = factor(day, known, old)
                    truncated = {key: value for key, value in old.items()
                                 if (date.fromisoformat(day) - date.fromisoformat(key)).days >= EARLIEST_LAG}
                    np.testing.assert_allclose(mult, factor(day, known, truncated), atol=1e-12, rtol=0)
                    rows.append({"site": name, "window": cohort, "method": model, "date": day, "n_cd": count,
                                 "mu": float(forecasts[by_idx[day]] * mult), "scale": mult})
        weight = float(fitted.route3_weight.iloc[0])
        for cohort, truth in scored.items():
            for day, count in truth.items():
                if (cohort, day) in ref:
                    mu = (1-weight)*ref[cohort, day] + weight*rate["selected"][by_idx[day]]
                    rows.append({"site": name, "window": cohort, "method": "original_mlp_count_mix", "date": day,
                                 "n_cd": count, "mu": mu, "scale": 1.0})
    fit.write_csv(OUT / "daily_forecasts.csv", rows)


if __name__ == "__main__":
    main()
