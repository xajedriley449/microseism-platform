"""Conditional energy probabilities for a catalog event of at least 10,000 J."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


ENERGY_THRESHOLDS_J = (10_000, 30_000, 50_000, 100_000)
THRESHOLDS = np.asarray(ENERGY_THRESHOLDS_J, dtype=float)
LOG_THRESHOLDS = np.log10(THRESHOLDS)
LOG_WIDTHS = np.diff(LOG_THRESHOLDS)
BASELINE_PSEUDOCOUNT = 0.5
HISTORY_DAYS = 9
HISTORY_HALFLIFE_DAYS = 3.0
HISTORY_PRIOR_EVENTS = 12.0
TAIL_PRIOR_EVENTS = 8.0
TAIL_PRIOR_SCALE_LOG10 = 0.5


def band_index(energy_j):
    """Zero-based energy band, with lower edges included and -1 below 10,000 J."""
    return np.searchsorted(THRESHOLDS, energy_j, side="right") - 1


@dataclass(frozen=True)
class EnergyDistribution:
    """Uniform log-energy density within each bounded band and an open log tail."""

    band_probabilities: np.ndarray
    tail_scale_log10: float

    def survival(self, energy_j):
        """Probability of energy at or above the given threshold, in joules."""
        energy = np.asarray(energy_j, dtype=float)
        if np.isnan(energy).any() or (energy < 0).any():
            raise ValueError("Energy thresholds must be nonnegative")
        index = np.maximum(band_index(energy), 0)
        tail = index == len(THRESHOLDS) - 1
        log_energy = np.log10(np.maximum(energy, THRESHOLDS[0]))
        delta = log_energy - LOG_THRESHOLDS[index]
        bounded_index = np.minimum(index, len(LOG_WIDTHS) - 1)
        fraction_remaining = np.where(
            tail, np.exp(-delta / self.tail_scale_log10),
            np.maximum(1.0 - delta / LOG_WIDTHS[bounded_index], 0.0),
        )
        mass_above_band = np.r_[np.cumsum(self.band_probabilities[:0:-1])[::-1], 0.0]
        survival = mass_above_band[index] + self.band_probabilities[index] * fraction_remaining
        return np.where(energy <= THRESHOLDS[0], 1.0, survival)

    def quantile(self, probability):
        """Conditional energy quantile in joules."""
        probability = np.asarray(probability, dtype=float)
        if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
            raise ValueError("Quantile probabilities must lie in [0, 1]")
        cumulative = np.cumsum(self.band_probabilities)
        cumulative[-1] = 1.0
        index = np.searchsorted(cumulative, probability, side="left")
        prior_mass = np.r_[0.0, cumulative[:-1]]
        fraction = np.clip(
            (probability - prior_mass[index]) / self.band_probabilities[index], 0.0, 1.0,
        )
        tail = index == len(THRESHOLDS) - 1
        bounded_index = np.minimum(index, len(LOG_WIDTHS) - 1)
        with np.errstate(divide="ignore", over="ignore"):
            delta = np.where(
                tail, -self.tail_scale_log10 * np.log1p(-fraction),
                LOG_WIDTHS[bounded_index] * fraction,
            )
            energy = np.power(10.0, LOG_THRESHOLDS[index] + delta)
        return np.where(probability == 1.0, np.inf, energy)

    def log_density(self, energy_j, *, scale="log10_j"):
        """Log density on the log10(J) scale, or on the joule scale with its Jacobian."""
        energy = np.asarray(energy_j, dtype=float)
        if not np.isfinite(energy).all() or (energy < THRESHOLDS[0]).any():
            raise ValueError("Observed energy must be finite and at least 10,000 J")
        if scale not in ("log10_j", "j"):
            raise ValueError("Density scale must be 'log10_j' or 'j'")
        index = band_index(energy)
        tail = index == len(THRESHOLDS) - 1
        bounded_index = np.minimum(index, len(LOG_WIDTHS) - 1)
        delta = np.log10(energy) - LOG_THRESHOLDS[index]
        log_density = np.log(self.band_probabilities[index]) + np.where(
            tail, -np.log(self.tail_scale_log10) - delta / self.tail_scale_log10,
            -np.log(LOG_WIDTHS[bounded_index]),
        )
        if scale == "j":
            log_density -= np.log(energy) + np.log(np.log(10.0))
        return log_density


def predict_baseline(state):
    """Read the fitted site's fixed, training-only distribution."""
    return EnergyDistribution(
        np.asarray(state["baseline_band_probabilities"], dtype=float), state["tail_scale_log10"],
    )


def predict(state, history, issue_at):
    """Read the selected distribution from a pre-issue energy catalog."""
    baseline = predict_baseline(state)
    if state["method"] == "baseline":
        return baseline
    if state["method"] != "recent_energy_mix":
        raise ValueError(f"Unknown energy method {state['method']!r}")
    issue = pd.Timestamp(issue_at)
    dates = pd.to_datetime(history["date"]).dt.normalize()
    if (dates >= issue.normalize()).any():
        raise ValueError("Recent energy inputs must predate the issue day")
    age = (issue.normalize() - dates).dt.days.to_numpy()
    energy = history["energy_j"].to_numpy(dtype=float)
    within_window = (age >= 1) & (age <= state["history_days"]) & np.isfinite(energy)
    high = within_window & (energy >= THRESHOLDS[0])
    weights = np.exp2(-(age[high] - 1) / state["history_half_life_days"])
    counts = np.bincount(band_index(energy[high]), weights=weights, minlength=len(THRESHOLDS))
    mass = baseline.band_probabilities * state["history_prior_events"] + counts
    return EnergyDistribution(mass / mass.sum(), baseline.tail_scale_log10)


def fit(events, days, site):
    """Fit training marks and select the energy head by validation mark log loss."""
    if days["date"].duplicated().any():
        raise ValueError(f"{site}: duplicate dates in energy fitting days")
    eligible = days.loc[days["eligible"].astype(bool)]
    train_days = eligible.loc[eligible["split"] == "train", "date"]
    validation_days = eligible.loc[eligible["split"] == "validation", "date"]
    if train_days.empty or validation_days.empty or train_days.max() >= validation_days.min():
        raise ValueError(f"{site}: expected chronological train and validation days")
    energy = events.loc[events["date"] <= validation_days.max(), ["date", "energy_j"]].copy()
    energy["date"] = pd.to_datetime(energy["date"]).dt.normalize()
    finite_high = np.isfinite(energy["energy_j"]) & (energy["energy_j"] >= THRESHOLDS[0])
    energy = energy.loc[finite_high].sort_values("date").reset_index(drop=True)
    training = energy.loc[energy["date"].isin(train_days), "energy_j"].to_numpy()
    validation = energy.loc[energy["date"].isin(validation_days)]
    if len(training) == 0 or validation.empty:
        raise ValueError(f"{site}: missing high-energy marks in train or validation")

    train_counts = np.bincount(band_index(training), minlength=len(THRESHOLDS))
    baseline_mass = train_counts + BASELINE_PSEUDOCOUNT
    tail_sample = np.log10(training[training >= THRESHOLDS[-1]]) - LOG_THRESHOLDS[-1]
    tail_scale = (tail_sample.sum() + TAIL_PRIOR_EVENTS * TAIL_PRIOR_SCALE_LOG10) / (
        len(tail_sample) + TAIL_PRIOR_EVENTS
    )
    validation_counts = np.bincount(band_index(validation["energy_j"]), minlength=len(THRESHOLDS))
    state = {
        "site": str(site),
        "energy_thresholds_j": list(ENERGY_THRESHOLDS_J),
        "baseline_band_probabilities": (baseline_mass / baseline_mass.sum()).tolist(),
        "train_band_counts": train_counts.tolist(),
        "validation_band_counts": validation_counts.tolist(),
        "train_mark_count": int(len(training)),
        "validation_mark_count": int(len(validation)),
        "train_cutoff": str(days.loc[days["split"] == "train", "date"].max().date()),
        "validation_cutoff": str(days.loc[days["split"] == "validation", "date"].max().date()),
        "tail_scale_log10": float(tail_scale),
        "tail_prior_events": TAIL_PRIOR_EVENTS,
        "tail_prior_scale_log10": TAIL_PRIOR_SCALE_LOG10,
        "history_days": HISTORY_DAYS,
        "history_half_life_days": HISTORY_HALFLIFE_DAYS,
        "history_prior_events": HISTORY_PRIOR_EVENTS,
    }
    summary = []
    for method in ("baseline", "recent_energy_mix"):
        candidate = {**state, "method": method}
        band_loss = 0.0
        continuous_loss = 0.0
        for issue, observed in validation.groupby("date", sort=True):
            start = issue - pd.Timedelta(days=HISTORY_DAYS)
            recent = (energy["date"] >= start) & (energy["date"] < issue)
            history = energy.loc[recent]
            distribution = predict(candidate, history, issue)
            values = observed["energy_j"].to_numpy()
            band_loss -= np.log(distribution.band_probabilities[band_index(values)]).sum()
            continuous_loss -= distribution.log_density(values).sum()
        summary.append({
            "site": str(site), "method": method, "events": int(len(validation)),
            "band_nll": float(band_loss / len(validation)),
            "log10_j_density_nll": float(continuous_loss / len(validation)),
        })
    state["method"] = min(summary, key=lambda row: row["band_nll"])["method"]
    for row in summary:
        row["selected"] = row["method"] == state["method"]
    return state, summary
