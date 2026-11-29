"""Scalar loading/relaxation model and forward-only pressure observation updates."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Parameters:
    tau_days: int
    process_over_observation: float
    pressure_mean_mpa: float
    pressure_sd_mpa: float
    intercept_z: float
    loading_z_per_m: float

    @property
    def retention(self):
        return np.exp(-1 / self.tau_days)

    def without_loading(self):
        return replace(self, intercept_z=0.0, loading_z_per_m=0.0)


def retained_advance(advance, retention):
    accum = np.empty(len(advance))
    state = 0.0
    for day, metres in enumerate(advance):
        state = retention * state + metres
        accum[day] = state
    return accum


def estimate_loading(advance, observations, train, tau):
    measured = observations.loc[train].dropna()
    mean_mpa = measured.mean()
    sd_mpa = measured.std(ddof=0)
    if len(measured) < 2 or not sd_mpa > 0:
        raise ValueError("Training pressure must contain at least two distinct retained observations")
    z = (measured.to_numpy() - mean_mpa) / sd_mpa
    accumulation = pd.Series(
        retained_advance(advance.to_numpy(), np.exp(-1 / tau)), index=advance.index
    ).loc[measured.index].to_numpy()
    centered = accumulation - accumulation.mean()
    variation = centered @ centered
    beta = max(0.0, float(centered @ z) / variation) if variation > 0 else 0.0
    intercept = float(z.mean() - beta * accumulation.mean())
    return Parameters(tau, 0.0, float(mean_mpa), float(sd_mpa), intercept, beta)


def forecast(advance, observations, parameters, assimilate, lag=2):
    """Filter on report-date axis; issue using only the posterior through D−lag."""
    p = parameters
    phi, q, beta = p.retention, p.process_over_observation, p.loading_z_per_m
    pace = advance.to_numpy()
    observed_z = ((observations - p.pressure_mean_mpa) / p.pressure_sd_mpa).to_numpy()
    state = 0.0
    variance = 1.0
    past_state = np.empty(len(advance))
    innovation = np.full(len(advance), np.nan)
    gains = np.zeros(len(advance))
    for day, (metres, measured) in enumerate(zip(pace, observed_z)):
        state = phi * state + beta * metres
        variance = phi**2 * variance + q
        if assimilate and np.isfinite(measured):
            innovation[day] = measured - p.intercept_z - state
            gains[day] = variance / (variance + 1)
            state += gains[day] * innovation[day]
            variance *= 1 - gains[day]
        past_state[day] = state
    projection = phi**lag * past_state[:-lag] + beta * pace[:-lag] * sum(phi**day for day in range(lag))
    z = np.r_[np.full(lag, np.nan), p.intercept_z + projection]
    return pd.DataFrame({
        "pressure_mpa": p.pressure_mean_mpa + p.pressure_sd_mpa * z,
        "pressure_z": z,
        "innovation_z_on_cutoff": np.r_[np.full(lag, np.nan), innovation[:-lag]],
        "gain_on_cutoff": np.r_[np.full(lag, np.nan), gains[:-lag]],
        "advance_scenario_m_per_day": np.r_[np.full(lag, np.nan), pace[:-lag]],
    }, index=advance.index)
