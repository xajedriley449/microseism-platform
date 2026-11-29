"""Standalone daily expected-count inference from frozen v1 parameters."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


SCHEMA = "independent_forecast_count_v1"
METHODS = ("history9", "recent_day", "mining_recent_day")
MINING_COLUMNS = ("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m")
WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_METADATA = WORKSPACE / "chazhi_st_event_process/results/v1/run_metadata.json"


def load_count_packet(site, method, metadata_path=None):
    """Read a JSON-ready fitted head without accessing any outcome scores."""
    site = str(site)
    if method not in METHODS:
        raise ValueError(f"Unsupported count method: {method}")
    source = Path(metadata_path) if metadata_path is not None else DEFAULT_METADATA
    content = source.read_bytes()
    archived = json.loads(content.decode("utf-8-sig"))["sites"][site]
    temporal = archived["temporal"]
    packet = {
        "schema": SCHEMA,
        "site": site,
        "method": method,
        "calendar_start": archived["catalog"]["calendar"][0],
        "forecast_hours": 24,
        "energy_threshold_j": temporal["cd_energy_threshold_j"],
        "mining_columns": list(MINING_COLUMNS) if method == "mining_recent_day" else [],
        "fit": {},
        "parameter_source": str(source.resolve()),
        "parameter_sha256": hashlib.sha256(content).hexdigest(),
    }
    if method != "history9":
        model = temporal["models"][method]
        if not model["converged"]:
            raise ValueError(f"Archived fit did not converge for {site}/{method}")
        packet["fit"] = {
            field: model[field]
            for field in ("background_coefficients", "recent_scale_per_history_mass", "half_life_days")
        }
    if method == "mining_recent_day":
        packet["fit"]["mining_scalers"] = temporal["mining_scalers"]
    return packet


def _mining_features(columns, scalers, values):
    features = [1.0]
    for scaler in scalers:
        name = columns[scaler["column"]]
        raw = values.get(name)
        if raw is not None:
            raw = float(raw)
            if math.isinf(raw):
                raise ValueError(f"Expected finite {name} or a missing value")
        known = raw is not None and not math.isnan(raw)
        if scaler["train_sd"] > 1e-10:
            standardized = (raw - scaler["train_median"]) / scaler["train_sd"] if known else 0.0
            features.append(min(8.0, max(-8.0, standardized)))
        if scaler["missing_indicator"]:
            features.append(float(not known))
    return features


def predict_count(packet, history_counts, mining=None):
    """Predict recorded C+D count for the next day from a complete past prefix.

    `history_counts` contains one count per calendar day, in order, from the
    packet's calendar start through D−1. A zero is a count of records, and its
    interpretation requires separate coverage evidence. `mining`, if present,
    contains the already aligned D−2 and earlier aggregates named by the packet.
    """
    if packet["schema"] != SCHEMA or packet["method"] not in METHODS:
        raise ValueError("Unsupported count packet")
    counts = []
    for raw in history_counts:
        value = float(raw)
        if not value.is_integer() or value < 0.0:
            raise ValueError("Daily history counts must be finite nonnegative integers")
        counts.append(value)

    method = packet["method"]
    if method == "history9":
        return sum(counts[-9:]) / 9.0 + 1e-6

    fit = packet["fit"]
    features = [1.0]
    if method == "mining_recent_day":
        features = _mining_features(packet["mining_columns"], fit["mining_scalers"], mining or {})
    linear = math.fsum(
        coeff * feature for coeff, feature in zip(fit["background_coefficients"], features, strict=True)
    )
    background = math.exp(min(24.0, max(-24.0, linear)))

    beta = math.log(2.0) / fit["half_life_days"]
    midnight_decay = math.exp(-beta)
    noon_to_midnight = math.exp(-0.5 * beta)
    history = 0.0
    for count in counts:
        history = count * noon_to_midnight + history * midnight_decay
    rate = background + fit["recent_scale_per_history_mass"] * history
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("Count packet returned a nonpositive or nonfinite mean")
    return rate
