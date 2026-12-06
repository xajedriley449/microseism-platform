"""Replay KJ743 readings without carrying state across sensor identities."""

from dataclasses import dataclass
from datetime import timedelta
from math import exp, expm1


SCENARIOS = ("cutoff_version", "issue_version", "date_only")
CHANNELS = ("辅运巷/浅基点", "辅运巷/深基点", "胶运巷/浅基点", "胶运巷/深基点")
MIN_READINGS = 3
MAX_GAP = 7


@dataclass(frozen=True)
class Record:
    date: object
    key: str
    pressure: float | None
    raw: str
    version_local: object
    source: str
    element: str
    source_row: str


def episodes(records):
    """Return observation-day segment IDs and retained readings."""
    start = previous = None
    segment = []
    for record in records:
        if not record.key:
            start, previous, segment = None, None, []
            yield record, start, False, ()
            continue
        if previous is None or record.key != previous.key or (record.date - previous.date).days > MAX_GAP:
            start, segment = record.date, []
        same_as_yesterday = (
            previous is not None and (record.date - previous.date).days == 1
            and previous.key == record.key and previous.raw == record.raw
        )
        if record.pressure is not None and not same_as_yesterday:
            segment.append(record)
        yield record, start, same_as_yesterday, tuple(segment)
        previous = record


def available_on(records, issue, scenario):
    cutoff = issue - timedelta(days=2)
    version_end = issue - timedelta(days=1) if scenario == "cutoff_version" else issue
    eligible = (
        record for record in records
        if record.date <= cutoff and (
            scenario == "date_only"
            or (record.version_local is not None and record.version_local <= version_end)
        )
    )
    latest = None
    for latest in episodes(eligible):
        pass
    if latest is None or not latest[0].key:
        return "unknown_identity", latest
    if len(latest[3]) < MIN_READINGS:
        return "insufficient_same_sensor_history", latest
    if (cutoff - latest[3][-1].date).days > MAX_GAP:
        return "stale_same_sensor_reading", latest
    return "issued", latest


def predict_segment(readings, issue, drift, tau, ratio):
    """Counterfactual open loop and filtered state start at the same first reading."""
    anchor = readings[0]
    equilibrium = anchor.pressure + drift
    state = -drift
    variance = 1.0
    day = anchor.date
    for record in readings[1:]:
        elapsed = (record.date - day).days
        retention = exp(-elapsed / tau)
        accumulated_process = expm1(-2 * elapsed / tau) / expm1(-2 / tau)
        state *= retention
        variance = retention**2 * variance + ratio * accumulated_process
        gain = variance / (variance + 1)
        state += gain * (record.pressure - equilibrium - state)
        variance *= 1 - gain
        day = record.date
    return {
        "open_loop": equilibrium - drift * exp(-(issue - anchor.date).days / tau),
        "assimilated": equilibrium + state * exp(-(issue - day).days / tau),
        "persistence": readings[-1].pressure,
    }
