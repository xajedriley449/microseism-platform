"""The per-face high-energy label and shared source-only baselines."""

from pathlib import Path
import sys
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[1] / "chazhi_st_four_face_engineering"
for directory in (SOURCE.parent / "chazhi_st_multiworkface_relative", SOURCE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from field_net import fit_priors
from run_loo import source_count


THRESHOLD_J = {"6306": 10_000, "1208": 10_000, "7303": 5_000, "7304": 5_000}
ENGINEERING_FIELDS = ("name", "dates", "edges", "panel_bounds", "face_x", "y_center", "y_width", "advance")


def threshold_for(site):
    return THRESHOLD_J[site if isinstance(site, str) else site.name]


def primary_event_mask(site):
    return site.event_energy >= threshold_for(site)


def engineering_inputs(site):
    """Fixed map support and the engineering observations used to issue a field."""
    packet = {name: getattr(site, name) for name in ENGINEERING_FIELDS}
    if hasattr(site, "front_age"):
        packet["front_age"] = site.front_age
    return SimpleNamespace(**packet)


def primary_event_items(items):
    """Present only each source's qualifying events to the established baselines."""
    trimmed = []
    for site, days in items:
        keep = primary_event_mask(site)
        packet = dict(vars(site))
        for key in ("event_day", "event_id", "event_xy", "event_cells", "event_energy"):
            packet[key] = packet[key][keep]
        trimmed.append((SimpleNamespace(**packet), days))
    return trimmed


def source_priors(items):
    return fit_priors(primary_event_items(items), threshold=0)


def source_count_model(items):
    return source_count(primary_event_items(items), threshold=0)[0]
