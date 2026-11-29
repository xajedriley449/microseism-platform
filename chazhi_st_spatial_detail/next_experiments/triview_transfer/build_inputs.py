"""Join the audited ZhaoLou catalogues to a fixed engineering XYZ grid."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

# The fixed protocol sets the import order for the sibling engineering projects.
from fixed_protocol import threshold_for
from faces import load_all
from temporal_design import MIN_AB_J, event_daily


CATALOGUE = PROJECT.parent / "chazhi_st_cross_workface" / "zhaolou" / "events_local_m.csv"
SITES = ("7303", "7304")
PITCH_M = 10
XY_BUFFER_M = 300
Z_BOUNDS_M = (-1200, -650)


def grid_edges(low, high, buffer=0):
    start = int(np.floor((low - buffer) / PITCH_M)) * PITCH_M
    end = int(np.ceil((high + buffer) / PITCH_M)) * PITCH_M
    return np.arange(start, end + PITCH_M, PITCH_M, dtype=float)


def packet_for(site, catalogue):
    dates = np.asarray(site.dates, dtype=str)
    eligible = np.asarray(site.eligible, dtype=bool)
    event_day = np.asarray(site.event_day, dtype=int)
    event_id = np.asarray(site.event_id, dtype=str)
    event_energy = np.asarray(site.event_energy, dtype=float)
    row_ids = pd.Series(event_id).str.extract(rf"^{site.name}_audited_(\d+)$", expand=False)
    if row_ids.isna().any() or row_ids.duplicated().any():
        raise ValueError(f"{site.name} event IDs must refer uniquely to audited row indices")
    audited = catalogue.iloc[row_ids.astype(int).to_numpy()]
    if not (audited.catalogue.eq(site.name) & audited.use_for_daily_counts).all():
        raise ValueError(f"{site.name} audited event join includes another face or an inadmissible row")
    np.testing.assert_array_equal(audited.timestamp.str[:10].to_numpy(), dates[event_day])
    np.testing.assert_array_equal(audited.energy_j.to_numpy(), event_energy)
    raw_xy = audited[["raw_x_m", "raw_y_m"]].to_numpy(dtype=float)
    origin = np.asarray(site.provenance["origin_cad_xy"], dtype=float)
    axes = np.asarray(site.provenance["local_axes_cad_columns"], dtype=float)
    np.testing.assert_allclose((raw_xy - origin) @ axes, site.event_xy, rtol=0, atol=1e-8)
    event_xyz = np.column_stack((site.event_xy, audited.raw_z_m.to_numpy(dtype=float)))
    if not np.isfinite(event_xyz).all():
        raise ValueError(f"{site.name} non-finite XYZ after audited event join")

    panel_bounds = np.asarray(site.panel_bounds, dtype=float)
    xmin, xmax, ymin, ymax = panel_bounds
    edges = (grid_edges(xmin, xmax, XY_BUFFER_M),
             grid_edges(ymin, ymax, XY_BUFFER_M),
             grid_edges(*Z_BOUNDS_M))
    inside = np.logical_and.reduce(
        [(axis >= bins[0]) & (axis <= bins[-1]) for axis, bins in zip(event_xyz.T, edges)]
    )
    threshold = threshold_for(site)
    target = (event_energy >= threshold) & eligible[event_day]
    counts, _ = event_daily(site)
    known = np.isfinite(counts)
    front_x = np.asarray(site.face_x, dtype=float)
    front_known = np.isfinite(front_x) & np.isfinite(site.y_center) & np.isfinite(site.y_width) & (site.y_width > 0)
    audit = {
        "calendar": [dates[0], dates[-1]],
        "eligible_days": int(eligible.sum()),
        "known_history_days_by_band": known.sum(axis=0).tolist(),
        "eligible_days_with_front": int(np.count_nonzero(eligible & front_known)),
        "target_threshold_j": threshold,
        "events_before_grid_filter": len(event_xyz),
        "events_excluded_by_grid": int(np.count_nonzero(~inside)),
        "eligible_target_events_before_grid_filter": int(np.count_nonzero(target)),
        "eligible_target_events_excluded_by_grid": int(np.count_nonzero(~inside & target)),
        "grid_excluded_eligible_target_ids": event_id[~inside & target].tolist(),
        "grid_bounds_xyz_m": [[float(axis[0]), float(axis[-1])] for axis in edges],
    }
    packet = dict(
        dates=dates, eligible=eligible,
        edges_x=edges[0], edges_y=edges[1], edges_z=edges[2],
        event_day=event_day[inside], event_id=event_id[inside],
        event_energy=event_energy[inside], event_xyz=event_xyz[inside],
        known=known, front_x=front_x, front_known=front_known, panel_bounds=panel_bounds,
        threshold_j=np.array(threshold), history_low_min_j=np.array(MIN_AB_J),
    )
    return packet, audit


def main(output):
    catalogue = pd.read_csv(CATALOGUE, dtype={"catalogue": str, "timestamp": str})
    sites = load_all(SITES)
    packets, audits = {}, {}
    for name, site in sites.items():
        packets[name], audits[name] = packet_for(site, catalogue)
    if packets["7303"]["dates"][-1] >= packets["7304"]["dates"][0]:
        raise ValueError("7303 and 7304 catalogue calendars are not in strict chronological order")
    audit = {
        "catalogue": str(CATALOGUE),
        "catalogue_sha256": sha256(CATALOGUE.read_bytes()).hexdigest(),
        "grid_pitch_m": PITCH_M,
        "xy_basis": "CAD-registered face-local XY, fixed panel bounds and 300 m padding rounded outward",
        "z_basis": "Raw reported metre Z, fixed [-1200,-650]. Mine survey/seam elevation tie is unresolved",
        "history_known_basis": f"Exact temporal_design.event_daily; band order {MIN_AB_J} J to target cutoff, then target cutoff and above",
        "front_basis": "Latest engineering front admitted by the existing adapter's D-2 with face-specific age cap",
        "catalogue_order": "7303 ends before 7304 begins",
        "sites": audits,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "input_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if any(a["eligible_target_events_excluded_by_grid"] for a in audits.values()):
        raise ValueError("Fixed engineering grid excludes eligible targets; review input_audit.json before running fits")
    for name, packet in packets.items():
        tmp = output / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **packet)
        tmp.replace(output / f"{name}.npz")
        print(f"{name}: {len(packet['dates'])} days, {len(packet['event_id'])} events, "
              f"{audits[name]['eligible_target_events_before_grid_filter']} eligible targets, "
              f"{audits[name]['events_excluded_by_grid']} events excluded by fixed grid", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "inputs")
    main(parser.parse_args().output)
