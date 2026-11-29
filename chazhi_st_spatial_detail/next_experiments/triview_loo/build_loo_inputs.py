"""Build the four-face XYZ test packets without tuning grids to the current targets."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PREVIOUS = HERE.parent / "triview_transfer"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PREVIOUS))

from build_inputs import PITCH_M, XY_BUFFER_M, grid_edges
from fixed_protocol import threshold_for
from faces import load_all
from data import catalog
from temporal_design import MIN_AB_J, event_daily


ADDED = ("6306", "1208")
VALIDATED_Z_SOURCE = {
    "6306": "config/domain.json",
    "1208": "config/spatial_pilot.json",
}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def packet_for(site):
    source = catalog.load_site(site.name)
    keep = ~source.explicit_blast
    raw = source.xyz[keep]
    day = np.floor(source.times[keep]).astype(int)
    energy = source.energy_j[keep]
    ids = np.asarray(source.event_ids[keep], dtype=str)
    dates = np.asarray(site.dates, dtype=str)
    np.testing.assert_array_equal(dates, np.array([d.isoformat() for d in source.dates]))
    np.testing.assert_array_equal(ids, site.event_id)
    np.testing.assert_array_equal(day, site.event_day)
    np.testing.assert_array_equal(energy, site.event_energy)
    np.testing.assert_array_equal(raw[:, :2], site.event_xy)
    if not np.isfinite(raw).all():
        raise ValueError(f"{site.name}: invalid XYZ in frozen catalogue")

    panel = np.asarray(site.panel_bounds, dtype=float)
    xmin, xmax, ymin, ymax = panel
    xedges = grid_edges(xmin, xmax, XY_BUFFER_M)
    yedges = grid_edges(ymin, ymax, XY_BUFFER_M)
    zedges = grid_edges(source.edges[2][0], source.edges[2][-1])
    edges = (xedges, yedges, zedges)
    in_grid = np.logical_and.reduce([(x >= e[0]) & (x <= e[-1]) for x, e in zip(raw.T, edges)])
    threshold = threshold_for(site)
    target = site.eligible[day] & (energy >= threshold)
    counts, _ = event_daily(site)
    known = np.isfinite(counts)
    front_known = np.isfinite(site.face_x) & np.isfinite(site.y_center) & np.isfinite(site.y_width) & (site.y_width > 0)

    source_dir = PROJECT.parent / f"chazhi_{site.name}_new6"
    z_source = source_dir / VALIDATED_Z_SOURCE[site.name]
    audit = {
        "catalogue": str(source_dir / "data" / "source" / "events_local.csv"),
        "catalogue_sha256": sha(source_dir / "data" / "source" / "events_local.csv"),
        "vertical_envelope_source": str(z_source),
        "vertical_envelope_source_sha256": sha(z_source),
        "vertical_envelope_role": "Frozen descriptive XYZ pilot envelope" if site.name == "1208"
                                  else "Frozen thesis XYZ evaluation envelope",
        "previous_vertical_envelope_m": source.edges[2][[0, -1]].tolist(),
        "calendar": [dates[0], dates[-1]],
        "eligible_days": int(site.eligible.sum()),
        "known_history_days_by_band": known.sum(axis=0).tolist(),
        "eligible_days_with_front": int(np.count_nonzero(site.eligible & front_known)),
        "target_threshold_j": threshold,
        "events_before_grid_filter": len(raw),
        "events_excluded_by_grid": int(np.count_nonzero(~in_grid)),
        "eligible_target_events_before_grid_filter": int(np.count_nonzero(target)),
        "eligible_target_events_excluded_by_grid": int(np.count_nonzero(~in_grid & target)),
        "grid_excluded_ids": ids[~in_grid].tolist(),
        "grid_excluded_energies_j": energy[~in_grid].tolist(),
        "grid_excluded_eligible_target_ids": ids[~in_grid & target].tolist(),
        "grid_bounds_xyz_m": [e[[0, -1]].tolist() for e in edges],
    }
    packet = dict(
        dates=dates, eligible=site.eligible, edges_x=xedges, edges_y=yedges, edges_z=zedges,
        event_day=day[in_grid], event_id=ids[in_grid], event_energy=energy[in_grid], event_xyz=raw[in_grid],
        known=known, front_x=site.face_x, front_known=front_known, panel_bounds=panel,
        threshold_j=np.array(threshold), history_low_min_j=np.array(MIN_AB_J),
    )
    return packet, audit


def main(output):
    previous_inputs = PREVIOUS / "inputs"
    earlier = json.loads((previous_inputs / "input_audit.json").read_text(encoding="utf-8"))
    packets = {name: packet_for(site) for name, site in load_all(ADDED).items()}
    zhaolou = {}
    for face in ("7303", "7304"):
        file = previous_inputs / f"{face}.npz"
        zhaolou[face] = {**earlier["sites"][face], "input_packet": str(file), "input_packet_sha256": sha(file)}
    sites = {**{name: audit for name, (_, audit) in packets.items()}, **zhaolou}
    output.mkdir(parents=True, exist_ok=True)
    audit = {
        "grid_pitch_m": PITCH_M,
        "xy_basis": "Face-local CAD-related panel bounds, padded 300 m and rounded outward",
        "z_basis": "Retain original reported Z in metres. Workface-specific envelopes come from frozen prior evaluation "
                   "configuration, rounded outward at 10 m for the added faces. No common absolute datum is asserted",
        "history_known_basis": f"Existing temporal_design.event_daily; band order {MIN_AB_J} J to target cutoff, then target cutoff and above",
        "front_basis": "Existing D-2-admissible engineering front; source absence remains masked",
        "sites": sites,
    }
    (output / "input_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if any(site["eligible_target_events_excluded_by_grid"] for site in sites.values()):
        raise ValueError("Fixed XYZ grids exclude eligible target events; review input_audit.json before fitting")
    for name, site in sites.items():
        tmp = output / f"{name}.tmp.npz"
        if name in packets:
            np.savez_compressed(tmp, **packets[name][0])
        else:
            shutil.copyfile(previous_inputs / f"{name}.npz", tmp)
        tmp.replace(output / f"{name}.npz")
        print(f"{name}: {site['eligible_days']} eligible days, "
              f"{site['eligible_target_events_before_grid_filter']} assigned targets, "
              f"{site['events_excluded_by_grid']} events of any energy outside fixed grid", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "inputs")
    main(parser.parse_args().output)
