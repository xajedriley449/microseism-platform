"""Freeze 6307 engineering scenarios and generate a probability-field illustration."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "chazhi_st_spatial_detail"))

from cold_start_plan import make_6307_spec
from engineering_scenarios import scenario_table
from fixed_protocol import THRESHOLD_J
from run_cold_start import MIX, NOMINAL, PLAN_ARMS, STOP, SpatialGrid, export_day, freeze_forecasts, load_all, source_shape


def main():
    output = HERE / "6307工程情景"
    output.mkdir(exist_ok=True)
    spec = make_6307_spec()
    THRESHOLD_J[spec.name] = spec.threshold_j
    sites = load_all()
    donor_names = ("6306", "1208")
    donors = [sites[key] for key in donor_names]
    masks = {site.name: site.eligible & (site.dates < spec.launch_date) for site in donors}
    source_tables = {site.name: scenario_table(site) for site in donors}
    beta, shape = source_shape(SimpleNamespace(donors=donor_names, train_masks=masks, target=spec.name),
                               {site.name: SpatialGrid(site) for site in donors})
    _, _, tables, count_fit, plans = freeze_forecasts(spec, donors, masks, source_tables, beta, output)
    schedule = plans["nominal"].schedule
    positions = [int(np.flatnonzero(schedule.planned_end_fraction >= fraction)[0]) for fraction in (.25, .5, .75)]
    rows, examples = [], []
    for position in positions:
        date = schedule.date.iat[position]
        packet_path = output / f"field_{date}.npz"
        export_day(output / "frozen_forecast.npz", date, packet_path)
        with np.load(packet_path) as packet:
            examples.append({key: packet[key] for key in packet.files})
        rows.append({
            "elapsed_day": int(schedule.target_day.iat[position] + 1),
            "nominal_progress": float(schedule.planned_end_fraction.iat[position]),
            "nominal_input_front_m": float(schedule.input_front_x_d2_m.iat[position]),
            "nominal_mu": float(tables[NOMINAL].expected_count.iat[position]),
            "mix_mu": float(tables[MIX].expected_count.iat[position]),
            "mix_p_any": float(tables[MIX].prob_any_cd.iat[position]),
            "stop_schedule_phase": str(tables[STOP].phase.iat[position]),
        })
    x, y = spec.edges
    area = np.outer(np.diff(x), np.diff(y))
    for packet in examples:
        for model in (NOMINAL, MIX):
            assert packet[f"{model}_xy"].shape == area.shape
            assert np.isclose(packet[f"{model}_xy"].sum(), 1)
            assert np.isclose((packet[f"{model}_xy"] * packet[f"{model}_expected_count"]).sum(),
                              packet[f"{model}_expected_count"])
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axs = plt.subplots(2, 3, figsize=(11.8, 6.1), sharex=True, sharey=True, layout="constrained")
    vmax = max(float((packet[f"{arm}_xy"] / area * 1e6).max()) for packet in examples for arm in (NOMINAL, MIX))
    for row, arm in enumerate((NOMINAL, MIX)):
        for col, (packet, result) in enumerate(zip(examples, rows, strict=True)):
            ax = axs[row, col]
            density = packet[f"{arm}_xy"] / area * 1e6
            image = ax.pcolormesh(x, y, density.T, cmap="cividis", vmin=0, vmax=vmax, rasterized=True)
            ax.add_collection(LineCollection(packet["outline_segments"], colors="#f8f9fb", linewidths=1.1))
            for key in ((NOMINAL,) if arm == NOMINAL else tuple(PLAN_ARMS)):
                line = packet[f"{key}_front_segments"][0]
                ax.plot(*line.T, color="#ef7547" if key == NOMINAL else "#f3e8a2", lw=1.25,
                        ls="-" if key == NOMINAL else "--")
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(f"情景第{result['elapsed_day']}日 · 名义推进{result['nominal_progress']:.1%}", fontsize=11)
            else:
                ax.set_xlabel("沿推进方向距离 / m")
            if col == 0:
                ax.set_ylabel(("名义推进" if row == 0 else "四情景混合") + "\n横向距离 / m")
    fig.colorbar(image, ax=axs, label="条件位置密度（%/ha）", shrink=.78)
    fig.savefig(output / "6307采前工程情景位置概率.png", dpi=240, facecolor="white")
    plt.close(fig)
    audit = {
        "target": "6307", "threshold_j": spec.threshold_j, "target_catalogue_read": False,
        "source_workfaces": {site.name: {"days": int(masks[site.name].sum()),
                                        "from": str(site.dates[masks[site.name]][0]),
                                        "through": str(site.dates[masks[site.name]][-1])} for site in donors},
        "count_fit": count_fit.audit, "shape_fit": shape, "geometry": spec.geometry.provenance,
        "scenario_rate_m_per_active_day": {key: plan.rate_m_day for key, plan in plans.items()},
        "cases": rows,
    }
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
