"""Post-fit sensitivity of the already frozen GNSS tilt, with no model selection."""

import json

import numpy as np
import pandas as pd

from run_spatial_gnss import ROOT, WORKSPACE, STATIONS, build_fields, components, mass_correction


def main():
    tables = []
    for encoder in ("convgru", "selected"):
        out = ROOT / f"results_{encoder}"
        source = WORKSPACE / "dongtan_multilevel_coupling_20261205/coupling" / f"results_{encoder}"
        protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
        records = pd.read_csv(out / "event_scores.csv")
        day_ids = set(records.loc[records.split.eq("evaluation"), "date"])
        axes = np.load(source / "axes.npz")
        cache = np.load(source / "mass_cache.npy", mmap_mode="r")
        cases = json.loads((source / "cohort.json").read_text(encoding="utf-8"))
        stations = pd.read_csv(ROOT / "stations_registered.csv")
        slope = pd.read_csv(out / "lagged_station_slopes.csv", index_col=0)
        slope = ((slope - pd.Series(protocol["station_medians"])) / pd.Series(protocol["station_scales"])).clip(-4., 4.)
        x, y = [(axes[f"{axis}_edges"][1:] + axes[f"{axis}_edges"][:-1]) / 2 for axis in "xy"]
        kernels = build_fields(stations, x, y)
        setup = protocol["locked"]["spatial"]
        radius = setup["bandwidth_m"]
        weight = setup["spatial"]
        rows = []
        for index, day in enumerate(cases):
            if day["date"] not in day_ids:
                continue
            tilted_fields = components(kernels[radius], slope.loc[day["date"]].to_numpy(), len(STATIONS))
            field_without_spatial = sum(setup[name] * tilted_fields[name] for name in ("geometry", "availability", "regional"))
            joint_mass = cache[index].sum(axis=0, dtype=np.float64)
            log_xy = np.log(joint_mass / joint_mass.sum())
            iy, ix = np.array([event["cell"][1:] for event in day["events"]]).T
            base_loss = mass_correction(log_xy, field_without_spatial, iy, ix)
            for factor in (0.125, 0.25, 0.5, 1.):
                field = field_without_spatial + weight * factor * tilted_fields["spatial"]
                for event, delta in zip(day["events"], mass_correction(log_xy, field, iy, ix) - base_loss, strict=True):
                    rows.append({"encoder": encoder, "date": day["date"], "event_id": event["event_id"],
                                 "fixed_multiplier": factor, "delta_nll_vs_regional": delta})
        results = pd.DataFrame(rows)
        reference = records.loc[records.split.eq("evaluation")].pivot(index="id", columns="model", values="xyz_density_nll")
        complete = results.loc[results.fixed_multiplier.eq(1)].set_index("event_id")["delta_nll_vs_regional"]
        np.testing.assert_allclose(complete, (reference.spatial - reference.regional).loc[complete.index], atol=1e-10, rtol=0)
        tables.append(results)
    sensitivity = pd.concat(tables, ignore_index=True)
    sensitivity["month"] = sensitivity.date.str[:7]
    summary = sensitivity.groupby(["encoder", "fixed_multiplier", "month"], as_index=False).delta_nll_vs_regional.agg(["size", "mean"])
    summary.to_csv(ROOT / "fixed_shrinkage_by_month.csv", encoding="utf-8-sig", index=False)
    total = sensitivity.groupby(["encoder", "fixed_multiplier"], as_index=False).delta_nll_vs_regional.agg(["size", "mean"])
    total.to_csv(ROOT / "fixed_shrinkage_summary.csv", encoding="utf-8-sig", index=False)
    print(total.to_string(index=False))


if __name__ == "__main__":
    main()
