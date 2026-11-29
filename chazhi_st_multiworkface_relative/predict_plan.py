"""Issue forecasts from a frozen model packet and an engineering advance plan."""

from argparse import ArgumentParser
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import EngineeringCount, RelativeGaussian, Workface, occurrence_fields


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_grid(path, dimension):
    spec = read_json(path)
    axes = tuple(np.asarray(spec[f"{axis}_edges"], dtype=float) for axis in "xyz"[:dimension])
    for edge in axes:
        if edge.ndim != 1 or len(edge) < 2 or not np.isfinite(edge).all() or (np.diff(edge) <= 0).any():
            raise ValueError("Every grid axis requires increasing finite edges")
    default = {f"{axis}_edges": edges for axis, edges in zip("xyz", axes)}
    if "local_to_map" in spec:
        transform = spec["local_to_map"]
        matrix = np.asarray(transform["matrix"], dtype=float)
        origin = np.asarray(transform["origin"], dtype=float)
        if (matrix.shape != (2, 2) or origin.shape != (2,) or not np.isfinite(origin).all()
                or not np.allclose(matrix.T @ matrix, np.eye(2), rtol=0, atol=1e-6)):
            raise ValueError("The local-to-map transform must be a rigid 2D metric transformation")
        centers = np.meshgrid(*[(edge[1:] + edge[:-1]) / 2 for edge in axes[:2]], indexing="ij")
        mapped = np.stack(centers, axis=-1) @ matrix.T + origin
        default.update(map_x_centers=mapped[..., 0], map_y_centers=mapped[..., 1])
    return axes, default


def read_plan(path, advance_columns):
    rows = pd.read_csv(path, encoding="utf-8-sig")
    required = {"date", "front_x", "center_y", "width"}
    if rows.empty or required - set(rows):
        raise ValueError(f"Advance CSV requires nonempty rows and columns {sorted(required)}")
    parsed = pd.to_datetime(rows.date, format="%Y-%m-%d", errors="raise")
    if not parsed.is_unique:
        raise ValueError("Advance plan must contain one row per forecast date")
    rows = rows.assign(date=parsed.dt.strftime("%Y-%m-%d")).sort_values("date").reset_index(drop=True)
    for name in advance_columns:
        if name not in rows:
            rows[name] = np.nan
    return rows


def run_plan(packet, grid_path, plan_path, output, *, roof_path=None, count_mode="engineering"):
    if packet.get("schema") != "workface_relative_gaussian_v1":
        raise ValueError("Unsupported frozen model schema")
    model = RelativeGaussian(**packet["spatial"]["relative_width"])
    if len(model.means) == 3 and roof_path is None:
        raise ValueError("An XYZ forecast requires the target roof raster aligned to the target vertical datum")
    if len(model.means) == 2 and roof_path is not None:
        raise ValueError("A roof raster only applies to a trained XYZ packet")
    axes, arrays = read_grid(grid_path, len(model.means))
    roof = None if roof_path is None else np.load(roof_path, allow_pickle=False)
    rows = read_plan(plan_path, packet["advance_columns"])
    if rows.date.min() <= packet["source_cutoff_inclusive"]:
        raise ValueError("Plan dates must follow the frozen source-model training cutoff")
    count = EngineeringCount(**{field.name: packet["count_engineering"][field.name] for field in fields(EngineeringCount)})
    advance = rows[list(packet["advance_columns"])].apply(pd.to_numeric, errors="raise").to_numpy()
    rates = count.forecast(advance) if count_mode == "engineering" else np.full(len(rows), packet["count_constant"])
    output.mkdir(parents=True, exist_ok=True)
    cumulative = np.zeros(tuple(len(axis) - 1 for axis in axes))
    summaries = []
    for row, rate in zip(rows.itertuples(index=False), rates, strict=True):
        frame = Workface(row.front_x, row.center_y, row.width, getattr(row, "advance_sign", 1),
                         getattr(row, "cross_sign", 1))
        mass = model.field(axes, frame, roof_z_xy=roof)
        cells, p_any = occurrence_fields(mass, rate)
        cumulative += cells
        np.savez_compressed(output / f"forecast_{row.date}.npz", conditional_location_mass=mass,
                            expected_count=cells, p_any=p_any, **arrays)
        summaries.append({"date": row.date, "expected_count": rate, "whole_area_p_any": -np.expm1(-rate),
                          "front_x": frame.front_x, "center_y": frame.center_y, "width": frame.width})
    pd.DataFrame(summaries).to_csv(output / "plan_summary.csv", index=False)
    np.savez_compressed(output / "cumulative.npz", expected_count=cumulative, p_any=-np.expm1(-cumulative), **arrays)
    return summaries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--roof", type=Path, help="Aligned target roof elevations as an X,Y shaped NPY raster for XYZ models")
    parser.add_argument("--count", choices=("engineering", "constant"), default="engineering")
    args = parser.parse_args()
    schedules = run_plan(read_json(args.model), args.grid, args.plan, args.output, roof_path=args.roof, count_mode=args.count)
    print(f"Produced {len(schedules)} engineering-only plan days in {args.output.resolve()}")


if __name__ == "__main__":
    main()
