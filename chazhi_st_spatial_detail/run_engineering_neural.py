"""Four entire-face tests of engineering information in a matched spatial network."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from engineering_scenarios import SCENARIO_STATES, pick_case_days, scenario_table
from scenario_rate import encoded, forecast_rates, scenario_columns, scale_for
from spatial_net import Scene, SpatialUNet, train_model
from analog_kde import available_fronts, prior_field
from evaluate import Evaluator
from faces import load_all
from fixed_protocol import engineering_inputs, primary_event_mask, source_priors, threshold_for
from geometry_data import CHANNELS
from model import physical_uniform
from report_plots import morphology
from run_spatial import FIXED


OUTPUT = Path(__file__).resolve().parent / "next_experiments" / "engineering_scenarios" / "neural"
ARMS = {"unet_core": False, "unet_engineering": True}
BATCH = 16
CONTEXT_DIM = 38
FRONT_COLUMNS = ("front_x1", "front_y1", "front_x2", "front_y2")


@dataclass(frozen=True)
class InputFit:
    loc: np.ndarray
    scale: np.ndarray
    support: np.ndarray
    layers: dict


def source_encoding(pairs, tables):
    values = np.concatenate([scenario_columns(tables[site.name])[mask] for site, mask in pairs])
    loc, scale, support = scale_for(values)
    layers = {key: any(tables[site.name].loc[mask, f"{key}_map_source"].ne("missing").any() for site, mask in pairs)
              for key in ("fault", "goaf")}
    return InputFit(loc, scale, support, layers)


def ordered_front(table):
    pairs = table[list(FRONT_COLUMNS)].to_numpy(dtype=float).reshape(-1, 2, 2)
    order = np.argsort(pairs[:, :, 1], axis=1)
    pairs = np.take_along_axis(pairs, order[:, :, None], axis=1)
    vector = pairs[:, 1] - pairs[:, 0]
    length = np.linalg.norm(vector, axis=1)
    have = np.isfinite(length) & (length > 0) & table.front_known.to_numpy(dtype=bool)
    origin = np.where(have[:, None], pairs[:, 0], 0)
    unit = np.where(have[:, None], vector / np.where(have, length, 1)[:, None], [0., 1.])
    return origin, unit, np.where(have, length, 1), have


def witnessed_crossing(x, y, origin, unit, have):
    """Earliest *issued* observed crossing. Keep initially passed land unknown."""
    result = np.full((x.shape[0], y.shape[1]), len(have), dtype=np.int32)
    known = np.flatnonzero(have)
    if not len(known):
        return result
    first = known[0]
    start = (x - origin[first, 0]) * unit[first, 1] - (y - origin[first, 1]) * unit[first, 0]
    awaiting = start > 0
    for day in known[1:]:
        side = (x - origin[day, 0]) * unit[day, 1] - (y - origin[day, 1]) * unit[day, 0]
        crossed = awaiting & (side <= 0)
        result[crossed] = day
        awaiting[crossed] = False
    return result


class ScenarioScene(Scene):
    def __init__(self, site, device, loc, scale, table, fit, expanded):
        super().__init__(site, device, loc, scale)
        self.expanded = expanded
        origin, tangent, length, have = ordered_front(table)
        self.front_origin = self.tensor(origin)
        self.tangent = self.tensor(tangent)
        self.front_length = self.tensor(length)
        self.has_front = torch.as_tensor(have, device=device)
        extra = encoded(scenario_columns(table), fit.loc, fit.scale, fit.support)
        self.context = torch.cat((self.context, self.tensor(extra if expanded else np.zeros_like(extra))), dim=1)
        if self.context.shape[1] != CONTEXT_DIM:
            raise AssertionError("Unspecified engineering context dimension")
        for layer in ("fault", "goaf"):
            if expanded and fit.layers[layer]:
                continue
            columns = [CHANNELS.index(f"{layer}_{suffix}") for suffix in ("distance", "available")]
            self.static[columns] = 0
            if self.dated_static is not None:
                self.dated_static[columns] = 0
        self.passed_issue = self.tensor(witnessed_crossing(self.x[0].cpu().numpy(), self.y[0].cpu().numpy(), origin, tangent, have)) if expanded else None

    @property
    def n_channels(self):
        return len(self.static) + 8

    def inputs(self, days):
        have = self.has_front[days, None, None]
        dx = self.x - self.front_origin[days, 0, None, None]
        dy = self.y - self.front_origin[days, 1, None, None]
        vx, vy = (self.tangent[days, i, None, None] for i in (0, 1))
        width = self.front_length[days, None, None]
        signed = dx * vy - dy * vx
        along = dx * vx + dy * vy
        end_gap = torch.maximum((-along).clamp(min=0), (along - width).clamp(min=0))
        distance = torch.sqrt(signed.square() + end_gap.square())
        center = along - width / 2
        front_layers = torch.stack((torch.asinh(signed / 100), torch.asinh(2 * center / width),
                                    torch.asinh(distance / 50), torch.sigmoid(signed / 15),
                                    torch.asinh((width / 2 - center.abs()) / 60), torch.ones_like(signed)), dim=1)
        static = self.static.expand(len(days), -1, -1, -1)
        if self.dated_static is not None:
            static = torch.where(self.dated_known[days, None, None, None], self.dated_static, static)
        past = torch.zeros_like(signed)
        lag = torch.zeros_like(signed)
        if self.passed_issue is not None:
            latest = torch.as_tensor(days, device=self.device)[:, None, None]
            elapsed = latest - self.passed_issue
            known = (elapsed >= 0) & (signed <= 0) & have & (static[:, CHANNELS.index("panel_inside")] > .5)
            lag = torch.log1p(elapsed.clamp(0, 365)) / np.log(91)
            past, lag = known.float(), lag * known
        return torch.cat((static, front_layers * have[:, None], past[:, None], lag[:, None]), dim=1), self.context[days]


def scenario_model(channels, aux=False):
    return SpatialUNet(channels, aux=aux, context_dim=CONTEXT_DIM)


def fit_spatial(donors, tables, expanded, epochs, seed, device, weight_file, reuse):
    if reuse and weight_file.is_file():
        package = torch.load(weight_file, map_location="cpu")
        expected = {site.name: threshold_for(site) for site in donors}
        if package["seed"] != seed or package["source_thresholds_j"] != expected:
            raise ValueError(f"Unexpected source/seed in {weight_file}")
        model = scenario_model(package["channels"]).to(device)
        model.load_state_dict(package["weights"])
        return model.eval(), package["loc"], package["scale"]

    def make_scene(site, target_device, loc, scale, fit_pairs):
        fit = source_encoding(fit_pairs, tables)
        return ScenarioScene(site, target_device, loc, scale, tables[site.name], fit, expanded)

    return train_model(donors, None, False, epochs, seed, device, weight_file,
                       scene_factory=make_scene, model_factory=scenario_model)


def case_dates(site, table):
    dates = set()
    for family, categories in SCENARIO_STATES.items():
        for state in categories:
            dates.update(pick_case_days(table, family, state))
    dates.update(np.flatnonzero(site.eligible & (site.dates == FIXED[site.name])).tolist())
    is_peak = primary_event_mask(site) & site.eligible[site.event_day]
    if is_peak.any():
        dates.add(int(site.event_day[is_peak].min()))
    return dates


def save_case(output, target, day, table, geometry, rates, masses):
    row = table.iloc[day]
    date = str(target.dates[day])
    dated = geometry.raster(date) is geometry.dated
    overlays = {key: geometry.overlays.get(f"dated_{key}", value) if dated else value
                for key, value in geometry.overlays.items() if not key.startswith(("dated_", "reference_"))}
    keep = (target.event_day == day) & primary_event_mask(target)
    ends = row[list(FRONT_COLUMNS)].to_numpy(dtype=float).reshape(2, 2)
    line = ends[None] if np.isfinite(ends).all() else np.empty((0, 2, 2))
    np.savez_compressed(output / f"{date}.npz", site=target.name, date=date, threshold_j=threshold_for(target),
                        x_edges=target.edges[0], y_edges=target.edges[1], face_x=target.face_x[day],
                        face_y_bounds=np.array([target.y_center[day] - target.y_width[day] / 2,
                                                target.y_center[day] + target.y_width[day] / 2]),
                        front_segments=line, observed_xy=target.event_xy[keep], expected_count=rates.expected[day],
                        **{family: row[family] for family in SCENARIO_STATES}, **overlays,
                        **{f"{arm}_xy": mass for arm, mass in masses.items()})


@torch.inference_mode()
def evaluate(target, donors, models, tables, device, output, maps):
    pairs = [(site, site.eligible) for site in donors]
    fit = source_encoding(pairs, tables)
    table = tables[target.name]
    pure = engineering_inputs(target)
    scenes = {arm: ScenarioScene(pure, device, loc, scale, table, fit, ARMS[arm])
              for arm, (_, loc, scale) in models.items()}
    reference = scenes["unet_engineering"]
    rates = forecast_rates(target, donors, tables)
    priors = source_priors(pairs)
    uniform = physical_uniform(target.edges)
    moving = available_fronts(pure) & (priors[1] is not None)
    days = np.flatnonzero(target.eligible)
    evaluator = Evaluator(output, threshold_for(target))
    stage_cases = case_dates(target, table) if maps else set()
    snapshots = set(days[np.rint(np.linspace(0, len(days)-1, 25)).astype(int)]) if maps else set()
    shape = (len(days), *(len(edge) - 1 for edge in target.edges))
    if maps:
        arrays = {name: np.lib.format.open_memmap(output / f"daily_{name}.npy", mode="w+", dtype="float32", shape=shape)
                  for name in ("gaussian", *models)}
        case_folder = output / "cases"
        case_folder.mkdir(exist_ok=True)
    morphology_rows = []
    for start in range(0, len(days), BATCH):
        batch = days[start:start+BATCH]
        neural = {arm: scenes[arm].mass(model(*scenes[arm].inputs(batch))[:, 0]).cpu().numpy()
                  for arm, (model, _, _) in models.items()}
        for j, day in enumerate(batch):
            gaussian = prior_field(pure, day, priors, moving[day], uniform)
            masses = {"gaussian": gaussian, **{arm: mass[j] for arm, mass in neural.items()}}
            for arm, mass in masses.items():
                evaluator.score(target, day, arm, mass, rates.expected[day])
                if maps:
                    arrays[arm][start+j] = mass
                if day in snapshots:
                    morphology_rows.append({"site": target.name, "date": str(target.dates[day]), "model": arm,
                                            **morphology(mass, *target.edges)})
            if day in stage_cases:
                save_case(case_folder, target, day, table, reference.geometry, rates, masses)
    if maps:
        for array in arrays.values():
            array.flush()
        np.savez(output / "daily_index.npz", dates=target.dates[days], x_edges=target.edges[0], y_edges=target.edges[1],
                 threshold_j=threshold_for(target), expected_count=rates.expected[days])
        pd.DataFrame(morphology_rows).to_csv(output / "morphology_sample.csv", index=False)
    (output / "rate_fit.json").write_text(json.dumps(rates.manifest, indent=2), encoding="utf8")
    fold = {"target": target.name, "threshold_j": threshold_for(target), "donors": {s.name: threshold_for(s) for s in donors},
            "geometry_layers_in_source": fit.layers, "extra_context_columns_in_source": fit.support.tolist(),
            "spatial_core": "dated roads/panel, finite front, and original lagged engineering scalars",
            "spatial_engineering": "also incorporates source-available fault/goaf and recent progression within the available records, plus the scenario context",
            "maps": maps, "cases": sorted(str(target.dates[day]) for day in stage_cases)}
    (output / "fold.json").write_text(json.dumps(fold, indent=2), encoding="utf8")
    return evaluator.finish(reference="gaussian")


def run(faces, output, seed, epochs, device, maps, reuse):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    sites = load_all()
    tables = {name: scenario_table(site) for name, site in sites.items()}
    output.mkdir(parents=True, exist_ok=True)
    all_scores = []
    for name in faces:
        target = sites[name]
        donors = [s for key, s in sites.items() if key != name]
        fold = output / name
        fold.mkdir(exist_ok=True)
        print(f"{name} held out, donors {', '.join(site.name for site in donors)}", flush=True)
        nets = {arm: fit_spatial(donors, tables, expanded, epochs, seed, device, fold / f"{arm}.pt", reuse)
                for arm, expanded in ARMS.items()}
        all_scores.append(evaluate(target, donors, nets, tables, device, fold, maps))
        print(f"  scored {sum(target.eligible)} calendar issues", flush=True)
    pd.concat(all_scores, ignore_index=True).to_csv(output / "all_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", nargs="+", choices=FIXED, default=list(FIXED))
    parser.add_argument("--output", default=OUTPUT, type=Path)
    parser.add_argument("--seed", default=63077304, type=int)
    parser.add_argument("--epochs", default=22, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scores-only", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.faces, args.output, args.seed, args.epochs, args.device, not args.scores_only, args.reuse)
