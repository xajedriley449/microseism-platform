"""Check transfer of the fixed-length 6306 ranking comparison to 1208."""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import torch

from check_1208_geometry import SOURCE, CORRIDOR_WIDTH_M, read_roads
from replay_road import HERE, ENGINEERING, original, paired, score, stats, write_json


TRAINED = ENGINEERING.parent / "trained_optimization/1208"
RANKERS = ("nearest_face", "historical_rate", "reference", "corrected")
BUDGETS = (1, 2, 3, 4)


def baseline_study():
    spec = importlib.util.spec_from_file_location("road_frozen_1208", TRAINED / "learn_spatial.py")
    frozen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = frozen
    spec.loader.exec_module(frozen)
    study = frozen.Study()
    lock = json.loads((TRAINED / "fit_lock.json").read_text(encoding="utf-8"))
    candidate = next(item for item in lock["candidates"] if item[3] == lock["selected"])
    base, ridge, strength, method = candidate
    if base != "route3":
        raise ValueError("Archived 1208 winner no longer starts from the same reference field")
    weights = TRAINED / f"residual_ridge{ridge}.pt"
    if frozen.old.sha(weights) != lock["models_sha256"][ridge]:
        raise ValueError("Wrong 1208 archived spatial correction")
    model = frozen.ThreeViewResidual().to(study.device)
    model.load_state_dict(torch.load(weights, map_location=study.device, weights_only=True))
    return study, model.eval(), strength, method


def geometry(roads, calendar, events):
    groups = {day: frame for day, frame in events.groupby("date")}
    parts = []
    for row in calendar.loc[calendar.status.eq("usable")].itertuples():
        starts = original.start_arclength(roads, row.face_x_m)
        number, offsets, segments = original.make_segments(roads, starts)
        current = groups.get(row.date, events.iloc[:0])
        if len(current) != row.catalog_events:
            raise ValueError(f"Categorized observations differ from archived 1208 calendar for {row.date}")
        parts.append({"date": row.date, "split": row.split, "face": row.face_x_m, "starts": starts,
                      "number": number, "offsets": offsets, "segments": segments,
                      "measured": current.segment_id.to_numpy(),
                      "event_ids": current.event_id.to_numpy()})
    return parts


def history(parts):
    slots = max(max(item["number"]) for item in parts)
    exposures = np.zeros((2, slots), dtype=int)
    counts = np.zeros_like(exposures)
    for part in parts:
        if part["split"] != "train":
            continue
        for side, length in enumerate(part["number"]):
            exposures[side, :length] += 1
        for label in part["measured"]:
            if label >= 0:
                sid, index, _ = part["segments"][label]
                counts[sid, index] += 1
    rates_pool = (counts.sum(axis=0) + 1.0) / (exposures.sum(axis=0) + 100.0)
    return (counts + 50.0 * rates_pool) / (exposures + 50.0), counts, exposures


@torch.no_grad()
def project_fields(study, model, strength, method, pieces, roads, rates):
    xx, yy = ((edge[1:] + edge[:-1]) / 2.0 for edge in study.site.edges[:2])
    xy = np.stack(np.meshgrid(xx, yy, indexing="ij"), axis=-1).reshape(-1, 2)
    loc = original.project(roads, xy)
    archive = pd.read_csv(TRAINED / "evaluation_forecasts.csv")
    archive = archive.loc[archive.method.eq(method)].set_index("event_id")
    audit = 0.0
    outputs = []
    for idx, part in enumerate(pieces):
        day, face = part["date"], part["face"]
        reference, corrected = None, None
        if (part["measured"] >= 0).any():
            # Only dates with a geometry-eligible outcome need an exact field for fixed mileage scoring.
            # This acceleration leaves every target date in the denominator and never trains or selects.
            _, *params = study.fields(day, "evaluation")
            base = study.route_field(day, "evaluation")
            logits = base.log() + strength * study.residual_logits(model, params)
            normalizer = torch.logsumexp(logits, dim=0)
            scaled = (logits - normalizer).exp()
            obs = study.data.days[day]
            observed_nll = (normalizer - logits[study.flatten(obs.cd_zyx)]).cpu().numpy()
            archived_nll = archive.loc[list(obs.cd_event_ids), "mass_nll"].to_numpy()
            audit = max(audit, float(np.max(np.abs(observed_nll - archived_nll))))
            summed = [tensor.reshape(study.data.shape).sum(0).cpu().numpy().T.ravel()
                      for tensor in (base, scaled)]
            members = original.membership(*loc, xy[:, 0], face, part["starts"], part["number"],
                                          part["offsets"], CORRIDOR_WIDTH_M)
            picked = members >= 0
            reference, corrected = [np.bincount(members[picked], field[picked], minlength=len(part["segments"]))
                                    for field in summed]
        n = len(part["segments"])
        distances = np.array([abs(line.interpolate(0.5, normalized=True).x - face) for _, _, line in part["segments"]])
        values = {"nearest_face": -distances,
                  "historical_rate": np.array([rates[sid, index] for sid, index, _ in part["segments"]]),
                  "reference": reference if reference is not None else np.zeros(n),
                  "corrected": corrected if corrected is not None else np.zeros(n)}
        orders = {name: np.lexsort((np.arange(n), distances, -arr)) for name, arr in values.items()}
        outputs.append({**part, "orders": orders})
        if (idx + 1) % 25 == 0:
            print(f"1208 roadway replay {idx + 1}/{len(pieces)}", flush=True)
    if audit > 2e-5 or study.max_route_nll_error > 2e-5:
        raise ValueError(f"1208 spatial fields no longer match archives: {audit}, {study.max_route_nll_error}")
    return outputs, audit, study.max_route_nll_error


def main():
    registration = json.loads((SOURCE / "cad_registration.json").read_text(encoding="utf-8"))
    roads, _ = read_roads(registration)
    calendar = pd.read_csv(HERE / "1208_geometry_days.csv")
    targets = pd.read_csv(HERE / "1208_geometry_events.csv")
    parts = geometry(roads, calendar, targets)
    rates, counts, exposures = history(parts)
    print(f"1208 training corridor {counts.sum()} events", flush=True)
    study, model, strength, method = baseline_study()
    forecasts, learned_err, native_err = project_fields(
        study, model, strength, method, [p for p in parts if p["split"] == "evaluation"], roads, rates)
    raw = {(name, n): score(forecasts, name, n) for name in RANKERS for n in BUDGETS}
    summaries = [{"method": name, "review_m": n * 100, **stats(daily)} for (name, n), (daily, _) in raw.items()]
    comparisons = []
    for challenger in ("historical_rate", "corrected"):
        for n in BUDGETS:
            daily, events = raw[(challenger, n)]
            for baseline in ("reference", "nearest_face"):
                base_daily, base_events = raw[(baseline, n)]
                comparisons.append({"reference": baseline, "candidate": challenger, "review_m": n * 100,
                                    **paired(base_daily, daily, base_events, events)})
    allow_dates = [item["date"] for item in forecasts if any(item["measured"] >= 0)]
    write_json(HERE / "1208_external_results.json",
               {"model": method, "route_max_event_nll_error": native_err, "learned_max_event_nll_error": learned_err,
                "quantified_model_dates": allow_dates, "scope": "Archived causal-geometry subset, observational transfer only.",
                "training_events_per_segment": counts.tolist(), "training_days_per_segment": exposures.tolist(),
                "by_budget": summaries, "paired": comparisons})
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
