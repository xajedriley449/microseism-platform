"""Export frozen legacy and integrated thesis cases for the offline replay."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np


PLATFORM = Path(__file__).resolve().parents[1]
WORKSPACE = PLATFORM.parent
OUTPUT = PLATFORM / "frontend/public/thesis-replay"
SEED = 42
BUDGETS = (1, 5, 10)
PLANES = {"XY": (0, "X", "Y"), "XZ": (1, "X", "Z"), "YZ": (2, "Y", "Z")}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_hashes(*paths):
    hashes = {}
    for source in paths:
        path = source.resolve()
        key = path.relative_to(WORKSPACE).as_posix() if path.is_relative_to(WORKSPACE) else path.name
        with path.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        require(key not in hashes or hashes[key] == checksum, f"Conflicting source hashes for {key}")
        hashes[key] = checksum
    return hashes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grid_volume(edges):
    for axis in "XYZ":
        edge = edges[axis]
        require(edge.ndim == 1 and edge.size > 1 and np.isfinite(edge).all() and np.all(np.diff(edge) > 0),
                f"Invalid {axis} edges: need finite and strictly increasing coordinates")
    dx, dy, dz = (np.diff(edges[axis]) for axis in "XYZ")
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    require(np.isfinite(volume).all() and (volume > 0).all(), "Invalid physical voxel volumes")
    return volume


def volume_and_budgets(probability, edges, percentages=BUDGETS, *, complete_cells=False):
    volume = grid_volume(edges)
    require(probability.shape == volume.shape, "Probability field and physical axes disagree")
    percentages = np.asarray(percentages, dtype=float)
    require(percentages.ndim == 1 and percentages.size > 0 and np.isfinite(percentages).all()
            and ((0 < percentages) & (percentages <= 100)).all(), "Volume budgets must be in (0, 100]")
    density = probability / volume
    order = np.argsort(-density.ravel(), kind="stable")
    running_volume = np.cumsum(volume.ravel()[order])
    if complete_cells:
        require(np.allclose(volume, volume.flat[0], rtol=0, atol=1e-10), "Uniform cells are required for floor selection")
        budget_sizes = np.floor(volume.size * percentages / 100).astype(int)
    else:
        budget_sizes = np.minimum(np.searchsorted(running_volume, running_volume[-1] * percentages / 100) + 1,
                                  volume.size)
    require(np.all(budget_sizes > 0), "An empty volume budget was requested")
    ranks = np.empty_like(order, dtype=np.int32)
    ranks[order] = np.arange(len(order), dtype=np.int32)
    ranks = ranks.reshape(probability.shape)
    budgets = {
        f"{budget:g}": (ranks < size, float(running_volume[size - 1] / running_volume[-1]))
        for budget, size in zip(percentages, budget_sizes, strict=True)
    }
    return volume, budgets


def encode(values):
    return base64.b64encode(values.tobytes(order="C")).decode("ascii")


def prepare_case(description, probability, expected, edges, events, references, *, budgets=None, reference_budgets=None):
    volume = grid_volume(edges)
    shape = volume.shape
    require(probability.shape == expected.shape == shape, "Field and physical axes disagree")
    require(np.isfinite(probability).all() and np.all(probability >= 0)
            and abs(probability.sum(dtype=np.float64) - 1.0) < 3e-6, "Invalid cell probabilities")
    mu = description["mu"]
    require(np.isfinite(mu) and mu >= 0 and np.isfinite(expected).all() and (expected >= 0).all(),
            "Invalid expected counts")
    require(np.allclose(expected, mu * probability, rtol=2e-6, atol=4e-10),
            "Expected counts differ from mean times spatial probability")
    total = float(expected.sum(dtype=np.float64))
    require(abs(total - description["mu"]) < 2e-5, "Expected count field fails mass conservation")
    require(len(events) == description["observed"], "Event list and daily truth disagree")
    if budgets is None:
        _, budgets = volume_and_budgets(probability, edges)
    volume_total = volume.sum(dtype=np.float64)
    require(budgets, "No volume budgets were supplied")
    for selection in (budgets, reference_budgets):
        if selection is None:
            continue
        require(selection.keys() == budgets.keys(), "Reference and forecast budgets disagree")
        for key, (mask, fraction) in selection.items():
            require(mask.dtype == np.bool_ and mask.shape == shape, f"Invalid voxel mask for budget {key}")
            require(abs(volume[mask].sum(dtype=np.float64) / volume_total - fraction) < 1e-9,
                    f"Physical fraction disagrees with the selected voxels for budget {key}")
    require(len({(event["sourceRow"], event["id"]) for event in events}) == len(events), "Duplicate event identity")
    plotted_events = []
    for event in events:
        def index(axis):
            coordinate = event[axis.lower()]
            require(np.isfinite(coordinate), f"Invalid {axis} coordinate for event {event['id']}")
            return (len(edges[axis]) - 2 if coordinate == edges[axis][-1]
                    else int(np.searchsorted(edges[axis], coordinate, side="right") - 1))

        cell = tuple(index(axis) for axis in "ZYX")
        require(all(0 <= idx < n for idx, n in zip(cell, shape, strict=True)), "Event is outside grid")
        require(probability[cell] > 0, f"Zero forecast probability at event {event['id']}")
        plotted_events.append({
            **event,
            "cell": list(cell),
            "hit": {budget: bool(mask[cell]) for budget, (mask, _) in budgets.items()},
            "density_nll": float(np.log(volume[cell]) - np.log(probability[cell])),
            "voxel_expected_count": float(expected[cell]),
        })

    views = {}
    shared_max = 0.0
    for plane, (axis, horizontal, vertical) in PLANES.items():
        projected = expected.sum(axis=axis, dtype=np.float64).astype("<f4")
        require(abs(float(projected.sum(dtype=np.float64)) - total) < 2e-6, f"{plane} changes total")
        shared_max = max(shared_max, float(projected.max()))
        views[plane] = {
            "axes": [horizontal, vertical],
            "values": encode(projected),
            "budgetFootprints": {budget: encode(np.packbits(mask.any(axis=axis), bitorder="little"))
                                 for budget, (mask, _) in budgets.items()},
            "sum": float(projected.sum(dtype=np.float64)),
        }
    budget_receipts = {
        budget: {"fraction": fraction, "hits": sum(e["hit"][budget] for e in plotted_events),
                 "expectedCountInVolume": float(expected[mask].sum(dtype=np.float64))}
        for budget, (mask, fraction) in budgets.items()
    }
    if reference_budgets is not None:
        for budget, (mask, _) in budgets.items():
            reference_mask, _ = reference_budgets[budget]
            budget_receipts[budget].update(
                referenceHits=sum(bool(reference_mask[tuple(event["cell"])]) for event in plotted_events),
                sameRegion=bool(np.array_equal(mask, reference_mask)),
            )
    return {
        **description, "sum": total, "shape": list(shape), "sharedMax": shared_max,
        "edges": {axis: coords.tolist() for axis, coords in edges.items()},
        "views": views, "events": plotted_events, "sources": references,
        "budgets": budget_receipts,
    }


def event_record(row, coordinates):
    return {
        "id": row["event_id"], "level": "ABCD"[int(row["energy_band"])],
        "sourceRow": int(row["source_row"]),
        **{axis: float(row[key]) for axis, key in zip("xyz", coordinates, strict=True)},
    }


def dongtan():
    root = WORKSPACE / "chazhi_6306_new6"
    date = "2023-06-09"
    archive = root / "results/new6_count_field_integration_v1/cases"
    field = archive / f"HMxT_seed{SEED}_{date}.npz"
    manifest = archive / "case_manifest.csv"
    canonical = root / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
    metrics = root / "results/new6_count_field_reporting_correction_v1/case_metrics.csv"
    row, = (r for r in read_rows(manifest) if r["date"] == date and r["method"] == "HM×T"
            and int(r["seed"]) == SEED)
    check, = (r for r in read_rows(metrics) if r["date"] == date and r["method"] == row["method"]
              and int(r["seed"]) == SEED)
    events = [event_record(r, ("x_m", "y_m", "z_m")) for r in read_rows(canonical) if r["date"] == date]
    require({f'{event["sourceRow"]}:{event["id"]}' for event in events} == set(row["event_keys"].split(";")),
            "6306 frozen cohort disagrees with the canonical continuous events")

    with np.load(field) as data:
        require(data["date"].item() == date and data["method"].item() == row["method"]
                and data["seed"].item() == SEED, "6306 field identity mismatch")
        result = prepare_case({
            "mine": "东滩煤矿", "face": "6306", "date": date, "model": row["method"],
            "mu": float(row["mu"]), "observed": int(row["true_count"]),
            "role": "主试验工作面", "gridLabel": "6306 正式试验计算域", "seed": SEED,
        }, data["probability_mass"].astype(np.float64), data["expected_count"],
            {axis: data[f"{axis.lower()}_edges"] for axis in "XYZ"}, events,
            source_hashes(field, manifest, canonical, metrics))
        true_grid = np.zeros(result["shape"], dtype=np.int16)
        for event in result["events"]:
            true_grid[tuple(event["cell"])] += 1
        require(np.array_equal(true_grid, data["true_voxel_counts"]), "6306 voxel truth mismatch")
    require(result["budgets"]["5"]["hits"] == int(check["spatial_hit_0.05_count"]),
            "6306 5% hits differ from the recorded case")
    return result


def shilawusu(field_override):
    import torch

    root = WORKSPACE / "chazhi_1208_new6"
    sys.path[:0] = [str(root / directory) for directory in ("scripts", "src")]
    from count_pilot_features import build_count_features
    from run_count_heads import ARMS, model_for_seed
    from run_spatial_pilot import ModelInputs, initialize
    from spatial_pilot_data import load_spatial_pilot

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    date = "2023-04-01"
    count_dir = root / "results/new6_count_heads_v1"
    spatial_dir = root / "results/new6_spatial_pilot_v1"
    count_path = count_dir / f"training/checkpoints/H0_seed{SEED}_best.pt"
    spatial_path = spatial_dir / f"training/checkpoints/XYZ_seed{SEED}_best.pt"
    check_path = count_dir / "frozen_case_check.json"
    events_path = root / "data/source/events_local.csv"
    metrics_path = spatial_dir / "evaluation/event_metrics.csv"
    references = source_hashes(count_path, spatial_path, check_path, events_path, metrics_path,
                               root / "data/source/daily_catalog.csv", root / "config/spatial_pilot.json")
    check = read_json(check_path)
    require(check["date"] == date and check["seed"] == SEED, "1208 prior case identity mismatch")
    for role, path in (("count", count_path), ("spatial", spatial_path)):
        require(references[path.relative_to(WORKSPACE).as_posix()] == check[f"{role}_checkpoint_sha256"],
                f"1208 {role} checkpoint differs from the audited case")

    data = load_spatial_pilot()
    features = build_count_features(data)
    selected = features.dates.index(date)
    sample = features.design[selected:selected + 1].copy()
    sample[:, ARMS["H0"]:] = 0
    head = model_for_seed(float(features.targets[features.splits["train"]].mean()), SEED)
    count = torch.load(count_path, map_location="cpu", weights_only=True)
    require(count["method"] == "H0" and count["seed"] == SEED, "1208 count model identity mismatch")
    head.load_state_dict(count["model"])
    with torch.inference_mode():
        mu = float(head.eval()(torch.from_numpy(sample))[0])
    require(abs(mu - check["mu"]) < 1e-6, "1208 reconstructed μ differs from the audited case")

    if field_override:
        references.update(source_hashes(field_override))
        with np.load(field_override) as persisted:
            log_mass = persisted["log_mass"]
            for axis in "XYZ":
                require(np.array_equal(persisted[f"{axis.lower()}_edges"], data.edges[axis]),
                        f"1208 stored field {axis} edges differ from the frozen grid")
    else:
        require(torch.cuda.is_available(), "1208 replay requires CUDA BF16 or --field-1208")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        checkpoint = torch.load(spatial_path, map_location="cpu", weights_only=True)
        device = torch.device("cuda")
        spatial, _ = initialize("XYZ", SEED, device)
        spatial.load_state_dict(checkpoint["model"])
        log_mass = ModelInputs(data, device).predict(spatial.eval(), "XYZ", date)

    keys = set(data.days[date].cd_event_ids)
    events = [event_record(r, ("local_x_m", "local_y_m", "z_m"))
              for r in read_rows(events_path) if r["event_id"] in keys]
    require({event["id"] for event in events} == keys, "1208 target-day catalog keys differ")
    probability = np.exp(log_mass, dtype=np.float64)
    result = prepare_case({
        "mine": "石拉乌素煤矿", "face": "1208", "date": date, "model": "H0×XYZ",
        "mu": mu, "observed": int(check["true_cd"]), "role": "异矿适配工作面",
        "gridLabel": "1208 描述性试验网格", "seed": SEED,
    }, probability, mu * probability, data.edges, events, references)

    reference_events = {row["event_id"]: row for row in read_rows(metrics_path) if
                        row["date"] == date and row["arm"] == "XYZ" and row["view"] == "XYZ"
                        and row["seed"] == str(SEED)}
    require(set(reference_events) == keys, "1208 spatial reference events differ")
    for event in result["events"]:
        original = reference_events[event["id"]]
        require(abs(event["density_nll"] - float(original["density_nll"])) < 2e-4,
                f"1208 frozen spatial score mismatch for {event['id']}")
        require(all(event["hit"][b] == (original[f"hit_{b}"] == "True") for b in ("5", "10")),
                f"1208 budget hits differ for {event['id']}")
    for view, value in check["expected_count_sums"].items():
        projected_total = result["sum"] if view == "XYZ" else result["views"][view]["sum"]
        require(abs(projected_total - value) < 2e-5, f"1208 {view} total differs from the audited case")
    return result


def integrated_case(directory, face, date):
    field = directory / f"{face}_{date}.npz"
    receipt_path = field.with_suffix(".json")
    receipt = read_json(receipt_path)
    events_path = WORKSPACE / f"chazhi_{face}_new6/data/source/events_local.csv"
    references = source_hashes(field, receipt_path, events_path)
    field_key = field.resolve().relative_to(WORKSPACE).as_posix() if field.resolve().is_relative_to(WORKSPACE) else field.name
    require(receipt["schema"] == "history_guided_triview_replay_v1" and receipt["archived_replay"] is True
            and (receipt["site"], receipt["date"], receipt["npz_sha256"]) == (face, date, references[field_key]),
            "Integrated forecast does not match its archived receipt")
    cases = {
        "6306": ("东滩煤矿", "主试验工作面", "学习式三视图校正", "6306 正式试验计算域"),
        "1208": ("石拉乌素煤矿", "异矿适配工作面", "保留关注区的三视图校正", "1208 描述性试验网格"),
    }
    mine, role, method, grid = cases[face]
    with np.load(field, allow_pickle=False) as archive:
        require((str(archive["site"].item()), str(archive["date"].item())) == (face, date),
                "Integrated forecast has the wrong workface or issue date")
        edges = {axis: archive[f"{axis.lower()}_edges"] for axis in "XYZ"}
        require(all(np.isfinite(edge).all() and np.all(np.diff(edge) > 0) for edge in edges.values()),
                "Integrated physical edges are invalid")
        probability = archive["p_zyx"]
        reference_probability = archive["reference_p_zyx"]
        mu = float(archive["mu_cd"].item())
        expected = archive["expected_count_zyx"]
        require(mu >= 0 and np.isfinite(mu) and np.allclose(expected, mu * probability, rtol=2e-6, atol=4e-10),
                "Integrated expected counts differ from mean times spatial probability")
        require(abs(mu - float(receipt["mu_cd"])) < 1e-10 and all(
            str(archive[key].item()) == receipt[key] for key in ("model_id", "reference_id", "count_model")
        ), "Integrated model or count source is different in its receipt")
        require(reference_probability.shape == probability.shape and np.isfinite(reference_probability).all()
                and (reference_probability >= 0).all() and abs(reference_probability.sum(dtype=np.float64) - 1) < 3e-6,
                "Integrated historical reference has an invalid geometry or probability")
        fractions = archive["budget_fractions"]
        require(fractions.ndim == 1 and np.allclose(fractions, [.01, .025, .05, .10], rtol=0, atol=1e-8),
                "Integrated case budget list has changed")
        percentages = np.round(fractions * 100, decimals=6)
        _, budgets = volume_and_budgets(probability, edges, percentages, complete_cells=face == "1208")
        _, reference_budgets = volume_and_budgets(reference_probability, edges, percentages,
                                                   complete_cells=face == "1208")
        for name, expected_masks in (("mask_zyx", budgets), ("reference_mask_zyx", reference_budgets)):
            sealed = archive[name]
            require(sealed.shape == (len(fractions), *probability.shape), f"Invalid dimensions in {name}")
            require(all(np.array_equal(mask, stored) for (mask, _), stored in zip(expected_masks.values(), sealed, strict=True)),
                    f"Recomputed selected regions differ from {name}")
        if face == "1208":
            require(all(np.array_equal(budgets[key][0], reference_budgets[key][0]) for key in ("1", "2.5")),
                    "1208 changed a protected three-dimensional region")
        catalog = {row["event_id"]: row for row in read_rows(events_path) if row["timestamp"].startswith(date)}
        events = []
        for event_id, source_row, xyz, energy in zip(archive["event_ids"], archive["event_source_rows"],
                                                      archive["event_xyz"], archive["event_energy_j"], strict=True):
            row = catalog.get(str(event_id))
            require(row is not None and int(row["source_row"]) == source_row and energy >= 10000
                    and abs(float(row["energy_j"]) - energy) < 1e-5, "Integrated event key or energy differs from catalog")
            canonical = event_record(row, ("local_x_m", "local_y_m", "z_m"))
            require(np.allclose(xyz, [canonical[axis] for axis in "xyz"], atol=1e-7, rtol=0),
                    "Integrated observed event position differs from catalog")
            events.append(canonical)
        require(len(events) == len({event["id"] for event in events}) == int(receipt["observed_events"]),
                "Integrated event count or identity mismatch")
        sealed_hashes = receipt.get("source_sha256", {})
        require(isinstance(sealed_hashes, dict), "Integrated provenance hashes must be a mapping")
        require(all(key not in references or references[key] == checksum for key, checksum in sealed_hashes.items()),
                "A materialized source hash differs from the integrated forecast receipt")
        references.update({str(key): checksum for key, checksum in sealed_hashes.items()
                           if isinstance(checksum, str) and len(checksum) == 64})
        case = prepare_case({
            "mine": mine, "face": face, "date": date, "model": method, "variant": "integrated",
            "variantLabel": "历史参考场＋三视图", "countModel": str(archive["count_model"].item()),
            "modelId": str(archive["model_id"].item()), "referenceId": str(archive["reference_id"].item()),
            "mu": mu, "observed": len(events), "role": role, "gridLabel": grid,
            "budgetRule": "完整等体积体素向下取整" if face == "1208" else "真实体积累计首次达到预算",
        }, probability, expected, edges, events, references, budgets=budgets, reference_budgets=reference_budgets)
        for budget, value in case["budgets"].items():
            sealed_value = receipt["budgets"][f"{float(budget)/100:g}"]
            require((value["hits"], value["referenceHits"], value["sameRegion"]) ==
                    (sealed_value["hits"], sealed_value["reference_hits"], sealed_value["same_region_as_reference"])
                    and abs(value["fraction"] - sealed_value["physical_fraction"]) < 1e-8
                    and abs(value["expectedCountInVolume"] - sealed_value["expected_count"]) < 2e-6,
                    "Integrated replay summaries differ from their archived receipt")
        for event in case["events"]:
            physical_volume = np.prod([np.diff(edges[axis])[index] for axis, index in zip("ZYX", event["cell"], strict=True)])
            require(abs(event["density_nll"] - np.log(physical_volume)
                        - receipt["event_voxel_mass_nll"]["corrected"][event["id"]]) < 2e-6,
                    "Integrated replay focal probability differs from its receipt")
        return case


def payload(cases):
    data = json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return "window.thesisReplayCases = " + data.replace("<", "\\u003c") + ";\n"


def write_text_atomic(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
        pending = Path(file.name)
    try:
        pending.write_text(contents, encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_standalone(path, script):
    page = (OUTPUT / "index.html").read_text(encoding="utf-8")
    for tag, content in (
        ('<link rel="stylesheet" href="replay.css">',
         '<style>\n' + (OUTPUT / "replay.css").read_text(encoding="utf-8") + '</style>'),
        ('<script defer src="cases.js"></script>', '<script>\n' + script + '</script>'),
        ('<script defer src="replay.js"></script>',
         '<script>document.addEventListener("DOMContentLoaded", () => {\n'
         + (OUTPUT / "replay.js").read_text(encoding="utf-8") + '\n});</script>'),
    ):
        require(page.count(tag) == 1, f"Unexpected standalone template marker: {tag}")
        page = page.replace(tag, content)
    write_text_atomic(path, page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-1208", type=Path, help="Use an already replayed 1208 XYZ seed42 log-mass NPZ")
    parser.add_argument("--integrated-dir", type=Path, help="Directory containing the two integrated forecast case NPZs")
    parser.add_argument("--standalone-html", type=Path, help="Also emit a self-contained file for offline replay")
    args = parser.parse_args()
    cases = [dongtan(), shilawusu(args.field_1208)]
    if args.integrated_dir:
        cases.extend(integrated_case(args.integrated_dir, face, date)
                     for face, date in (("6306", "2023-06-09"), ("1208", "2023-04-01")))
    source = OUTPUT / "cases.js"
    script = payload(cases)
    write_text_atomic(source, script)
    if args.standalone_html:
        write_standalone(args.standalone_html, script)
    for case in cases:
        print(json.dumps({key: case[key] for key in ("face", "date", "model", "mu", "observed", "sum", "budgets")},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
