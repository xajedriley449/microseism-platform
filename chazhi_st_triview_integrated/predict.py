"""Replay the frozen history-guided three-view models on their archived inputs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
STUDY = WORKSPACE / "chazhi_st_etas_challenge"
ROUTE3 = WORKSPACE / "chazhi_st_event_process/results/v4_energy_attribution"
COUNT_FORECASTS = STUDY / "results/count_forecasts.csv"
REFERENCE_SCORES = STUDY / "results/event_forecasts.csv"
BUDGETS = (0.01, 0.025, 0.05, 0.10)
REFERENCE = "route3_raw_energy_dynamic_xyz"
MODELS = {"6306": "history_xyz_triview_residual_e20", "1208": "history_xyz_triview_protected_calibration"}
COUNT_DEFAULT = {"6306": ("HM_D2", "HM_d2_calibrated_ensemble"), "1208": ("H0_thesis", "H0_frozen_ensemble")}
SCHEMAS = {"6306": {"common": 137, "report_assisted": 139}, "1208": {"common": 105}}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_digest(path, expected):
    current = digest(path)
    if current != expected:
        raise ValueError(f"Unexpected SHA-256 for frozen input {path}")
    return current


def paths_receipt(*paths):
    return {path.relative_to(WORKSPACE).as_posix(): digest(path) for path in paths}


def normalized_mass(probability):
    mass = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("Expected finite positive probability mass in every cell")
    return mass / mass.sum(dtype=np.float64)


def budget_masks(mass, edges_xyz, site, fractions=BUDGETS):
    """Rank by physical density, using frozen ZYX index as the tie-break."""
    x, y, z = [np.diff(edges) for edges in edges_xyz]
    cell_volume = z[:, None, None] * y[None, :, None] * x[None, None, :]
    if mass.shape != cell_volume.shape or (cell_volume <= 0).any():
        raise ValueError("Probability shape does not match physical edges")
    ranked = np.argsort(-(mass / cell_volume).ravel(), kind="stable")
    volumes = np.cumsum(cell_volume.ravel()[ranked], dtype=np.float64)
    if site == "6306":
        last = np.searchsorted(volumes, volumes[-1] * np.asarray(fractions), side="left") + 1
    else:
        if not np.allclose(cell_volume, cell_volume.flat[0], rtol=0, atol=1e-10):
            raise ValueError("1208 whole-cell budgeting requires constant physical volume")
        last = [math.floor(mass.size * fraction) for fraction in fractions]
    masks = np.zeros((len(fractions), mass.size), dtype=bool)
    for mask, n in zip(masks, last, strict=True):
        mask[ranked[:n]] = True
    return masks.reshape((len(fractions), *mass.shape)), cell_volume


@dataclass
class Fields:
    probability: np.ndarray
    reference: np.ndarray


class ArchivedForecast:
    """A face-specific, strictly historical replay on verified source snapshots."""

    def __init__(self, site):
        if site not in MODELS:
            raise ValueError(f"Unsupported workface: {site}")
        if not torch.cuda.is_available():
            raise RuntimeError("Exact replay of the frozen targets requires a CUDA-enabled PyTorch environment")
        self.name = site
        torch.set_num_threads(1)
        if site == "6306":
            self._load_6306()
        else:
            self._load_1208()
        self.dates = {day.isoformat(): i for i, day in enumerate(self.site.dates)}
        event_source = WORKSPACE / f"chazhi_{site}_new6/data/source/events_local.csv"
        labels = pd.read_csv(event_source, dtype={"event_id": str}).set_index("event_id", verify_integrity=True)
        self.event_sources = labels.loc[self.site.event_ids, "source_row"].to_numpy(dtype=int)
        counts = pd.read_csv(COUNT_FORECASTS, dtype={"site": str})
        self.counts = counts[counts.site == site]
        self.support = set(self.counts[self.counts.method == COUNT_DEFAULT[site][0]].date)
        self.reference_archive = self._read_scores(REFERENCE_SCORES, "route3")
        self.candidate_archive = self._read_scores(self.candidate_path, self.candidate_score_id)
        for cohort, expected in SCHEMAS[site].items():
            a = self.reference_archive[self.reference_archive.cohort == cohort]
            b = self.candidate_archive[self.candidate_archive.cohort == cohort]
            keys = ["date", "event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3"]
            paired = a[keys].merge(b[keys], on=keys, validate="one_to_one")
            if len(a) != expected or len(b) != expected or len(paired) != expected:
                raise ValueError(f"Frozen target cohorts disagree for {site} {cohort}")
        self.provenance.update(paths_receipt(COUNT_FORECASTS, REFERENCE_SCORES, self.candidate_path,
                                             ROUTE3 / site / "model_state.json"))
        self.provenance.update(self.site.source_hashes)

    def _load_6306(self):
        directory = STUDY / "trained_optimization/6306"
        sys.path.insert(0, str(directory))
        import train_residual as trained

        extended = directory / "extended"
        lock_path = extended / "validation_lock.json"
        protocol_path = extended / "training_protocol.json"
        validation = read_json(lock_path)
        protocol = read_json(protocol_path)
        self.engine = trained.Trainer()
        self.site = self.engine.site
        if validation["epoch"] != 20 or validation["strength"] != 1.0 or protocol["source_hashes"] != self.site.source_hashes:
            raise ValueError("The 6306 checkpoint selection or source snapshot differs from the audited model")
        self.strength = float(validation["strength"])
        decoder = extended / "decoder_e20.pt"
        check_digest(decoder, validation["checkpoint_sha256"])
        check_digest(extended / "validation_profile.csv", validation["validation_profile_sha256"])
        source_script = directory / "train_residual.py"
        check_digest(source_script, protocol["code_sha256"])
        encoders = self.engine.replay.train.source_paths(42)
        for path in encoders:
            check_digest(path, protocol["three_view_initial_encoders_sha256"][path.name])
        self.engine.model.decoder.load_state_dict(torch.load(decoder, map_location="cpu", weights_only=True))
        self.engine.model.eval()
        self.candidate_path = extended / "evaluation_events.csv"
        self.candidate_score_id = "trained_triview_residual"
        self.provenance = paths_receipt(lock_path, protocol_path, decoder, source_script, *encoders)

    def _load_1208(self):
        directory = STUDY / "1208_optimization"
        sys.path.insert(0, str(directory))
        import protect_replay as protected

        protected_protocol = directory / "protected/protocol.json"
        protected_lock = directory / "protected/validation_lock.json"
        width_lock = directory / "width_views/validation_lock.json"
        width_protocol = directory / "width_views/protocol.json"
        protocol = read_json(protected_protocol)
        lock = read_json(protected_lock)
        width = read_json(width_lock)
        self.engine = protected.reference.Replay()
        self.site = self.engine.frozen.site
        if self.engine.source_lock() != protocol["source"] or width["alpha"] != protected.ALPHA:
            raise ValueError("The 1208 source snapshots or view weight differ from the audited model")
        self.protect = protected
        check_digest(protected_protocol, lock["protocol_sha256"])
        check_digest(directory / "protected/validation_forecasts.csv", lock["validation_sha256"])
        check_digest(width_lock, protocol["width_view_lock_sha256"])
        check_digest(directory / "protect_replay.py", protocol["code_sha256"])
        check_digest(width_protocol, width["protocol_sha256"])
        check_digest(directory / "width_triview.py", read_json(width_protocol)["code_sha256"])
        self.candidate_path = directory / "protected/evaluation_events.csv"
        self.candidate_score_id = "protected_calibration"
        self.provenance = paths_receipt(protected_protocol, protected_lock, width_lock, width_protocol,
                                        directory / "protect_replay.py", directory / "width_triview.py")
        self.provenance.update({"locked_xyz_weight/" + key: value for key, value in self.engine.model_receipts.items()
                                if key.startswith("XYZ_MS/")})

    def _read_scores(self, path, method):
        table = pd.read_csv(path, dtype={"site": str, "event_id": str})
        selected = table[(table.site == self.name) & (table.method == method)].copy()
        if selected.duplicated(["cohort", "date", "event_id"]).any():
            raise ValueError(f"Repeated frozen focal target in {path}")
        return selected

    def _day(self, day):
        if day not in self.support or day not in self.dates:
            raise ValueError(f"{self.name} {day} is outside the supported historical replay cohort")
        return self.dates[day]

    def count(self, day, mode, supplied):
        if supplied is not None:
            if not math.isfinite(supplied) or supplied < 0:
                raise ValueError("An externally supplied daily expectation must be finite and nonnegative")
            return supplied, "supplied_mu_cd"
        archived, name = COUNT_DEFAULT[self.name] if mode == "default" else ("route3", "route3_count_frozen")
        means = self.counts[(self.counts.date == day) & (self.counts.method == archived)].mu.unique()
        if len(means) != 1 or not np.isfinite(means[0]) or means[0] < 0:
            raise ValueError(f"Missing or inconsistent {name} expectation for {self.name} {day}")
        return float(means[0]), name

    def predict(self, day):
        d = self._day(day)
        r3 = self.engine.r3 if self.name == "6306" else self.engine.frozen
        history = r3.library.history_indices(d)
        timestamps = self.site.times[history]
        if np.any(timestamps < d-9) or np.any(timestamps >= d):
            raise ValueError(f"The frozen history crosses the issue boundary for {day}")
        reference = r3.components(d, "raw_dynamic").density_field().transpose(2, 1, 0)
        if self.name == "6306":
            engine_day = self.engine.t_index[day]
            self.engine.replay.check_batch(self.engine.context, engine_day, self.engine.device)
            delta = self.engine.exact_delta(d).transpose(2, 1, 0)
            primary = reference.astype(np.float64) * np.exp(self.strength * delta)
            self.engine.cache.pop(d, None)
        else:
            obs = self.engine.data.days[day]
            if any(date.fromisoformat(day) - date.fromisoformat(d) < timedelta(days=2) for d in obs.advance_days):
                raise ValueError(f"The mining input crosses the D-2 boundary for {day}")
            if any(date.fromisoformat(d) >= date.fromisoformat(day) for d in obs.history_days):
                raise ValueError(f"The neural history crosses the issue boundary for {day}")
            device = self.engine.device
            models = self.engine.models["XYZ_MS"]
            view = torch.zeros(self.engine.data.shape, device=device, dtype=torch.float32)
            for _, model in models:
                logits = self.engine.inputs.predict(model, "XYZ_MS", day)
                view.add_(torch.as_tensor(logits, device=device).exp_(), alpha=1.0 / len(models))
            view_total = view.sum(dtype=torch.float64)
            if abs(view_total.item() - 1.0) > 4e-6 or view.min().item() <= 0:
                raise ValueError(f"Invalid frozen three-view probability field for {day}")
            view_log = view.log_() - view_total.log().float()
            narrow = self.protect.narrow(self.engine, d).density_field().transpose(2, 1, 0)
            original_log, narrow_log = [self.protect.probabilities(torch.as_tensor(np.ascontiguousarray(value),
                                       device=device).log_()) for value in (reference, narrow)]
            candidate = self.protect.probabilities(torch.lerp(narrow_log, view_log, self.protect.ALPHA))
            constrained = self.protect.protect(original_log, candidate)
            primary = (constrained.double() - torch.logsumexp(constrained.double().flatten(), dim=0)).exp().cpu().numpy()
            # The protected masks are defined by the frozen float32 log scores. Ranking the
            # raw mass array instead would break ties that were equal in the original replay.
            reference = original_log.double().exp().cpu().numpy()
        return Fields(normalized_mass(primary), normalized_mass(reference))

    def targets(self, day):
        d = self._day(day)
        return np.flatnonzero((self.site.times >= d) & (self.site.times < d+1) & (self.site.energy_j >= 10_000))

    def check_case(self, day, fields, selected_masks, reference_masks):
        targets = self.targets(day)
        keys = list(self.site.event_ids[targets])
        cells = tuple(self.site.voxels[targets, ::-1].T)
        if self.name == "1208" and not np.array_equal(selected_masks[:2], reference_masks[:2]):
            raise ValueError(f"After normalization the protected regions differ from Route 3 at {day}")
        records = {}
        for forecast, masks, archive, label in ((fields.probability, selected_masks, self.candidate_archive, "corrected"),
                                                 (fields.reference, reference_masks, self.reference_archive, "reference")):
            scores = archive[archive.date == day]
            nll = -np.log(forecast[cells])
            if not scores.empty:
                # A day may belong to both the strict and report-assisted cohorts.
                scores = scores.drop(columns="cohort").drop_duplicates()
                if scores.event_id.duplicated().any() or set(scores.event_id) != set(keys):
                    raise ValueError(f"Frozen focal target keys differ for {day} {label}")
                scores = scores.set_index("event_id").loc[keys]
                np.testing.assert_array_equal(scores[["ix", "iy", "iz"]].to_numpy(dtype=int), self.site.voxels[targets])
                np.testing.assert_array_equal(scores.source_row.to_numpy(dtype=int), self.event_sources[targets])
                np.testing.assert_allclose(scores.mass_nll, nll, rtol=0, atol=2e-5)
                for idx, budget in enumerate(("hit_1", "hit_2p5")):
                    np.testing.assert_array_equal(scores[budget].to_numpy(dtype=int), masks[idx][cells])
            records[label] = {key: float(value) for key, value in zip(keys, nll, strict=True)}
        return records


def save_npz(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=path.name, suffix=".npz", dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", prefix=path.name, suffix=".json", dir=path.parent,
                            delete=False) as temp:
        json.dump(value, temp, ensure_ascii=False, allow_nan=False, indent=2)
        temp.write("\n")
        temporary = Path(temp.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def release(engine, day, output, mode, supplied):
    day = date.fromisoformat(day).isoformat()
    mu, count_model = engine.count(day, mode, supplied)
    field = engine.predict(day)
    masks, volume = budget_masks(field.probability, engine.site.edges, engine.name)
    reference_masks, _ = budget_masks(field.reference, engine.site.edges, engine.name)
    target_scores = engine.check_case(day, field, masks, reference_masks)
    indices = engine.targets(day)
    coords = tuple(engine.site.voxels[indices, ::-1].T)
    expected = mu * field.probability
    totals = {name: float(expected.sum(axis=axis).sum()) for axis, name in enumerate(("XY", "XZ", "YZ"))}
    totals["XYZ"] = float(expected.sum())
    np.testing.assert_allclose(list(totals.values()), mu, atol=1e-10, rtol=1e-12)
    edges = {f"{axis}_edges": values for axis, values in zip("xyz", engine.site.edges, strict=True)}
    arrays = {"site": engine.name, "date": day, "model_id": MODELS[engine.name], "reference_id": REFERENCE,
              "count_model": count_model, "mu_cd": mu, "p_zyx": field.probability,
              "expected_count_zyx": expected, "reference_p_zyx": field.reference, **edges,
              "budget_fractions": np.asarray(BUDGETS), "mask_zyx": masks, "reference_mask_zyx": reference_masks,
              "mask_1_zyx": masks[0], "mask_2p5_zyx": masks[1], "event_ids": engine.site.event_ids[indices],
              "event_source_rows": engine.event_sources[indices], "event_xyz": engine.site.xyz[indices],
              "event_energy_j": engine.site.energy_j[indices]}
    save_npz(output, arrays)
    issue = date.fromisoformat(day)
    budget_audit = {}
    for budget, mask, ref_mask in zip(BUDGETS, masks, reference_masks, strict=True):
        budget_audit[str(budget)] = {"physical_fraction": float(volume[mask].sum() / volume.sum()),
                                    "same_region_as_reference": bool(np.array_equal(mask, ref_mask)),
                                    "hits": int(mask[coords].sum()), "reference_hits": int(ref_mask[coords].sum()),
                                    "expected_count": float(expected[mask].sum())}
    audit = {"schema": "history_guided_triview_replay_v1", "site": engine.name, "date": day,
             "model_id": MODELS[engine.name], "reference_id": REFERENCE, "count_model": count_model, "mu_cd": mu,
             "archived_replay": True, "issue_time": day + "T00:00:00+08:00",
             "history_start": (issue-timedelta(days=9)).isoformat(), "history_end_exclusive": day,
             "workface_geometry_max_date": (issue-timedelta(days=2)).isoformat(),
             "target_energy_j_minimum": 10000, "observed_events": len(indices), "projection_count_sums": totals,
             "budgets": budget_audit, "event_voxel_mass_nll": target_scores,
             "source_sha256": engine.provenance, "npz_sha256": digest(output)}
    write_json(output.with_suffix(".json"), audit)
    print(json.dumps({key: audit[key] for key in ("site", "date", "model_id", "count_model", "mu_cd", "observed_events", "budgets")},
                     ensure_ascii=False), flush=True)


def verify(engine, output):
    """Recompute all canonical positive evaluation dates and compare exact event arrays."""
    result = []
    days = sorted(set(engine.candidate_archive.date))
    for index, day in enumerate(days, 1):
        field = engine.predict(day)
        masks, _ = budget_masks(field.probability, engine.site.edges, engine.name, BUDGETS[:2])
        reference_masks, _ = budget_masks(field.reference, engine.site.edges, engine.name, BUDGETS[:2])
        scores = engine.check_case(day, field, masks, reference_masks)
        for label, archive, selected in (("corrected", engine.candidate_archive, masks),
                                          ("reference", engine.reference_archive, reference_masks)):
            filtered = archive[archive.date == day]
            for row in filtered.itertuples(index=False):
                key = row.iz, row.iy, row.ix
                result.append({"cohort": row.cohort, "channel": label, "date": day, "event_id": row.event_id,
                               "mass_nll": scores[label][row.event_id], "hit_1": int(selected[0][key]),
                               "hit_2p5": int(selected[1][key])})
        if index % 15 == 0:
            print(f"{engine.name} 复算 {index}/{len(days)} 日", flush=True)
    rows = pd.DataFrame(result)
    summary = rows.groupby(["cohort", "channel"]).agg(events=("event_id", "size"),
                            mean_mass_nll=("mass_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).reset_index()
    for row in summary.itertuples(index=False):
        if row.events != SCHEMAS[engine.name][row.cohort]:
            raise ValueError("Exact replay lost a canonical target event")
    write_json(output, {"site": engine.name, "days": len(days), "summary": summary.to_dict("records"),
                        "source_sha256": engine.provenance, "score_parity_absolute_tolerance": 2e-5})
    print(summary.to_string(index=False), flush=True)


def main():
    parser = ArgumentParser(description="按已归档日期复算历史逐震参考场引导的三视图预测")
    parser.add_argument("--site", choices=MODELS, required=True)
    parser.add_argument("--date", help="北京时间目标日，如 2023-06-09")
    parser.add_argument("--output", type=Path, help="预测 NPZ 或验证 JSON 的输出位置")
    parser.add_argument("--count-model", choices=("default", "route3"), default="default")
    parser.add_argument("--mu-cd", type=float, help="提供外部日预计次数时覆盖默认归档模型")
    parser.add_argument("--verify", action="store_true", help="复算全部已归档非零评价日并对账")
    args = parser.parse_args()
    if bool(args.date) == args.verify:
        parser.error("必须在 --date 与 --verify 中选择一种")
    if args.verify and (args.mu_cd is not None or args.count_model != "default"):
        parser.error("--verify 检验固定空间概率，不使用次数选项")
    if args.mu_cd is not None and args.count_model != "default":
        parser.error("--mu-cd 与指定归档次数模型不能同时使用")
    sys.dont_write_bytecode = True
    engine = ArchivedForecast(args.site)
    if args.verify:
        output = args.output or ROOT / "audits" / f"{args.site}_parity.json"
        verify(engine, output)
    else:
        output = args.output or ROOT / "cases" / f"{args.site}_{args.date}.npz"
        if output.suffix.lower() != ".npz":
            parser.error("预测输出应使用 .npz 后缀")
        release(engine, args.date, output, args.count_model, args.mu_cd)


if __name__ == "__main__":
    main()
