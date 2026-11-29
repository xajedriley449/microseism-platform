"""Stress-test the frozen 6306 D-2 HM count head without observed event history."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
import torch


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
BENCHMARK = WORKSPACE / "chazhi_st_release_benchmark"
OUTPUT = HERE / "counts"
PATHS = 128
SEED = 63061126

sys.path.insert(0, str(BENCHMARK))
from release_hm_6306 import CountHead, FEATURES, LAGGED, MEMORY, SEEDS, prepare


class FrozenCountReplay:
    def __init__(self):
        self.dates, self.splits, self.targets, self.strict, designs = prepare()
        self.features = designs[LAGGED]
        self.starts_at = int(np.flatnonzero(self.strict)[0])
        checkpoint_dir = BENCHMARK / "hm_6306"
        self.normalization = json.loads((checkpoint_dir / "normalization.json").read_text(encoding="utf-8"))[LAGGED]
        with np.load(FEATURES) as features:
            self.parent_mean = features["mean"][:18]
            self.parent_std = features["std"][:18]
            self.day_indices = features["ids"][2:]
        with np.load(MEMORY) as memory:
            self.all_days = memory["days"].astype("datetime64[D]").astype(str)
        catalog = pd.read_csv(BENCHMARK / "cohorts/days.csv", dtype={"site": str})
        catalog = catalog.loc[catalog.site.eq("6306")].set_index("date", verify_integrity=True).loc[self.all_days]
        cd = catalog.catalog_cd_records.to_numpy()
        ab = catalog.catalog_records.to_numpy() - cd
        self.real_counts = np.column_stack((ab, cd))
        np.testing.assert_array_equal(cd[self.day_indices], self.targets)
        self.training_means = self.real_counts[self.day_indices[self.splits == "train"]].mean(axis=0)
        self.models = []
        for seed in SEEDS:
            path = checkpoint_dir / f"{LAGGED}_seed{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = CountHead(1.0)
            model.load_state_dict(checkpoint["model"])
            self.models.append((model.eval(), checkpoint["validation_scale"]))

    def actual_history(self):
        indices = self.day_indices[:, None] - np.arange(1, 10)
        history = self.real_counts[indices].reshape(-1, 18)
        memory = np.zeros(len(self.all_days))
        decay = np.exp(-1.0 / 60)
        for index, count in enumerate(self.real_counts[:-1, 1]):
            memory[index + 1] = decay * memory[index] + (1 - decay) * count
        np.testing.assert_allclose(self.history_features(history), self.features[:, 96:114], rtol=0, atol=5e-6)
        np.testing.assert_allclose(np.log1p(memory[self.day_indices]), self.features[:, 0], rtol=0, atol=2e-12)
        return history, memory[self.day_indices]

    def history_features(self, history):
        raw = np.log1p(np.asarray(history, dtype=np.float32))
        return (raw - self.parent_mean) / self.parent_std

    @torch.inference_mode()
    def predict(self, positions, history, memory):
        engineering = np.broadcast_to(self.features[positions, 114:], (len(history), 20))
        design = np.zeros((len(history), 134))
        design[:, 0] = np.log1p(memory)
        design[:, 96:114] = self.history_features(history)
        design[:, 114:] = engineering
        slots = self.normalization["slots"]
        design[:, slots] = (design[:, slots] - self.normalization["mean"]) / self.normalization["scale"]
        design[:, self.normalization["constant_slots"]] = 0
        tensor = torch.from_numpy(design.astype(np.float32))
        return np.mean([model(tensor).numpy().astype(float) * scale for model, scale in self.models], axis=0)

    def simulate(self, method):
        """Generate each next history from inputs available within the simulation only."""
        rng = np.random.default_rng(SEED)
        n_paths = PATHS if method in {"random_poisson", "recursive_hm"} else 1
        window = np.zeros((n_paths, 9, 2))
        memory = np.zeros(n_paths)
        if method == "training_means":
            window[:] = self.training_means
            memory[:] = self.training_means[1]
        elif method == "random_poisson":
            window[:] = rng.poisson(self.training_means, size=window.shape)
            memory[:] = self.training_means[1]
        decay = np.exp(-1.0 / 60)
        rates = []
        for position in range(self.starts_at, len(self.dates)):
            mu = self.predict(position, window.reshape(n_paths, 18), memory)
            rates.append(mu)
            if method == "random_poisson":
                draw = rng.poisson(self.training_means, size=(n_paths, 2))
            elif method == "recursive_hm":
                draw = np.column_stack((rng.poisson(self.training_means[0], size=n_paths), rng.poisson(mu)))
            else:
                continue
            window = np.concatenate((draw[:, None, :], window[:, :-1, :]), axis=1)
            memory = decay * memory + (1 - decay) * draw[:, 1]
        return np.stack(rates)

    def engineering_rates(self, positions):
        """Fit one regularized count baseline using only D−2 engineering slots."""
        train = self.splits == "train"
        engineering = self.features[:, 114:]
        mean = engineering[train].mean(axis=0)
        scale = engineering[train].std(axis=0)
        active = scale > 1e-9
        design = np.column_stack((np.ones(len(engineering)), (engineering[:, active] - mean[active]) / scale[active]))
        x, y = design[train], self.targets[train]

        def objective(beta):
            linear = x @ beta
            rate = np.exp(linear)
            penalty = beta.copy()
            penalty[0] = 0
            return float(np.sum(rate - y * linear) + 0.5 * (penalty @ penalty)), x.T @ (rate - y) + penalty

        start = np.zeros(x.shape[1])
        start[0] = np.log(y.mean())
        fitted = minimize(objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "maxiter": 1000})
        if not fitted.success:
            raise RuntimeError(f"Engineering count fit failed: {fitted.message}")
        return np.exp(design[positions] @ fitted.x), int(active.sum())


def score(method, rate, dates, targets):
    count_log_p = targets[:, None] * np.log(rate) - rate - gammaln(targets[:, None] + 1)
    forecast_any = (-np.expm1(-rate)).mean(axis=1)
    mean = rate.mean(axis=1)
    return pd.DataFrame({
        "method": method, "date": dates, "observed_cd": targets,
        "mean": mean, "mean_absolute_error": abs(mean - targets),
        "count_nll": np.log(rate.shape[1]) - logsumexp(count_log_p, axis=1),
        "p_any": forecast_any, "brier_any": (forecast_any - (targets > 0)) ** 2,
        "rate_10pct": np.quantile(rate, 0.1, axis=1), "rate_90pct": np.quantile(rate, 0.9, axis=1),
    })


def paired_intervals(daily):
    """Resample 14-calendar-day blocks with the same day keys across arms."""
    rows = []
    pivot = daily.pivot(index="date", columns="method", values="count_nll")
    blocks = ((pd.to_datetime(pivot.index) - pd.Timestamp(pivot.index[0])).days // 14).to_numpy()
    for reference in ("real_history", "training_rate_direct"):
        for method in pivot.columns.drop(reference):
            delta = pivot[method] - pivot[reference]
            cells = delta.groupby(blocks).agg(["sum", "size"]).to_numpy()
            draw = np.random.default_rng(SEED).integers(len(cells), size=(5000, len(cells)))
            sums, sizes = cells[draw].sum(axis=1).T
            low, high = np.quantile(sums / sizes, [0.025, 0.975])
            rows.append({"method": method, "reference": reference, "delta": delta.mean(),
                         "q025": low, "q975": high, "blocks": len(cells)})
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(1)
    replay = FrozenCountReplay()
    strict_positions = np.flatnonzero(replay.strict)
    days = replay.dates[strict_positions]
    targets = replay.targets[strict_positions]
    assert (len(days), int(targets.sum())) == (254, 137)
    history, memory = replay.actual_history()
    factual = replay.predict(strict_positions, history[strict_positions], memory[strict_positions])
    archived = pd.read_csv(BENCHMARK / "hm_6306/daily.csv", dtype={"seed": str})
    archived = archived.query("arm == @LAGGED and form == 'calibrated' and seed == 'mean_mu'").set_index("date").loc[days]
    np.testing.assert_allclose(factual, archived.mu, rtol=0, atol=1e-6)

    frames = [score("real_history", factual[:, None], days, targets)]
    for method in ("zero_history", "training_means", "random_poisson", "recursive_hm"):
        rates = replay.simulate(method)[strict_positions - replay.starts_at]
        frames.append(score(method, rates, days, targets))
    constant = np.full((len(days), 1), replay.training_means[1])
    frames.append(score("training_rate_direct", constant, days, targets))
    engineering, predictors = replay.engineering_rates(strict_positions)
    frames.append(score("engineering_direct", engineering[:, None], days, targets))
    daily = pd.concat(frames, ignore_index=True)
    daily["blind_day"] = (daily.date.to_numpy(dtype="datetime64[D]") - np.datetime64(days[0])).astype(int) + 1
    periods = {
        "all": daily.blind_day.ge(1), "days_1_30": daily.blind_day.le(30),
        "days_31_90": daily.blind_day.between(31, 90), "days_91_plus": daily.blind_day.gt(90),
    }
    summary = pd.concat([
        daily.loc[mask].groupby("method", sort=False).agg(
            days=("date", "size"), observed_cd=("observed_cd", "sum"), expected_cd=("mean", "sum"),
            count_nll=("count_nll", "mean"), brier_any=("brier_any", "mean"),
            mae=("mean_absolute_error", "mean"),
        ).assign(period=period).reset_index()
        for period, mask in periods.items()
    ], ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT / "daily.csv", index=False)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    paired_intervals(daily).to_csv(OUTPUT / "paired_intervals.csv", index=False)
    audit = {
        "head": "frozen, D-2, HM, three original calibrated checkpoint rates averaged per path",
        "replicas_per_random_arm": PATHS, "seed": SEED,
        "score": "Poisson mixture log score over the generated histories, with each path equally weighted",
        "training_only_daily_mean_ab_cd": replay.training_means.tolist(),
        "engineering_baseline": {"active_predictors": predictors, "training_days": int((replay.splits == "train").sum()),
                                 "ridge_penalty": 1.0, "source": "D-2 features in original HM slots 114:134"},
        "blind_start_inclusive": days[0], "last_scored_day": days[-1],
        "strict_dates": len(days), "target_cd": int(targets.sum()),
        "factual_max_abs_difference_vs_archived_rate": float(np.abs(factual - archived.mu).max()),
        "factual_history": "AB/CD historical channels and pre-update 60-day C+D state recomputed from source and checked against archive",
        "substitutes": {
            "zero_history": "zeros in nine-day history and 60-day memory at every issue time",
            "training_means": "training-only daily rates in the nine-day window and the long-memory state",
            "random_poisson": "training-only independent Poisson AB/CD; memory updated on generated C+D",
            "recursive_hm": "initial zero history and memory; Poisson C+D from each simulated HM path; AB from training-only Poisson",
            "training_rate_direct": "direct constant Poisson forecast from training-only C+D per day; bypasses HM",
        },
        "inference": "synthesis loops through every calendar day from the blind start; evaluates the fixed strict date subset",
    }
    (OUTPUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
