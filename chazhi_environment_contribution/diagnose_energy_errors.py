"""Diagnose forecast errors and test three small, causal repairs on the frozen dates."""

import json

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.linear_model import LogisticRegression, TweedieRegressor
from sklearn.preprocessing import StandardScaler

from energy_marks import ENERGY_BANDS
from run_energy_fields import OUTPUT
from run_mixed_strengths import original_root
from site_data import load_site
from spatial_attribution import intervals


def daily_inputs(site):
    folder = OUTPUT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    threshold = protocol["threshold_j"]
    site_data = load_site(site, threshold, zhaolou_local=True)
    catalogue = site_data.events[site_data.events.energy_j.ge(threshold)]
    day = catalogue.day.to_numpy()
    energy = catalogue.energy_j.to_numpy() / 1000
    rates = pd.read_csv(original_root(site) / site / "count_forecast.csv").set_index("day")
    archived = pd.read_csv(folder / "daily_energy.csv")
    archived = archived[archived.model.eq(protocol["selected_model"])].set_index("day")
    archive_energy = f"expected_j_{protocol['energy_mode']}"
    rows, histories, active = [], [], []
    for row in site_data.days.itertuples(index=False):
        left9, left30, start, end = np.searchsorted(day, [row.day - 9, row.day - 30, row.day, row.day + 1])
        previous_nine = energy[left9:start]
        happened = energy[start:end]
        assert len(happened) == row.n_cd
        assert (day[left30:start] < row.day).all()
        mu = float(rates.at[row.day, protocol["count_arm"]])
        stored = archived.loc[row.day] if row.day in archived.index else None
        if stored is not None:
            np.testing.assert_allclose([stored.actual_j, stored.expected_count, stored.recent9_j],
                                       [happened.sum() * 1000, mu, previous_nine.sum() * 1000 / 9])
        rows.append({"day": row.day, "date": row.date, "split": row.split, "actual_count": row.n_cd,
                     "actual_kj": happened.sum(), "count_mu": mu, "recent9_kj": previous_nine.sum() / 9,
                     "archive_kj": float(stored[archive_energy]) / 1000 if stored is not None else np.nan})
        histories.append((previous_nine, energy[left30:start]))
        active.append(happened)
    return pd.DataFrame(rows), histories, active, threshold / 1000


def score(y, value):
    result = value - y
    return float(np.mean(np.abs(result))), float(np.sqrt(np.mean(result**2)))


def learn_mark(y, mu, windows, sample, validation):
    candidates = []
    for w, period in enumerate((9, 30)):
        for shrinkage in (8, 24):
            for fraction in (.95, .98, 1.):
                cap = float(np.quantile(sample, fraction))
                anchor = float(np.minimum(sample, cap).mean())
                conditional = np.array([(np.minimum(past[w], cap).sum() + shrinkage * anchor) /
                                        (len(past[w]) + shrinkage) for past in windows])
                _, rmse = score(y[validation], (mu * conditional)[validation])
                candidates.append((rmse, conditional, {"window_days": period, "shrinkage_events": shrinkage,
                                                        "cap_percentile": fraction, "cap_kj": cap}))
    _, mark, spec = min(candidates, key=lambda x: x[0])
    return mark, spec


def history_features(rows, windows, threshold):
    last9 = np.array([len(pair[0]) / 9 for pair in windows])
    last30 = np.array([len(pair[1]) / 30 for pair in windows])
    excess9 = np.array([np.maximum(pair[0] - threshold, 0.).sum() / 9 for pair in windows])
    excess30 = np.array([np.maximum(pair[1] - threshold, 0.).sum() / 30 for pair in windows])
    temporal = np.log1p(np.column_stack([rows.count_mu, last9, last30]))
    return temporal, np.column_stack([temporal, np.log1p(excess9), np.log1p(excess30)])


def hurdle_count(y, mu, feature, train, valid):
    scaler = StandardScaler().fit(feature[train])
    feature = np.clip(scaler.transform(feature), -5, 5)
    count_if_positive = mu / -np.expm1(-mu)
    candidates = []
    for c in (.03, .3, 3.):
        model = LogisticRegression(C=c, max_iter=500).fit(feature[train], y[train] > 0)
        active = model.predict_proba(feature)[:, 1]
        estimate = active * count_if_positive
        valid_nll = (estimate[valid] - xlogy(y[valid], estimate[valid])).mean()
        candidates.append((valid_nll, estimate, {"C": c}))
    _, estimate, spec = min(candidates, key=lambda x: x[0])
    return estimate, spec


def excess_energy(y, count, mu, feature, threshold, train, valid):
    excess = np.maximum(y - count * threshold, 0.)
    scale = max(float(excess[train].mean()), 1.)
    scaler = StandardScaler().fit(feature[train])
    feature = np.clip(scaler.transform(feature), -5, 5)
    candidates = []
    for penalty in (.1, 1., 10.):
        fit = TweedieRegressor(power=1.5, link="log", alpha=penalty, max_iter=500)
        fit.fit(feature[train], excess[train] / scale)
        if fit.n_iter_ >= fit.max_iter:
            raise RuntimeError("Daily energy regressor did not converge")
        estimate = mu * threshold + fit.predict(feature) * scale
        _, rmse = score(y[valid], estimate[valid])
        candidates.append((rmse, estimate, {"penalty": penalty, "link": "log", "power": 1.5}))
    _, estimate, spec = min(candidates, key=lambda x: x[0])
    return estimate, spec


def diagnosis(site, rows, outcome, count, forecast):
    output = []
    for name in ("train", "validation", "evaluation"):
        mask = rows.split.eq(name).to_numpy()
        observed = outcome[mask]
        total_count = count[mask].sum()
        report = {"site": site, "phase": name, "days": int(mask.sum()), "target_events": int(total_count),
                  "actual_mean_count": float(count[mask].mean()), "predicted_mean_count": float(rows.count_mu[mask].mean()),
                  "actual_zero_share": float(np.mean(count[mask] == 0)),
                  "predicted_zero_share_poisson": float(np.exp(-rows.count_mu[mask]).mean()),
                  "actual_mean_event_kj": float(observed.sum() / total_count),
                  "max_day_kj": float(observed.max())}
        if name == "train":
            output.append(report)
            continue
        selected = forecast[mask]
        mu = rows.count_mu.to_numpy()[mask]
        conditional = selected / mu
        count_term = (mu - count[mask]) * conditional
        mark_term = count[mask] * conditional - observed
        np.testing.assert_allclose(count_term + mark_term, selected - observed, atol=1e-8)
        zeros = count[mask] == 0
        reference = rows.recent9_kj.to_numpy()[mask]
        peak = int(np.argmax(observed))
        report.update(predicted_mean_event_kj=float(selected.sum() / mu.sum()),
                      count_error_mean_kj=float(count_term.mean()), mark_error_mean_kj=float(mark_term.mean()),
                      count_error_abs_mean_kj=float(np.abs(count_term).mean()), mark_error_abs_mean_kj=float(np.abs(mark_term).mean()),
                      zero_days=int(zeros.sum()), baseline_zero_day_mae_kj=float(reference[zeros].mean()),
                      model_zero_day_mae_kj=float(selected[zeros].mean()),
                      baseline_active_day_mae_kj=float(np.abs(reference[~zeros]-observed[~zeros]).mean()),
                      model_active_day_mae_kj=float(np.abs(selected[~zeros]-observed[~zeros]).mean()),
                      peak_date=rows.date[mask].iloc[peak], peak_count=int(count[mask][peak]),
                      peak_forecast_count=float(mu[peak]), peak_model_kj=float(selected[peak]),
                      peak_sse_share=float((selected[peak]-observed[peak])**2 / np.sum((selected-observed)**2)),
                      peak_actual_per_event_kj=float(observed[peak] / count[mask][peak]),
                      peak_forecast_per_event_kj=float(conditional[peak]),
                      active_original_rmse_kj=score(observed[~zeros], selected[~zeros])[1],
                      active_oracle_count_rmse_kj=score(observed[~zeros], count[mask][~zeros] * conditional[~zeros])[1],
                      active_oracle_mark_rmse_kj=score(observed[~zeros], mu[~zeros] * (observed[~zeros] / count[mask][~zeros]))[1])
        output.append(report)
    return output


def experiment(site):
    rows, histories, active, threshold = daily_inputs(site)
    train, validation, test = (rows.split.eq(phase).to_numpy() for phase in ("train", "validation", "evaluation"))
    assert rows.day[train].max() < rows.day[validation].min() < rows.day[test].min()
    observed = rows.actual_kj.to_numpy()
    count = rows.actual_count.to_numpy()
    mu = rows.count_mu.to_numpy()
    old = rows.archive_kj.to_numpy()
    base = rows.recent9_kj.to_numpy()
    sample = np.concatenate([active[i] for i in np.flatnonzero(train)])
    daily, energy_features = history_features(rows, histories, threshold)
    mark, mark_spec = learn_mark(observed, mu, histories, sample, validation)
    adjusted, count_spec = hurdle_count(count, mu, daily, train, validation)
    excess, excess_spec = excess_energy(observed, count, mu, energy_features, threshold, train, validation)
    choices = {"recent9": (base, mu), "original": (old, mu), "adaptive_mark": (mu * mark, mu),
               "occurrence_gate": (adjusted * mark, adjusted), "direct_excess": (excess, mu)}
    specs = {"adaptive_mark": mark_spec, "occurrence_gate": count_spec, "direct_excess": excess_spec}
    names = tuple(choices)
    best = min(names, key=lambda name: score(observed[validation], choices[name][0][validation])[1])
    scores, forecasts = [], []
    for name, (value, rate) in choices.items():
        if name != "recent9" and not np.all(value[validation | test] >= rate[validation | test] * threshold - 1e-6):
            raise ValueError(f"Inconsistent energy/count forecasts for {site}/{name}")
        vmae, vrmse = score(observed[validation], value[validation])
        mae, rmse = score(observed[test], value[test])
        err = np.abs(observed[test] - value[test])
        baseerr = np.abs(observed[test] - base[test])
        base_gain = np.column_stack([baseerr - err, baseerr**2 - err**2])
        low, high = intervals(base_gain, rows.day[test].to_numpy())
        count_loss = rate[test] - xlogy(count[test], rate[test])
        original_count_loss = mu[test] - xlogy(count[test], mu[test])
        head_gain = original_count_loss - count_loss
        olderr = np.abs(observed[test] - old[test])
        extra_low, extra_high = intervals(np.column_stack([olderr - err, head_gain]), rows.day[test].to_numpy())
        zero = count[test] == 0
        scores.append({"site": site, "model": name, "validation_selected": name == best,
                       "validation_mae_kj": vmae, "validation_rmse_kj": vrmse, "evaluation_mae_kj": mae,
                       "evaluation_rmse_kj": rmse, "evaluation_bias_kj": float((value[test]-observed[test]).mean()),
                       "evaluation_zero_day_mae_kj": float(err[zero].mean()), "evaluation_active_day_mae_kj": float(err[~zero].mean()),
                       "mae_gain_vs_recent9_kj": float(base_gain[:, 0].mean()), "mae_gain_ci_low": low[0], "mae_gain_ci_high": high[0],
                       "mse_gain_vs_recent9_kj2": float(base_gain[:, 1].mean()), "mse_gain_ci_low": low[1], "mse_gain_ci_high": high[1],
                       "mae_gain_vs_original_kj": float((olderr-err).mean()),
                       "mae_gain_original_ci_low": extra_low[0], "mae_gain_original_ci_high": extra_high[0],
                       "count_nll_gain_vs_original": float(head_gain.mean()),
                       "count_gain_ci_low": extra_low[1], "count_gain_ci_high": extra_high[1],
                       "settings": json.dumps(specs.get(name, {}), ensure_ascii=False)})
        forecasts.append(rows.loc[validation | test, ["date", "day", "split", "actual_count", "actual_kj"]].assign(
            site=site, model=name, expected_count=rate[validation | test], expected_kj=value[validation | test]))
    analysis = diagnosis(site, rows, observed, count, old)
    return pd.DataFrame(analysis), pd.DataFrame(scores), pd.concat(forecasts, ignore_index=True)


def main():
    results = list(zip(*(experiment(site) for site in ENERGY_BANDS), strict=True))
    for filename, frames in zip(("累计能量误差拆解", "累计能量修复补测", "累计能量修复逐日预测"), results, strict=True):
        summary = pd.concat(frames, ignore_index=True)
        summary.to_csv(OUTPUT / f"{filename}.csv", index=False, encoding="utf-8-sig")
        print(filename, len(summary))


if __name__ == "__main__":
    main()
