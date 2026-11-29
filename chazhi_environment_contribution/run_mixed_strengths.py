"""Calibrate environmental contributions on validation dates at site-specific thresholds."""

from argparse import ArgumentParser
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from count_attribution import ENVIRONMENT_GROUPS, _group_shapley, poisson_nll
from fields import Fields, GROUPS
from site_data import HERE, as_days, load_site
from spatial_attribution import ARM_NAMES, exact_scores, intervals

THRESHOLDS = {"6306": 10000, "1208": 10000, "7303": 5000, "7304": 5000}
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
OUTPUT = HERE / "results_mixed"


def original_root(site):
    return HERE / ("results" if THRESHOLDS[site] == 10000 else "results_5000")


def context_arms(groups, selected):
    for group, weight in (("baseline", np.zeros(len(groups))), ("archive", np.ones(len(groups))),
                          ("validation_mix", selected)):
        yield group, np.nan, weight
    for index, group in enumerate(groups):
        for level in LEVELS:
            weight = selected.copy()
            weight[index] = level
            yield group, level, weight


def conditional_table(arms, validation, test, days, hits=None):
    validation = np.asarray(validation)
    test = np.asarray(test)
    rows = []
    for column, (group, level, weight) in enumerate(arms):
        comparator = 0 if group in ("baseline", "archive", "validation_mix") else next(
            i for i, (g, level_i, _) in enumerate(arms) if g == group and level_i == 0)
        gain = test[:, comparator] - test[:, column]
        ci = intervals(gain[:, None], days)
        rows.append({"group": group, "strength": level, "mix": "/".join(f"{w:g}" for w in weight),
                     "validation_nll": validation[:, column].mean(), "evaluation_nll": test[:, column].mean(),
                     "evaluation_gain": gain.mean(), "ci_low": ci[0, 0], "ci_high": ci[1, 0],
                     "evaluation_n": len(test),
                     **({"hit_1pct": int(hits[:, column].sum())} if hits is not None else {})})
    return pd.DataFrame(rows)


def count_strengths(site):
    root = original_root(site) / site
    data = pd.read_csv(root / "count_forecast.csv")
    arms = pd.read_csv(root / "count_metrics.csv").sort_values("mask").arm.tolist()
    log_rate = np.log(data[arms].to_numpy())
    effect = _group_shapley(-log_rate)
    np.testing.assert_allclose(log_rate[:, 0] + effect.sum(axis=1), log_rate[:, -1], atol=1e-12)
    actual = data.n_cd.to_numpy()[:, None]
    valid, test = data.split.eq("validation").to_numpy(), data.split.eq("evaluation").to_numpy()

    def predictions(weights):
        return np.exp(log_rate[:, [0]] + effect @ weights.T)

    weights = np.array(list(product(LEVELS, repeat=len(ENVIRONMENT_GROUPS))))
    criterion = poisson_nll(actual[valid], predictions(weights)[valid]).mean(axis=0)
    selected = weights[np.argmin(np.round(criterion, 9))]
    cases = list(context_arms(ENVIRONMENT_GROUPS, selected))
    forecasts = predictions(np.stack([weight for _, _, weight in cases]))
    nll = poisson_nll(actual, forecasts)
    table = conditional_table(cases, nll[valid], nll[test], as_days(data.date[test]))
    table["evaluation_mae"] = np.abs(forecasts[test] - actual[test]).mean(axis=0)
    settings = pd.DataFrame({"group": ENVIRONMENT_GROUPS, "selected_strength": selected,
                             "has_nonzero_correction": np.max(np.abs(effect[valid]), axis=0) > 1e-9})
    return table.assign(endpoint="count"), settings.assign(endpoint="count")


def spatial_components(field, day, beta):
    observation = field.build(day)
    components = np.column_stack([observation.features[:, cols] @ beta[cols]
                                  for cols in field.col_groups.values()])
    return observation, components


def fit_space_strengths(field, validation, beta):
    # Sample the same baseline mass for every candidate on a given day.
    samples, target_sums, events = [], [], []
    for row in validation.itertuples(index=False):
        obs, features = spatial_components(field, row.day, beta)
        cumulative = np.cumsum(obs.mass, dtype=np.float64)
        cumulative /= cumulative[-1]
        count = 1536
        uniforms = (np.arange(count) + np.random.default_rng(row.day).random(count)) / count
        samples.append(features[np.searchsorted(cumulative, uniforms)])
        target_sums.append(features[obs.targets].sum(axis=0, dtype=np.float64))
        events.append(len(obs.targets))
    sample = np.stack(samples).astype(np.float64)
    count = np.asarray(events)
    summed = np.sum(target_sums, axis=0)

    def criterion(weights):
        z = logsumexp(sample @ weights, axis=1)
        return (count @ z - summed @ weights) / count.sum()

    selected = np.zeros(len(GROUPS))
    possible = np.diag(np.ones(len(GROUPS)))
    order = sorted(range(len(GROUPS)), key=lambda i: min(criterion(possible[i] * level) for level in LEVELS))
    for _ in range(3):
        previous = selected.copy()
        for index in order:
            start = selected - possible[index] * selected[index]
            selected[index] = min(LEVELS, key=lambda level: round(criterion(start + possible[index] * level), 9))
        if np.array_equal(previous, selected):
            break
    return selected, (np.max(np.abs(sample), axis=(0, 1)) > 1e-9)


def projection_field(field_logit, shape):
    mass = np.exp(field_logit - logsumexp(field_logit)).reshape(shape)
    # An equal-weight logarithmic pool of broadcast XY, XZ and YZ marginals.
    return sum(np.log(mass.sum(axis=axis, keepdims=True)) for axis in range(3)).ravel() / 3


def score(logits, targets):
    loss = logsumexp(logits) - logits[targets]
    size = max(1, int(len(logits) * 0.01))
    boundary = np.partition(logits, len(logits) - size)[-size]
    better = logits > boundary
    hits = better[targets]
    equal = logits[targets] == boundary
    if equal.any():
        budget_ties = size - np.count_nonzero(better)
        hits[equal] = np.cumsum(logits == boundary)[targets[equal]] <= budget_ties
    return loss, hits


def score_space(field, data, beta, cases, *, archival=None):
    vectors = np.stack([wt for _, _, wt in cases])
    distinct, inverse = np.unique(vectors, axis=0, return_inverse=True)
    all_loss, all_hits, projection_losses, projection_hits, days = [], [], [], [], []
    ablation_losses, ablation_hits = [], []
    audit_weights, archive_events = archival if archival is not None else (None, None)
    for row in data.itertuples(index=False):
        obs, components = spatial_components(field, row.day, beta)
        assert len(obs.targets) == row.n_cd
        base = np.log(obs.mass.astype(np.float64))
        logits = base[:, None] + components @ distinct.T
        fit = [score(logits[:, i], obs.targets) for i in range(len(distinct))]
        loss, hits = (np.column_stack(values)[:, inverse] for values in zip(*fit, strict=True))
        projection = []
        for ctx in (0, 2):
            start = logits[:, inverse[ctx]]
            pool = projection_field(start, field.grid.shape)
            projection.extend(score(start + strength * (pool - start), obs.targets) for strength in LEVELS)
        proj_loss, proj_hits = (np.column_stack(x) for x in zip(*projection, strict=True))
        all_loss.append(loss)
        all_hits.append(hits)
        projection_losses.append(proj_loss)
        projection_hits.append(proj_hits)
        days.extend([row.day] * len(obs.targets))
        if audit_weights is not None:
            archive = archive_events.loc[row.date].sort_values(["event_on_day", "mask"])
            np.testing.assert_array_equal(archive[archive["mask"].eq(0)].voxel_id, obs.targets)
            if not ablation_losses:
                # Reproduce the archived single-precision calculation separately.
                original, _, _ = exact_scores(obs, audit_weights, field.grid.volume)
                np.testing.assert_allclose(original, archive.mass_nll.to_numpy().reshape(original.shape), atol=2e-6)
            corrections = obs.features @ audit_weights
            np.testing.assert_allclose(corrections[:, -1], components.sum(axis=1), atol=2e-6)
            steps = [score(base + corrections[:, i], obs.targets) for i in range(audit_weights.shape[1])]
            audited_loss, audited_hits = (np.column_stack(x) for x in zip(*steps, strict=True))
            ablation_losses.append(audited_loss)
            ablation_hits.append(audited_hits)
    return (np.concatenate(all_loss), np.concatenate(all_hits), np.concatenate(projection_losses),
            np.concatenate(projection_hits), np.asarray(days), ablation_losses, ablation_hits)


def checked_ablation(loss, hits, days):
    output = []
    for i, group in enumerate(GROUPS):
        for name, reference, candidate in (("standalone", 0, 1 << i), ("last_in", 31 ^ (1 << i), 31)):
            diff = loss[:, reference] - loss[:, candidate]
            lo, hi = intervals(diff[:, None], days)
            output.append({"group": group, "comparison": name, "reference_arm": ARM_NAMES[reference],
                           "with_group_arm": ARM_NAMES[candidate], "reference_nll": loss[:, reference].mean(),
                           "with_group_nll": loss[:, candidate].mean(), "nll_gain": diff.mean(), "gain_ci_low": lo[0],
                           "gain_ci_high": hi[0], "events": len(loss), "reference_hits_1pct": hits[:, reference].sum(),
                           "with_group_hits_1pct": hits[:, candidate].sum()})
    return pd.DataFrame(output)


def space_strengths(site):
    root = original_root(site)
    field = Fields(load_site(site, THRESHOLDS[site], zhaolou_local=True))
    source = field.site.days[field.site.days.n_cd.gt(0)]
    validation = source[source.split.eq("validation")]
    test = source[source.split.eq("evaluation")]
    with np.load(root / "spatial_weights.npz") as archive:
        fitted = archive[site]
    beta = fitted[:, -1]
    selected, active = fit_space_strengths(field, validation, beta)
    cases = list(context_arms(GROUPS, selected))
    val_loss, _, val_proj, _, _, _, _ = score_space(field, validation, beta, cases)
    archive_events = pd.read_csv(root / site / "spatial_event_scores.csv").set_index("date").sort_index()
    test_loss, hits, test_proj, proj_hits, days, abl, abl_hits = score_space(
        field, test, beta, cases, archival=(fitted, archive_events))
    exact_abl = np.concatenate(abl)
    np.testing.assert_allclose(test_loss[:, :2], exact_abl[:, [0, 31]], atol=2e-6)
    doses = conditional_table(cases, val_loss, test_loss, days, hits).assign(endpoint="space")
    settings = pd.DataFrame({"group": GROUPS, "selected_strength": selected,
                             "has_nonzero_correction": active, "endpoint": "space"})

    projection = []
    for i, name in enumerate(("history_baseline", "calibrated_environment")):
        indices = np.arange(len(LEVELS)) + i * len(LEVELS)
        picked = np.argmin(np.round(val_proj[:, indices].mean(axis=0), 9))
        for j, (column, level) in enumerate(zip(indices, LEVELS, strict=True)):
            gain = test_proj[:, indices[0]] - test_proj[:, column]
            low, high = intervals(gain[:, None], days)
            projection.append({"context": name, "strength": level, "selected_on_validation": j == picked,
                               "validation_nll": val_proj[:, column].mean(), "evaluation_nll": test_proj[:, column].mean(),
                               "gain_vs_unfused": gain.mean(), "ci_low": low[0], "ci_high": high[0],
                               "events": len(days), "hit_1pct": int(proj_hits[:, column].sum())})
    return doses, settings, pd.DataFrame(projection), checked_ablation(exact_abl, np.concatenate(abl_hits), days)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--collect", action="store_true", help="Combine the four finished workface tables")
    args = parser.parse_args()
    sites = args.only or THRESHOLDS
    OUTPUT.mkdir(exist_ok=True)
    if args.collect:
        for name in ("融入强度曲线", "验证期融入强度", "三视图投影融合", "空间消融复核"):
            combined = pd.concat([pd.read_csv(OUTPUT / f"{site}_{name}.csv") for site in THRESHOLDS], ignore_index=True)
            combined.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        return
    for site in sites:
        count, count_settings = count_strengths(site)
        space, space_settings, projection, ablation = space_strengths(site)
        tables = {"融入强度曲线": pd.concat([space, count], ignore_index=True),
                  "验证期融入强度": pd.concat([space_settings, count_settings], ignore_index=True),
                  "三视图投影融合": projection, "空间消融复核": ablation}
        for name, table in tables.items():
            table.assign(site=site, threshold_j=THRESHOLDS[site]).to_csv(
                OUTPUT / f"{site}_{name}.csv", index=False, encoding="utf-8-sig")
        print(site, "weight profiles and projection complete", flush=True)


if __name__ == "__main__":
    main()
