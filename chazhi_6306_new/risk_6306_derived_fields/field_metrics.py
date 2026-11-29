"""Same scores for validation/attribution; unweighted proper probability scores."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from .loss import SCOPES, FIELDS, score_arrays, spatial_mask, log_probabilities, grade_labels
from ._base.loss import aggregate
from .utils import table, require, sha, read_json


def primary_scores(stage, path, scope):
    totals = dict.fromkeys(FIELDS, 0.)
    mask = spatial_mask(stage.volume, SCOPES[scope])
    with np.load(path, allow_pickle=False) as f:
        ids = f['ids']; np.testing.assert_array_equal(ids, stage.evaluation)
        pc, pe = f['count'], f['energy']
        for start in range(0, len(ids), 16):
            stop = start+16; c, e = stage.targets(ids[start:stop])
            p = dict(count=torch.as_tensor(pc[start:stop], dtype=torch.float64), energy=torch.as_tensor(pe[start:stop], dtype=torch.float64))
            scores = score_arrays(p, torch.as_tensor(c, dtype=torch.float64), torch.as_tensor(e), SCOPES[scope], energy_unit=1.)
            for k, v in scores.items(): totals[k] += float(v[:, mask].sum())
    return {k: v/len(ids) for k, v in totals.items()}


def calibration_rows(prob, truth, meta, target):
    rows = []
    for scheme, edges in [('linear', np.linspace(0, 1, 11)),
                          ('rare', np.r_[0., 1e-6, 1e-5, 1e-4, 1e-3, .01, .03, .1, .3, .6, 1.])]:
        bins = np.clip(np.searchsorted(edges, prob, side='right')-1, 0, len(edges)-2)
        for b in range(len(edges)-1):
            take = bins == b
            rows.append(dict(**meta, target=target, scheme=scheme, bin=b, left=edges[b], right=edges[b+1],
                samples=int(take.sum()), positives=int(truth[take].sum()),
                predicted_probability=float(prob[take].mean()) if take.any() else np.nan,
                observed_frequency=float(truth[take].mean()) if take.any() else np.nan))
    return rows


def evaluate_fields(stages, out, seeds, arms):
    out = Path(out); records = []; summaries = []; calibration = []; distribution = []
    for stage in stages:
        ids = stage.evaluation; c0, e0 = stage.targets(ids)
        for arm, seed in [(a, s) for a in arms for s in seeds] + [(a, -1) for a in ('uniform', 'static', 'recent10')]:
            suffix = f'_seed{seed}' if seed >= 0 else ''
            path = out/'predictions'/f'{stage.name}_{arm}{suffix}.npz'
            require(sha(path) == read_json(path.with_suffix('.json'))['sha256'], 'Prediction hash mismatch')
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f['ids'], ids)
                pred = {k: torch.as_tensor(f[k], dtype=torch.float64) for k in ('count', 'energy')}
            c = torch.as_tensor(c0, dtype=torch.float64); e = torch.as_tensor(e0)
            for scope, scale in SCOPES.items():
                mask = spatial_mask(stage.volume, scale); units = int(mask.sum())
                n = aggregate(c, scale)[:, :, mask]; r = aggregate(pred['count'], scale)[:, :, mask]
                q = aggregate(pred['energy'], scale)[:, :, mask].sum(1); observed_e = aggregate(e, scale)[:, :, mask].sum(1)
                logp = log_probabilities(r); p = logp.exp(); truth = grade_labels(n); h = n[:, 2] > 0
                scores = score_arrays(pred, c, e, scale, energy_unit=1.)
                total_n, total_r = n.sum(1), r.sum(1)
                day = dict(period=stage.name, arm=arm, seed=seed, scope=scope, date=stage.dates[ids], units=units)
                for k, v in scores.items(): day[k] = v[:, mask].sum(1).numpy()
                day.update(high_Brier=(p[:, 3]-h.double()).square().sum(1).numpy(),
                    grade_Brier=(p-torch.nn.functional.one_hot(truth, 4).movedim(-1, 1)).square().sum((1, 2)).numpy(),
                    count_abs_error=(total_r-total_n).abs().sum(1).numpy(),
                    energy_abs_error_J=(q-observed_e).abs().sum(1).numpy(),
                    count_signed_error=(total_r-total_n).sum(1).numpy(),
                    energy_signed_error_J=(q-observed_e).sum(1).numpy(),
                    high_positive_units=h.sum(1).numpy(), observed_count=total_n.sum(1).numpy(), predicted_count=total_r.sum(1).numpy(),
                    observed_energy_J=observed_e.sum(1).numpy(), predicted_energy_J=q.sum(1).numpy())
                frame = pd.DataFrame(day); records.append(frame)
                prob = p[:, 3].numpy().ravel(); high = h.numpy().ravel(); flat_truth = truth.numpy().ravel()
                meta = dict(period=stage.name, arm=arm, seed=seed, scope=scope)
                row = dict(**meta, days=len(ids), units_per_day=units,
                    high_AP=float(average_precision_score(high, prob)) if high.sum() else np.nan,
                    high_observed_fraction=float(high.mean()), high_predicted_fraction=float(prob.mean()))
                row.update({k: float(frame[k].mean()) for k in (*FIELDS, 'high_Brier', 'grade_Brier', 'count_abs_error', 'energy_abs_error_J')})
                for j in range(4):
                    targets = flat_truth == j
                    row[f'grade{j}_support'] = int(targets.sum())
                    predicted = p.argmax(1).numpy().ravel()
                    row[f'grade{j}_recall'] = float((predicted[targets] == j).mean()) if targets.any() else np.nan
                    calibration += calibration_rows(p[:, j].numpy().ravel(), targets, meta, 'grade'+str(j))
                calibration += calibration_rows(prob, high, meta, 'high_occupancy')
                summaries.append(row)
                # Observational Poisson check only: pooling heterogeneous cells/days is NOT a conditional-dispersion test.
                for j in range(3):
                    observed = n[:, j].numpy().ravel(); rates = r[:, j].numpy().ravel()
                    distribution.append(dict(**meta, band=j+1, observed_mean=observed.mean(), observed_variance=observed.var(),
                        marginal_variance_mean_ratio=observed.var()/observed.mean() if observed.mean() else np.nan,
                        observed_zero_fraction=float((observed == 0).mean()), predicted_zero_fraction=float(np.exp(-rates).mean()),
                        mean_predicted_rate=float(rates.mean()), warning='pooled heterogeneous units; descriptive, not a test of conditional Poisson assumption'))
    if {s.name for s in stages} == {'A', 'B'}:
        for arm, seed in [(a, s) for a in arms for s in seeds] + [(a, -1) for a in ('uniform', 'static', 'recent10')]:
            pools = {scope: [] for scope in SCOPES}
            for stage in stages:
                suffix = f'_seed{seed}' if seed >= 0 else ''
                with np.load(out/'predictions'/f'{stage.name}_{arm}{suffix}.npz', allow_pickle=False) as f:
                    pc = torch.as_tensor(f['count'], dtype=torch.float64)
                c, _ = stage.targets(stage.evaluation); c = torch.as_tensor(c, dtype=torch.float64)
                for scope, scale in SCOPES.items():
                    mask = spatial_mask(stage.volume, scale)
                    n = aggregate(c, scale)[:, :, mask]; r = aggregate(pc, scale)[:, :, mask]
                    probs = log_probabilities(r).exp()
                    pools[scope].append((probs[:, 3].numpy().ravel(), (n[:, 2]>0).numpy().ravel(),
                                         probs.argmax(1).numpy().ravel(), grade_labels(n).numpy().ravel()))
            for scope, blocks in pools.items():
                prob, high, predicted, truth = [np.concatenate([block[i] for block in blocks]) for i in range(4)]
                prior = [r for r in summaries if r['arm']==arm and r['seed']==seed and r['scope']==scope and r['period'] in ('A','B')]
                days = sum(r['days'] for r in prior)
                row = dict(period='AB', arm=arm, seed=seed, scope=scope, days=days, units_per_day=len(prob)/days,
                    high_AP=float(average_precision_score(high, prob)) if high.sum() else np.nan,
                    high_observed_fraction=float(high.mean()), high_predicted_fraction=float(prob.mean()))
                for k in (*FIELDS, 'high_Brier', 'grade_Brier', 'count_abs_error', 'energy_abs_error_J'):
                    row[k] = sum(r[k]*r['days'] for r in prior)/days
                for j in range(4):
                    mask = truth == j; row[f'grade{j}_support'] = int(mask.sum())
                    row[f'grade{j}_recall'] = float((predicted[mask] == j).mean()) if mask.any() else np.nan
                summaries.append(row)
    frame = table(out, 'field_daily_scores', pd.concat(records, ignore_index=True))
    table(out, 'field_scores_by_seed', summaries); table(out, 'field_probability_calibration', calibration)
    table(out, 'poisson_diagnostics', distribution)
    # AB additive scores: real concatenated days, never arithmetic average of A/B means.
    groups = ['period', 'arm', 'seed', 'scope']
    numeric = [k for k in frame.select_dtypes('number') if k != 'seed']
    summary = frame.groupby(groups)[numeric].mean().reset_index()
    if {s.name for s in stages} == {'A', 'B'}:
        pooled = frame.groupby(groups[1:])[numeric].mean().reset_index(); pooled.insert(0, 'period', 'AB')
        summary = pd.concat([summary, pooled], ignore_index=True)
    table(out, 'field_score_summary', summary)
    return frame
