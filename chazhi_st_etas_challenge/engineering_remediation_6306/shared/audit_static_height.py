"""Audit coal-relative height bands against a train-only fixed distribution."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln

from reweight_joint import loss_interval

HERE = Path(__file__).resolve().parent
STRATA = HERE.parent / 'strata'


def causal_weights(days, past_days, log_evidence):
    """Discount support for the dynamic field using labels at least two days old."""
    age = (days[:, None] - past_days[None, :]) / np.timedelta64(1, 'D')
    decay = np.where(age >= 2, np.exp2(-np.maximum(age, 0) / 28.), 0.)
    return np.clip(expit(decay @ log_evidence), .05, .95)


def main():
    with np.load(STRATA / 'coal_train_probabilities.npz') as train:
        support = (train['reference_0.0'] > 0).any(axis=0)
        counts = np.bincount(train['event_label_0.0'], minlength=len(support))
        prior = counts + support
        prior = prior / prior.sum()
    all_scores = {}
    earlier_dates = np.empty(0, dtype='datetime64[D]')
    earlier_evidence = np.empty(0)
    for name in ('validation', 'evaluation'):
        with np.load(STRATA / f'coal_{name}_probabilities.npz') as data:
            dates, idx, labels = data['dates'], data['event_day'], data['event_label_0.0']
            static = np.broadcast_to(prior, (len(dates), len(prior)))
            probability = {'static_train': static, 'reference': data['reference_0.0'], 'e20': data['corrected_0.0']}
            day = dates.astype('datetime64[D]')
            evidence = np.log(probability['e20'][idx, labels] / static[idx, labels])
            all_dates = np.concatenate((earlier_dates, day[idx]))
            all_evidence = np.concatenate((earlier_evidence, evidence))
            weight = causal_weights(day, all_dates, all_evidence)
            earlier_dates, earlier_evidence = all_dates, all_evidence
            probability['causal_mixture'] = static * (1 - weight[:, None]) + probability['e20'] * weight[:, None]
            mu_path = (HERE / 'validation_marginals.npz' if name == 'validation'
                       else HERE.parents[1] / 'engineering_ppt_6306/probability_marginals.npz')
            with np.load(mu_path) as reference:
                np.testing.assert_array_equal(dates, reference['dates'])
                mu = reference['mu']
            observed = np.zeros(static.shape, dtype=int)
            np.add.at(observed, (idx, labels), 1)
            event_scores = {}
            metrics = {}
            for method, p in probability.items():
                event_scores[method] = -np.log(p[idx, labels])
                expected = mu[:, None] * p
                pois = expected + gammaln(observed + 1)
                active = observed > 0
                pois[active] -= observed[active] * np.log(expected[active])
                metrics[method] = {'band_nll_per_event': float(event_scores[method].mean()),
                                   'band_count_nll_per_day': float(pois.sum(axis=1).mean()),
                                   'band_absolute_error_per_day': float(np.abs(expected - observed).sum(axis=1).mean())}
            delta = event_scores['e20'] - event_scores['static_train']
            all_scores[name] = {'days': len(dates), 'events': len(idx), 'scores': metrics,
                                'e20_minus_static_band_nll_event_ci95_month': loss_interval(delta, dates[idx], str(dates[0])),
                                'e20_minus_static_band_nll_event_ci95_14d': loss_interval(delta, dates[idx], str(dates[0]), 14),
                                'mean_e20_weight_in_causal_mixture': float(weight.mean())}
    result = {'training_mark_counts': counts.tolist(), 'train_fixed_prior': prior.tolist(),
              'causal_mixture_trial': 'exploratory after static contrast: equal initial odds, D-2 marks, 28d half-life, weight clipped to 0.05–0.95',
              'scored_splits': all_scores}
    (HERE / 'static_height_audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
