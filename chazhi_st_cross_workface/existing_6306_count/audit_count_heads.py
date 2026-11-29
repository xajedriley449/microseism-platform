"""Check original H/HM parity and source-only sensitivity to unavailable mining inputs."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE = ROOT / 'chazhi_6306_new6'
PARENT = ROOT / 'chazhi_6306_new4'
TARGET = ROOT / 'chazhi_1208_new6'
sys.path.insert(0, str(SOURCE / 'src'))
from count_field_runtime import CountHead

SOURCE_RUN = SOURCE / 'results/new6_count_field_integration_v1'
FEATURES = PARENT / 'results/multiview_count_head_v1/input_features.npz'
DAILY_STATE = PARENT / 'results/height_memory_count_v1/dynamic_daily_state.npz'
TARGET_DAILY = TARGET / 'data/source/daily_catalog.csv'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def poisson_nll(mu, observed):
    return np.mean(mu - observed * np.log(mu) + np.array([math.lgamma(int(n) + 1) for n in observed]))


def main():
    torch.set_num_threads(1)
    source_rows = read_csv(SOURCE_RUN / 'daily_predictions.csv')
    source_refs = {(row['method'], row['seed']): [] for row in source_rows}
    for row in source_rows:
        source_refs[row['method'], row['seed']].append(row)
    with np.load(FEATURES) as features, np.load(DAILY_STATE) as state:
        ids = features['ids']
        h = features['H']
        std = features['std']
        count = state['countsA'].sum(axis=1)
        m = state['M']
        state_dates = state['days']
    parent_dates = source_refs['H', '42']
    if (list(ids) != [int(row['day_index']) for row in parent_dates]
            or state_dates[ids].astype(str).tolist() != [row['date'] for row in parent_dates]):
        raise ValueError('Source feature days and original predictions disagree')
    train = np.array([row['split'] == 'train' for row in parent_dates])
    evaluation = np.array([row['split'] == 'evaluation' for row in parent_dates])
    y = np.asarray([int(row['n_cd']) for row in parent_dates])[evaluation]
    recurrence = np.empty_like(m)
    current = 0.0
    a = math.exp(-1.0 / 60.0)
    for i, n in enumerate(count):
        recurrence[i] = current
        current = a * current + (1.0 - a) * n
    max_recurrence_error = float(np.max(np.abs(recurrence - m)))
    if max_recurrence_error > 1e-12:
        raise ValueError(f'The pre-update scalar recurrence did not reproduce HM: {max_recurrence_error}')
    lm = np.log1p(m[ids])
    m_mean, m_std = float(lm[train].mean()), float(lm[train].std())
    inputs = np.zeros((len(ids), 134), dtype=np.float32)
    inputs[:, 96:134] = h
    source_data = [FEATURES, DAILY_STATE, SOURCE_RUN / 'daily_predictions.csv', TARGET_DAILY]
    results = []
    same_day_l2 = []
    with torch.inference_mode():
        for group in ('H', 'HM'):
            x = inputs.copy()
            if group == 'HM':
                x[:, 0] = (lm - m_mean) / m_std
            for seed in ('42', '43', '44'):
                path = SOURCE_RUN / f'checkpoints/{group}_seed{seed}_best.pt'
                source_data.append(path)
                payload = torch.load(path, map_location='cpu', weights_only=False)
                model = CountHead().requires_grad_(False).eval()
                model.load_state_dict(payload['model'], strict=True)
                weights = model.net[0].weight.detach().numpy()
                same_day_l2.append(np.linalg.norm(weights[:, 114:124], axis=0))
                original = model(torch.from_numpy(x)).numpy().astype(np.float64)
                reference = np.array([float(row['mu']) for row in source_refs[group, seed]])
                error = float(np.max(np.abs(original - reference)))
                if error > 2e-6:
                    raise ValueError(f'Unexpected original replay error {group} {seed} {error}')
                mu = original[evaluation]
                for scenario, slots in [('ten_target_day_channels', slice(114, 124)),
                                        ('all_twenty_mining_channels', slice(114, 134))]:
                    substitute = x[evaluation].copy()
                    substitute[:, slots] = 0
                    without = model(torch.from_numpy(substitute)).numpy().astype(np.float64)
                    delta = without - mu
                    results.append(dict(group=group, seed=seed, scenario=scenario, original_mu_max_parity_error=error,
                                        source_evaluation_days=len(y), source_evaluation_cd_events=int(y.sum()),
                                        mean_abs_mu_delta=np.mean(np.abs(delta)), max_abs_mu_delta=np.max(np.abs(delta)),
                                        days_abs_mu_delta_gt_0_05=int(np.count_nonzero(np.abs(delta) > 0.05)),
                                        original_nll=poisson_nll(mu, y), substitution_nll=poisson_nll(without, y)))
    target = read_csv(TARGET_DAILY)
    unknown_days = [row['date'] for row in target if row['n_cd'] == '']
    meta = dict(h_slots=dict(prior_9_ab_cd='96:114', target_day='114:124', lagged_days='124:134'),
                slot_raw_training_std=std[18:].tolist(),
                min_first_layer_column_l2_of_target_day=float(np.min(same_day_l2)),
                hm_scalar_identity_max_abs_error=max_recurrence_error,
                hm_log1p_source_train_mean=m_mean, hm_log1p_source_train_std=m_std,
                target_catalog_unknown_cd_days=len(unknown_days), first_unknown_target_catalog_days=unknown_days[:10],
                scope='Diagnostic on 6306 evaluation only. Mean-substituted source covariates are not 1208 predictions.',
                optimizer_updates=0, target_h_hm_forward_calls=0,
                source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_data})
    with (HERE / 'source_sensitivity.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (HERE / 'audit.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Checked six original H/HM states on {len(y)} source evaluation days. Target 1208 unknown CD days: {len(unknown_days)}.')


if __name__ == '__main__':
    main()
