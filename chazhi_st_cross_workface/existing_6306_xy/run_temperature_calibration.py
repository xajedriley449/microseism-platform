"""Fit a single temperature to frozen N spatial mass from the first 14 March days."""
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torch

from run_frozen_xy import (
    HERE, NORM, SEEDS, SOURCE_RUN, TARGET, XYModel, digest, event_scores, forward,
    load_spatial_pilot, read_csv, summaries, target_frame, write_csv,
)
from run_local_n import paired_comparisons

OUT = HERE / 'temperature_calibration'
CALIBRATION_DAYS = 14
INVERSE_TEMPERATURE_BOUNDS = (0.25, 4.0)
ARM = '6306_N_frozen_temperature_calibrated'


def frozen_masses(pilot, days, models, mean, std):
    shape = pilot.view_shapes['XY']
    needed = {day for target in days for day in target.history_days}
    frames = {day: target_frame(pilot.catalog_days[day], shape, mean, std) for day in needed}
    for start in range(0, len(days), 4):
        selected = days[start:start + 4]
        windows = np.stack([np.stack([frames[day] for day in record.history_days]) for record in selected])
        ensemble = np.mean([forward(model, windows) for model in models], axis=0, dtype=np.float64)
        yield from zip(selected, ensemble, strict=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the frozen source inference path')
    pilot = load_spatial_pilot(TARGET)
    fit_days = tuple(pilot.splits['validation'][:CALIBRATION_DAYS])
    evaluation_days = tuple(pilot.splits['evaluation'])
    if len(fit_days) != CALIBRATION_DAYS or fit_days[-1] >= evaluation_days[0]:
        raise ValueError('Calibration days must precede all evaluation days')
    models = []
    hashes = {}
    checked = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    for seed in SEEDS:
        path = SOURCE_RUN / f'checkpoints/N_seed{seed}_best.pt'
        hashes[str(path)] = digest(path)
        if hashes[str(path)] != checked['files_sha256'][str(path)]:
            raise ValueError(f'Frozen checkpoint changed after replay: {path}')
        model = XYModel(False).cuda()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'], strict=True)
        models.append(model.requires_grad_(False).eval())
    if digest(NORM) != checked['files_sha256'][str(NORM)]:
        raise ValueError('Frozen normalization changed after replay')
    mean = np.asarray(checked['input_norm_mean'], dtype=np.float32)
    std = np.asarray(checked['input_norm_std'], dtype=np.float32)
    cohort = [pilot.days[day] for day in fit_days if pilot.days[day].n_cd]
    fit = []
    for day, mass in frozen_masses(pilot, cohort, models, mean, std):
        log_mass = np.log(mass)
        truth_sum = log_mass[tuple(day.cd_zyx[:, 1:].T)].sum()
        fit.append((log_mass.ravel(), day.n_cd, truth_sum))
    n_fit_events = sum(n for _, n, _ in fit)
    if not n_fit_events:
        raise ValueError('No spatial event for calibration')

    def objective(beta):
        return sum(n * logsumexp(beta * field) - beta * observed for field, n, observed in fit) / n_fit_events

    fitted = minimize_scalar(objective, method='bounded', bounds=INVERSE_TEMPERATURE_BOUNDS,
                             options={'xatol': 1e-8})
    if not fitted.success or not np.isfinite(fitted.fun) or fitted.fun > objective(1.0) + 1e-8:
        raise ValueError('Temperature minimization failed')
    beta = float(fitted.x)
    origin_yx = [pilot.edges[axis][0] for axis in ('Y', 'X')]
    raw_scores, calibrated = [], []
    evaluation = [pilot.days[day] for day in evaluation_days if pilot.days[day].n_cd]
    for day, original in frozen_masses(pilot, evaluation, models, mean, std):
        scaled = beta * np.log(original)
        updated = np.exp(scaled - logsumexp(scaled))
        raw_scores.extend(event_scores(original, day, '6306_N_frozen_ensemble', 'ensemble', origin_yx))
        calibrated.extend(event_scores(updated, day, ARM, 'ensemble', origin_yx))
    rank_fields = ('hit_5', 'hit_10', 'distance_5_m', 'distance_10_m')
    unchanged = all(all(raw[key] == new[key] for key in rank_fields)
                    for raw, new in zip(raw_scores, calibrated, strict=True))
    if not unchanged:
        raise ValueError('Temperature altered rank-based evaluation metrics')

    frozen_path = HERE / 'event_metrics.csv'
    local_path = HERE / 'local_retrain/event_metrics.csv'
    original = [row for row in read_csv(frozen_path)
                if row['arm'] == '6306_N_frozen_ensemble' and row['split'] == 'evaluation']
    verified = {(row['date'], row['event_id']): row for row in original}
    max_difference = 0.0
    for row in raw_scores:
        previous = verified[row['date'], row['event_id']]
        max_difference = max(max_difference, abs(float(previous['density_nll']) - row['density_nll']))
        for key in rank_fields:
            if (str(row[key]) if key.startswith('hit') else float(row[key])) != (
                    previous[key] if key.startswith('hit') else float(previous[key])):
                raise ValueError('Raw frozen rank metrics changed after replay')
    if max_difference > 1e-5 or len(verified) != len(raw_scores):
        raise ValueError('Raw frozen density metrics changed after replay')
    paired = paired_comparisons(
        original + calibrated + read_csv(local_path),
        [('mass_ensembles', ARM, '6306_N_frozen_ensemble', ('ensemble',), 'calibrated_minus_frozen'),
         ('mass_ensembles', ARM, '1208_N_retrained_ensemble', ('ensemble',), 'calibrated_minus_local')],
        ('evaluation',),
    )
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / 'event_metrics.csv', calibrated)
    write_csv(OUT / 'summary.csv', summaries(calibrated))
    write_csv(OUT / 'paired_deltas.csv', paired)
    protocol = dict(temperature=1.0 / beta, inverse_temperature=beta,
                    inverse_temperature_bounds=list(INVERSE_TEMPERATURE_BOUNDS),
                    fit_days=list(fit_days), fit_events=n_fit_events, fit_positive_days=len(cohort),
                    fit_mass_nll_frozen=objective(1.0), fit_mass_nll_calibrated=float(fitted.fun),
                    evaluation_days=len(evaluation_days), evaluation_positive_days=len(evaluation),
                    evaluation_events=len(calibrated), model_weight_updates=0, parameters_fit=1,
                    normalized_method='single monotone temperature applied to log of the frozen probability ensemble',
                    rank_metrics_unchanged=unchanged, original_frozen_replay_density_nll_max_diff=max_difference,
                    model_sha256=hashes, frozen_results_sha256=digest(frozen_path), local_results_sha256=digest(local_path))
    (OUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Fit T={1.0 / beta:.6f} on {len(fit_days)} dates and {n_fit_events} C+D events. '
          f'Evaluated {len(calibrated)} events with unchanged ranked area coverage.')


if __name__ == '__main__':
    main()
