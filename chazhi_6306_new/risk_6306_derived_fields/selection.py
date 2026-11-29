"""Finite DEV-only selection. Never selects using A/B or suppresses negative ablations."""
from pathlib import Path
import numpy as np
from .loss import FIELDS, normalizers
from .train import fit, predict
from .field_metrics import primary_scores
from .utils import setup, verified, finish, read_json, dump, table, require

ALPHAS = (0., .1, .3, 1.)


def pick(rows, field):
    relevant = [r for r in rows if r['field'] in ('base', field)]
    ordered = sorted(relevant, key=lambda r: (r[field], r['alpha']))
    positive = sorted([r for r in relevant if r['alpha'] > 0], key=lambda r: (r[field], r['alpha']))[0]
    return dict(selected_alpha=ordered[0]['alpha'], best_positive_alpha=positive['alpha'],
                selected_run=ordered[0]['run'], positive_run=positive['run'],
                primary=field, zero_won=ordered[0]['alpha'] == 0.)


def combination_candidates(rows, choices):
    """At most one prespecified magnitude+risk pair; gates use DEV only."""
    baseline = next(r for r in rows if r['field'] == 'base')
    eligible = {}
    for field, choice in choices.items():
        row = next(r for r in rows if r['run'] == choice['selected_run'])
        ratios = {k: row[k]/max(baseline[k], 1e-12) for k in FIELDS}
        if choice['selected_alpha'] > 0 and ratios[field] <= .99 and max(ratios.values()) <= 1.10:
            eligible[field] = (ratios[field], row)
    members = []
    for group in (('total_count', 'total_energy'), ('high_occupancy', 'max_grade')):
        pool = [k for k in group if k in eligible]
        if not pool: return [], 'No eligible member in both magnitude and risk families'
        members.append(min(pool, key=lambda k: (eligible[k][0], k)))
    return members, 'Both members improve their DEV primary by >=1%, with all four DEV scores <=110% of baseline'


def accept_combination(row, members, rows, choices):
    baseline = next(r for r in rows if r['field'] == 'base')
    ratio = lambda r, k: r[k]/max(baseline[k], 1e-12)
    joint = np.mean([ratio(row, k) for k in members])
    singles = [next(r for r in rows if r['run'] == choices[k]['selected_run']) for k in members]
    best_single = min(np.mean([ratio(r, k) for k in members]) for r in singles)
    return bool(joint <= .995*best_single and max(ratio(row, k) for k in FIELDS) <= 1.10)


def choose(stage, folder, settings, device, protocol_id, scope, report_only=False, combinations=True):
    folder = Path(folder)
    setup(folder, dict(protocol_id=protocol_id, scope=scope, alphas=list(ALPHAS), seed=42, settings=settings,
        train=stage.train.tolist(), validation=stage.evaluation.tolist(), combinations=combinations))
    if verified(folder): return read_json(folder/'selection.json')
    require(not report_only, 'Selection incomplete. Resume action run or train first.')
    stats = stage.train_stats(); norms = normalizers(stage, stats, scope)
    dump(folder/'train_only_normalizers.json', norms)
    rows = []; initial = []

    def candidate(name, weights, field, alpha):
        model = folder/'models'/name
        summary = fit(model, stage, stats, norms, 'coupled', 42, settings, device, protocol_id, weights=weights)
        initial.append(summary['initial_model_sha256'])
        path = folder/'predictions'/(name+'.npz')
        predict(model, stage, stage.evaluation, device, path)
        result = dict(run=name, field=field, alpha=alpha, **primary_scores(stage, path, scope))
        require(all(np.isfinite(result[k]) for k in FIELDS), 'Nonfinite DEV score')
        rows.append(result); table(folder, 'validation_candidates', rows)
        return result

    candidate('base', {}, 'base', 0.)
    for field in FIELDS:
        for alpha in ALPHAS[1:]:
            candidate(field+'_a'+str(alpha).replace('.', 'p'), {field: alpha}, field, alpha)
    choices = {k: pick(rows, k) for k in FIELDS}
    arms = {'base': {}}
    arms.update({k: {k: choices[k]['best_positive_alpha']} for k in FIELDS})
    combination = dict(enabled=combinations, fitted=False, accepted=False, members=[], reason='disabled')
    if combinations:
        members, reason = combination_candidates(rows, choices)
        combination.update(members=members, reason=reason)
        if members:
            weights = {k: choices[k]['selected_alpha'] for k in members}
            row = candidate('joint_candidate', weights, 'joint', np.nan)
            accepted = accept_combination(row, members, rows, choices)
            combination.update(fitted=True, accepted=accepted, weights=weights,
                reason='DEV two-primary normalized mean improves best member >=0.5%, all scores <=110% baseline' if accepted
                else 'Joint candidate failed the fixed DEV gate; no formal joint claim')
            if accepted: arms['joint'] = weights
    require(len(set(initial)) == 1, 'DEV paired initialization mismatch')
    policies = {k: ('base' if choices[k]['zero_won'] else k) for k in FIELDS}
    result = dict(scope=scope, candidates=list(ALPHAS), choices=choices, formal_arms=arms, selected_policy_aliases=policies,
        combination=combination, dev_fits=len(rows), initial_model_sha256=initial[0],
        positive_ablation_policy='Always refit four best NONZERO single auxiliaries on A/B, even when alpha=0 wins DEV',
        warning='Weights/combination frozen on DEV; A/B exploratory and never used to tune this run')
    dump(folder/'selection.json', result)
    finish(folder, ['protocol.json', 'selection.json', 'validation_candidates.csv', 'train_only_normalizers.json'])
    return result
