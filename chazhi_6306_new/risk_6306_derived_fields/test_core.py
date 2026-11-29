"""Numerical, leakage, selection and resume regressions. No real data required."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from .synthetic import make_stages
from .loss import FIELDS, SCOPES, log_probabilities, grade_labels, normalizers, objective, auxiliary_terms, score_arrays, spatial_mask
from ._base.loss import objective as base_objective, aggregate
from ._base.model import Network, state_digest
from .selection import pick, combination_candidates, accept_combination
from .train import fit, predict
from ._base.train import fit as old_fit
from .utils import verified, read_json, setup
from .gradients import measure, diagnostic_ids


class DerivedFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.stage = make_stages()[0]; cls.stats = cls.stage.train_stats()
        cls.norms = normalizers(cls.stage, cls.stats)
        cls.settings = dict(epochs=2, hidden=3, batch_size=8, lr=.001, weight_decay=.0001, gradient_clip=5., threads=1)

    def tensors(self):
        c, e = self.stage.targets(self.stage.train[:4])
        model = Network(self.stage, self.stats, 'coupled', 3, 42)
        x = {k: torch.from_numpy(v) for k, v in self.stage.inputs(self.stage.train[:4]).items()}
        return model, model(x), torch.from_numpy(c), torch.tensor(e, dtype=torch.float32)

    def test_probability_formula_and_extremes(self):
        r = torch.tensor([[0., 0., 0.], [1e-10, 2e-10, 3e-10], [1., 2., 3.], [1e4, 1e4, 1e4]], dtype=torch.float64, requires_grad=True)
        logp = log_probabilities(r); p = logp.exp()
        self.assertTrue(torch.isfinite(logp).all())
        np.testing.assert_allclose(p.detach().sum(1), 1., atol=3e-12)
        np.testing.assert_allclose(p.detach()[:, 3], -np.expm1(-r.detach().numpy()[:, 2]), atol=1e-12)
        (-logp.sum()).backward(); self.assertTrue(torch.isfinite(r.grad).all())

    def test_truth_labels(self):
        c = torch.tensor([[0, 0, 0], [2, 0, 0], [1, 3, 0], [9, 3, 1.]])
        self.assertEqual(grade_labels(c).tolist(), [0, 1, 2, 3])

    def test_alpha_zero_exact_loss_and_gradient(self):
        model, pred, c, e = self.tensors()
        old, _ = base_objective(pred, c, e, 'coupled', self.norms)
        new, _ = objective(pred, c, e, 'coupled', self.norms, {k: 0. for k in FIELDS})
        self.assertTrue(torch.equal(old, new))
        a = torch.autograd.grad(old, list(model.parameters()), retain_graph=True)
        b = torch.autograd.grad(new, list(model.parameters()))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b)))

    def test_each_auxiliary_has_finite_nonzero_gradient(self):
        model, pred, c, e = self.tensors()
        terms = auxiliary_terms(pred, c, e, self.norms)
        for name in FIELDS:
            g = torch.autograd.grad(terms[name], list(model.parameters()), retain_graph=True, allow_unused=True)
            nonempty = [v for v in g if v is not None]
            self.assertTrue(all(torch.isfinite(v).all() for v in nonempty), name)
            self.assertGreater(sum(float(v.abs().sum()) for v in nonempty), 0, name)

    def test_high_occupancy_ignores_low_bands(self):
        r = torch.ones((2, 3, 2, 2, 2), requires_grad=True)
        c = torch.zeros_like(r); c[0, 2, 0, 0, 0] = 1
        score = score_arrays({'count': r, 'energy': r*10000}, c, c*10000)['high_occupancy'].sum()
        g = torch.autograd.grad(score, r)[0]
        self.assertTrue(torch.all(g[:, :2] == 0)); self.assertGreater(float(g[:, 2].abs().sum()), 0)

    def test_sum_before_probability_not_sum_of_probabilities(self):
        r = torch.ones((1, 3, 1, 1, 2), dtype=torch.float64)
        pooled = log_probabilities(aggregate(r, 'day')).exp()[:, 3].item()
        self.assertAlmostEqual(pooled, 1-np.exp(-2))
        self.assertNotAlmostEqual(pooled, log_probabilities(r).exp()[:, 3].sum().item())

    def test_masks_and_aggregation_preserve_mass(self):
        x = torch.arange(3*3*4, dtype=torch.float64).reshape(1, 1, 3, 3, 4)
        for scope, scale in SCOPES.items():
            self.assertAlmostEqual(float(aggregate(x, scale).sum()), float(x.sum()))
            self.assertGreater(int(spatial_mask(self.stage.volume, scale).sum()), 0)
        self.assertFalse(bool(spatial_mask(self.stage.volume, 1)[0, 0, 0]))

    def test_train_only_normalizers(self):
        stage = copy.deepcopy(self.stage)
        mask = stage.events.day_index.isin(stage.evaluation)
        stage.events.loc[mask, 'energy_J'] *= 1000
        stage.events.loc[mask, 'band'] = 2
        self.assertEqual(normalizers(stage, stage.train_stats()), self.norms)

    def test_own_reference_scores_normalize_to_one(self):
        prior = torch.tensor(self.stage.volume/self.stage.volume.sum())[None, None]
        c, e = self.stage.targets(self.stage.train)
        pred = {k: torch.tensor(self.stats[v])[None, :, None, None, None]*prior
                for k, v in [('count', 'mean_daily_count'), ('energy', 'mean_daily_energy_J')]}
        pred = {k: v.expand(len(c), -1, -1, -1, -1) for k, v in pred.items()}
        terms = auxiliary_terms(pred, torch.tensor(c), torch.tensor(e), self.norms)
        np.testing.assert_allclose([float(v) for v in terms.values()], 1., rtol=1e-6)

    def test_all_zero_truth_finite_and_masked_outside(self):
        model, pred, c, e = self.tensors()
        zeros = torch.zeros_like(c); energy = torch.zeros_like(e)
        terms = auxiliary_terms(pred, zeros, energy, self.norms)
        self.assertTrue(all(torch.isfinite(v) for v in terms.values()))
        changed = {k: v.clone() for k, v in pred.items()}
        for value in changed.values(): value[:, :, 0, 0, 0] = 1e8
        altered = auxiliary_terms(changed, zeros, energy, self.norms)
        self.assertTrue(all(torch.equal(terms[k], altered[k]) for k in FIELDS))

    def test_zero_can_win_but_positive_is_retained(self):
        rows = [dict(run='base', field='base', alpha=0., **dict.fromkeys(FIELDS, 1.))]
        for a in (.1, .3, 1.): rows.append(dict(run=str(a), field='total_count', alpha=a, **dict.fromkeys(FIELDS, 1.+a)))
        choice = pick(rows, 'total_count')
        self.assertTrue(choice['zero_won']); self.assertEqual(choice['best_positive_alpha'], .1)

    def test_combination_gate_and_no_test_inputs(self):
        rows = [dict(run='base', field='base', alpha=0., **dict.fromkeys(FIELDS, 1.))]
        for k in FIELDS:
            r = dict(run=k, field=k, alpha=.1, **dict.fromkeys(FIELDS, 1.)); r[k] = .8; rows.append(r)
        choices = {k: pick(rows, k) for k in FIELDS}
        members, _ = combination_candidates(rows, choices); self.assertEqual(len(members), 2)
        row = dict.fromkeys(FIELDS, .7); self.assertTrue(accept_combination(row, members, rows, choices))
        row[FIELDS[0]] = 2.; self.assertFalse(accept_combination(row, members, rows, choices))
        for k in choices: choices[k]['selected_alpha'] = 0
        self.assertEqual(combination_candidates(rows, choices)[0], [])

    def test_gradient_diagnostics_do_not_change_state(self):
        model, _, _, _ = self.tensors(); before = state_digest(model); rng = torch.get_rng_state().clone()
        rows = measure(model, self.stage, self.norms, torch.device('cpu'), 0, {'total_energy': .1})
        self.assertEqual(before, state_digest(model)); self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(set(diagnostic_ids(self.stage)).issubset(set(self.stage.train)))
        self.assertEqual(len(rows), 63); self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_training_matches_original_and_epoch_resume(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            kwargs = (self.stage, self.stats, self.norms, 'coupled', 42, self.settings, 'cpu', 'test')
            old_fit(root/'old', *kwargs)
            fit(root/'new', *kwargs, diagnostics=True)
            a = torch.load(root/'old'/'model.pth', weights_only=True)['model']
            b = torch.load(root/'new'/'model.pth', weights_only=True)['model']
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            weights = {'high_occupancy': .3}
            fit(root/'continuous', *kwargs, weights=weights)
            fit(root/'resumed', *kwargs, weights=weights, stop_after=1)
            self.assertFalse(verified(root/'resumed'))
            fit(root/'resumed', *kwargs, weights=weights)
            a = torch.load(root/'continuous'/'model.pth', weights_only=True)['model']
            b = torch.load(root/'resumed'/'model.pth', weights_only=True)['model']
            self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
            path = root/'pred.npz'; predict(root/'resumed', self.stage, self.stage.evaluation, 'cpu', path)
            initial = path.stat().st_mtime_ns
            predict(root/'resumed', self.stage, self.stage.evaluation, 'cpu', path)
            self.assertEqual(path.stat().st_mtime_ns, initial)
            with self.assertRaises(ValueError): fit(root/'resumed', *kwargs, weights={'max_grade': .1})

    def test_protocol_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            setup(folder, {'x': 1})
            with self.assertRaises(ValueError): setup(folder, {'x': 2})

    def test_exported_fields_and_density_units(self):
        from .export_fields import derive
        c, e = self.stage.targets(self.stage.evaluation[:2])
        for scope in SCOPES:
            r = derive(c, e, self.stage.volume, scope)
            np.testing.assert_allclose(r['Q_total_J'].sum(), e.sum())
            np.testing.assert_allclose(r['lambda_total'].sum(), c.sum())
            active = r['active']
            np.testing.assert_allclose(r['P_max_grade'][:, :, active].sum(1), 1., atol=3e-12)
            np.testing.assert_allclose(r['p_high'][:, active], -np.expm1(-r['lambda_bands'][:, 2, active]), atol=1e-12)
            np.testing.assert_allclose((r['energy_density_J_per_m3'][:, active]*r['volume_m3'][active]).sum(), e.sum())
            self.assertTrue(np.isnan(r['p_high'][:, ~active]).all())

    def test_paired_intervals_average_seeds_and_stratify(self):
        import pandas as pd
        from .intervals import paired_intervals
        rows = []
        for period, days, delta in [('A', 3, 1.), ('B', 5, -2.)]:
            for day in range(days):
                for seed in [42, 43, 44]:
                    for arm in ['base', 'aux']:
                        rows.append(dict(period=period, scope='voxel', date=f'{period}{day}', seed=seed, arm=arm,
                            error=10.+seed+(delta if arm=='aux' else 0), events=0.))
        result = paired_intervals(pd.DataFrame(rows), ['scope'], [('score','error',None,'lower'), ('no_events','error','events','lower')], ['base','aux'], 25)
        ab = result[(result.period=='AB') & (result.metric=='score')]
        np.testing.assert_allclose(ab.difference_left_minus_right, -7./8.)
        np.testing.assert_allclose(ab.lower, -7./8.); np.testing.assert_allclose(ab.upper, -7./8.)
        empty = result[result.metric=='no_events']
        self.assertTrue((empty.valid_draws==0).all()); self.assertTrue(empty.difference_left_minus_right.isna().all())

    def test_conditional_joint_selection_integration(self):
        from unittest.mock import patch
        from .selection import choose
        def controlled_scores(stage, path, scope):
            name = Path(path).stem
            result = dict.fromkeys(FIELDS, 1.)
            if name == 'joint_candidate': return dict.fromkeys(FIELDS, .7)
            for field in FIELDS:
                if name.startswith(field+'_'): result[field] = .8 if field in ('total_energy','high_occupancy') else .9
            return result
        with tempfile.TemporaryDirectory() as folder:
            with patch('risk_6306_derived_fields.selection.primary_scores', side_effect=controlled_scores):
                result = choose(self.stage, folder, dict(self.settings, epochs=1), 'cpu', 'controlled_test', 'voxel')
            self.assertTrue(result['combination']['accepted']); self.assertEqual(result['dev_fits'], 14)
            self.assertEqual(result['formal_arms']['joint'], {'total_energy': .1, 'high_occupancy': .1})
            cached = choose(self.stage, folder, dict(self.settings, epochs=1), 'cpu', 'controlled_test', 'voxel', report_only=True)
            self.assertEqual(result, cached)


if __name__ == '__main__': unittest.main()
