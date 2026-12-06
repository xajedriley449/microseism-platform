"""Encode distance and conditional coal-relative elevation as additive features."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


DISTANCE_CUTS = (25.0, 75.0, 150.0)
COAL_CUTS = (-150.0, -50.0, -15.0, 15.0, 50.0, 150.0)
PENALTIES = (None, 1.0, 0.1, 0.01)


def centers(edges):
    return (edges[:-1] + edges[1:]) / 2


def distances_to_segments(query_xy, endpoints):
    """Exact nearest point-to-finite-segment distance in the local XY plane."""
    query_xy = np.asarray(query_xy, dtype=float).reshape(-1, 2)
    endpoints = np.asarray(endpoints, dtype=float).reshape(-1, 2, 2)
    best = np.full(len(query_xy), np.inf)
    for begin in range(0, len(endpoints), 32):
        segment = endpoints[begin:begin + 32]
        start = segment[:, 0]
        delta = segment[:, 1] - start
        length2 = np.maximum(np.einsum('ij,ij->i', delta, delta), 1e-20)
        relative = query_xy[:, None, :] - start[None, :, :]
        t = np.clip(np.einsum('nsi,si->ns', relative, delta) / length2, 0, 1)
        relative -= t[:, :, None] * delta
        best = np.minimum(best, np.min(np.einsum('nsi,nsi->ns', relative, relative), axis=1))
    return np.sqrt(best)


@dataclass
class StaticGroups:
    group_ids: np.ndarray
    design: np.ndarray
    names: list[str]

    @classmethod
    def build(cls, axes_xyz, line_distances, coal_roof_yx=None, depth_reference=None):
        xe, ye, ze = axes_xyz
        shape = (len(ze) - 1, len(ye) - 1, len(xe) - 1)
        code = np.zeros(shape, dtype=np.int32)
        specifications = []
        radix = 1
        for kind, distances in sorted(line_distances.items()):
            bins = np.digitize(distances, DISTANCE_CUTS)
            code += radix * bins[None, :, :]
            names = [f'{kind}_lt25m', f'{kind}_25to75m', f'{kind}_75to150m']
            specifications.append((radix, 4, names))
            radix *= 4
        if coal_roof_yx is not None:
            delta = centers(ze)[:, None, None] - coal_roof_yx[None, :, :]
            bins = np.where(np.isfinite(delta), np.digitize(delta, COAL_CUTS), 7)
            code += radix * bins
            names = [f'coal_relative_bin_{i}' for i in range(7)]
            specifications.append((radix, 8, names))
            radix *= 8
        if depth_reference is not None:
            bins = np.digitize(centers(ze) - depth_reference, COAL_CUTS)
            code += radix * bins[:, None, None]
            names = [f'catalog_depth_bin_{i}' for i in range(7)]
            specifications.append((radix, 7, names))
        unique, inverse = np.unique(code.ravel(), return_inverse=True)
        columns, names = [], []
        for multiplier, size, labels in specifications:
            bins = unique // multiplier % size
            columns.extend(bins == i for i in range(len(labels)))
            names.extend(labels)
        matrix = np.column_stack(columns).astype(float) if columns else np.empty((len(unique), 0))
        return cls(inverse, matrix, names)

    def record(self, mass, target_indices):
        return (np.bincount(self.group_ids, weights=mass.ravel(), minlength=len(self.design)),
                self.group_ids.reshape(mass.shape)[target_indices], mass[target_indices])

    def tilt(self, mass, coefficients):
        if not np.any(coefficients):
            return mass
        weights = np.exp(self.design @ coefficients)
        corrected = mass * weights[self.group_ids].reshape(mass.shape)
        return corrected / corrected.sum()

    def fit(self, records, penalty):
        zero = np.zeros(len(self.names))
        if penalty is None or not len(zero):
            return zero
        day_mass = np.stack([record[0] for record in records])
        counts = np.array([len(record[1]) for record in records])
        actual_features = self.design[np.concatenate([record[1] for record in records])].mean(axis=0)
        with np.errstate(divide='ignore'):
            log_mass = np.log(day_mass)

        def objective(beta):
            logits = log_mass + self.design @ beta
            normalizers = logsumexp(logits, axis=1)
            expected = (counts @ np.exp(logits - normalizers[:, None])) @ self.design / counts.sum()
            loss = counts @ normalizers / counts.sum() - actual_features @ beta
            return loss + penalty / 2 * (beta @ beta), expected - actual_features + penalty * beta

        result = minimize(objective, zero, jac=True, method='L-BFGS-B', options={'gtol': 1e-9})
        if not result.success:
            raise RuntimeError(f'Static fit did not converge: {result.message}')
        return result.x

    def select(self, train, validation):
        results = []
        fits = []
        for penalty in PENALTIES:
            coefficients = self.fit(train, penalty)
            log_weights = self.design @ coefficients
            weights = np.exp(log_weights)
            delta = np.concatenate([
                np.log(day_mass @ weights) - log_weights[hit_groups]
                for day_mass, hit_groups, _ in validation
            ])
            fits.append(coefficients)
            results.append({'l2': penalty, 'validation_mean_nll_delta_from_kde': float(delta.mean()),
                            'coefficients': dict(zip(self.names, coefficients.tolist(), strict=True))})
        best = min(range(len(results)), key=lambda i: round(results[i]['validation_mean_nll_delta_from_kde'], 10))
        return fits[best], fits[PENALTIES.index(0.1)], results[best]['l2'], results
