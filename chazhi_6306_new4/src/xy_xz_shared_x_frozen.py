"""Frozen XY/XZ probability recomposition with an explicitly shared X marginal."""
from __future__ import annotations

import numpy as np


def normalize_mass(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return an FP64 normalized copy and the original per-field mass."""
    value = np.asarray(field, dtype=np.float64)
    if not np.isfinite(value).all() or np.any(value < 0):
        raise ValueError("probability field must be finite and nonnegative")
    total = value.sum(axis=(-2, -1), keepdims=True, dtype=np.float64)
    if np.any(total <= 0):
        raise ValueError("probability field has zero total mass")
    return value / total, total[..., 0, 0]


def _conditionals(field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    marginal = field.sum(axis=-2, dtype=np.float64)
    zero = marginal <= 0
    conditional = np.zeros_like(field, dtype=np.float64)
    np.divide(field, marginal[..., None, :], out=conditional,
              where=~zero[..., None, :])
    return marginal, conditional, zero


def geometric_pool(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fixed equal-weight geometric pool, without epsilon or clipping."""
    if a.shape != b.shape:
        raise ValueError("common-X grids do not match")
    support = (a > 0) & (b > 0)
    if np.any(~support.any(axis=-1)):
        raise ValueError("geometric-pool common support is empty")
    logw = np.full_like(a, -np.inf, dtype=np.float64)
    logw[support] = 0.5 * (np.log(a[support]) + np.log(b[support]))
    shift = np.max(logw, axis=-1, keepdims=True)
    weight = np.exp(logw - shift)
    return weight / weight.sum(axis=-1, keepdims=True)


def recompose(p_xy: np.ndarray, p_xz: np.ndarray,
              b_xy: np.ndarray, b_xz: np.ndarray) -> tuple[dict, dict]:
    """Build P/B/G/CX/CZ/BP fields and detailed numerical diagnostics."""
    pxy, pxy_mass = normalize_mass(p_xy)
    pxz, pxz_mass = normalize_mass(p_xz)
    bxy, bxy_mass = normalize_mass(b_xy)
    bxz, bxz_mass = normalize_mass(b_xz)
    if pxy.shape[-1] != pxz.shape[-1]:
        raise ValueError("XY/XZ common-X grids do not match")
    a, cy, zero_a = _conditionals(pxy)
    b, cz, zero_b = _conditionals(pxz)
    ab, _, _ = _conditionals(bxy)
    bb, _, _ = _conditionals(bxz)
    q = geometric_pool(a, b)

    def pair(x):
        qxy, qxz = x
        return {"XY": qxy, "XZ": qxz}

    fields = {
        "P": pair((pxy, pxz)),
        "B": pair((bxy, bxz)),
        "G": pair((cy * q[..., None, :], cz * q[..., None, :])),
        "CX": pair((cy * a[..., None, :], cz * a[..., None, :])),
        "CZ": pair((cy * b[..., None, :], cz * b[..., None, :])),
        "BP": pair((cy * ab[..., None, :], cz * bb[..., None, :])),
    }
    checks = {
        "input_mass_max_abs_error": float(max(
            np.max(np.abs(pxy_mass-1)), np.max(np.abs(pxz_mass-1)),
            np.max(np.abs(bxy_mass-1)), np.max(np.abs(bxz_mass-1)))),
        "zero_p_xy_x_columns": int(zero_a.sum()),
        "zero_p_xz_x_columns": int(zero_b.sum()),
        "zero_columns_affect_conditions": bool(zero_a.any() or zero_b.any()),
        "conditional_sum_max_abs_error": float(max(
            np.max(np.abs(cy.sum(-2)[~zero_a]-1)) if np.any(~zero_a) else 0,
            np.max(np.abs(cz.sum(-2)[~zero_b]-1)) if np.any(~zero_b) else 0)),
        "recomposed_mass_max_abs_error": float(max(
            np.max(np.abs(v[w].sum((-2, -1))-1))
            for v in fields.values() for w in ("XY", "XZ"))),
        "cx_xy_identity_max_abs": float(np.max(np.abs(fields["CX"]["XY"]-pxy))),
        "cz_xz_identity_max_abs": float(np.max(np.abs(fields["CZ"]["XZ"]-pxz))),
        "g_shared_x_max_abs": float(np.max(np.abs(
            fields["G"]["XY"].sum(-2)-fields["G"]["XZ"].sum(-2)))),
    }
    return fields, checks


def nll_components(field: np.ndarray, secondary_index: int, x_index: int,
                   dx: float, dsecondary: float) -> tuple[float, float, float]:
    px = field.sum(axis=0, dtype=np.float64)
    xmass = float(px[x_index]); cell = float(field[secondary_index, x_index])
    if xmass <= 0 or cell <= 0:
        return float("inf"), float("inf"), float("inf")
    nx = -np.log(xmass / dx)
    nc = -np.log((cell / xmass) / dsecondary)
    return float(nx), float(nc), float(nx + nc)


def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    m = (a+b)/2
    value = np.zeros_like(m, dtype=np.float64)
    for p in (a, b):
        keep = p > 0
        value[keep] += 0.5*p[keep]*np.log(p[keep]/m[keep])
    return float(value.sum())


def w1_grid(a: np.ndarray, b: np.ndarray, widths: np.ndarray) -> float:
    return float(np.sum(np.abs(np.cumsum(a-b))*np.asarray(widths)))