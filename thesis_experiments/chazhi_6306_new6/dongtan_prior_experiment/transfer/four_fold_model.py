"""Conditional engineering location model fitted exclusively on supplied donor faces."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


RIDGE_L2 = 0.15
COEFFICIENT_BOUND = 2.0
STANDARDIZED_FEATURE_BOUND = 6.0
MIN_FEATURE_VARIATION = 1e-8
MAX_PROJECTED_GRADIENT = 2e-5


def _geometry(face):
    features = np.asarray(face["features"], dtype=float)
    log_base = np.asarray(face["log_base"], dtype=float)
    face_id = str(face["face_id"])
    if features.ndim != 2 or not all(features.shape):
        raise ValueError(f"Face {face_id} needs a nonempty two-dimensional feature matrix.")
    if log_base.shape != (len(features),):
        raise ValueError(f"Face {face_id} needs one baseline log mass per feature row.")
    if not np.isfinite(features).all():
        raise ValueError(f"Face {face_id} has nonfinite engineering features.")
    if np.isnan(log_base).any() or np.isposinf(log_base).any() or not np.isfinite(log_base).any():
        raise ValueError(f"Face {face_id} lacks a valid baseline probability field.")
    normalizer = float(logsumexp(log_base))
    if not np.isclose(normalizer, 0.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"Face {face_id} baseline is not normalized (log sum {normalizer}).")
    return face_id, features, log_base - normalizer


def _training_data(face):
    face_id, features, log_base = _geometry(face)
    indices = np.asarray(face["event_indices"])
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or not len(indices):
        raise ValueError(f"Donor {face_id} needs a nonempty one-dimensional integer event index.")
    if indices.min() < 0 or indices.max() >= len(features):
        raise ValueError(f"Donor {face_id} has an event cell outside its grid.")
    if not np.isfinite(log_base[indices]).all():
        raise ValueError(f"Donor {face_id} has an event cell outside its baseline support.")
    return face_id, features, log_base, indices


def _donor_scaling(donors):
    # Weight each donor equally and use its geometric cell area/mass within that donor.
    weights = [np.exp(log_base) for _, _, log_base, _ in donors]
    center = np.mean(
        [mass @ features for (_, features, _, _), mass in zip(donors, weights, strict=True)],
        axis=0,
    )
    variance = np.mean(
        [
            mass @ np.square(features - center)
            for (_, features, _, _), mass in zip(donors, weights, strict=True)
        ],
        axis=0,
    )
    if not np.isfinite(center).all() or not np.isfinite(variance).all():
        raise ValueError("Donor feature scaling contains nonfinite moments.")
    scale = np.sqrt(variance)
    scale[scale < MIN_FEATURE_VARIATION] = 1.0
    return center, scale


def _scaled(features, center, scale, limit):
    return np.clip((features - center) / scale, -limit, limit)


def _objective(coefficients, prepared_donors, ridge):
    """Mean normalized location NLL across faces and its exact gradient."""
    gradient = np.zeros_like(coefficients)
    loss = 0.0
    for features, log_base, mean_event_feature, mean_event_log_base in prepared_donors:
        logits = log_base + features @ coefficients
        log_total = logsumexp(logits)
        probability = np.exp(logits - log_total)
        loss += log_total - mean_event_log_base - mean_event_feature @ coefficients
        gradient += probability @ features - mean_event_feature
    loss = loss / len(prepared_donors) + 0.5 * ridge * (coefficients @ coefficients)
    gradient = gradient / len(prepared_donors) + ridge * coefficients
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite conditional likelihood or analytic gradient.")
    return float(loss), gradient


def fit_engineering(faces: list, kind: str) -> dict:
    """Fit a face-balanced conditional multinomial position model or a fixed baseline.

    The count of events on each donor is conditioned on. Repeated event cells are valid
    observations. All scaling, coefficient estimation and convergence checks use only
    the supplied donors. Ridge and coefficient limits are fixed for every fold.
    """
    if kind not in {"ridge_loglinear", "baseline"}:
        raise ValueError(f"Unknown engineering model kind: {kind!r}")
    if not faces:
        raise ValueError("At least one donor face is required.")
    donors = [_training_data(face) for face in faces]
    if len({face_id for face_id, _, _, _ in donors}) != len(donors):
        raise ValueError("Donor face identifiers must be unique.")
    if len({features.shape[1] for _, features, _, _ in donors}) != 1:
        raise ValueError("All donors must use the same engineering feature columns.")
    center, scale = _donor_scaling(donors)
    zero = np.zeros_like(center)
    prepared = []
    for _, features, log_base, indices in donors:
        design = _scaled(features, center, scale, STANDARDIZED_FEATURE_BOUND)
        prepared.append((design, log_base, design[indices].mean(axis=0), log_base[indices].mean()))
    start_loss, _ = _objective(zero, prepared, RIDGE_L2)
    coefficients = zero
    optimizer = None
    if kind == "ridge_loglinear":
        result = minimize(
            _objective,
            zero,
            args=(prepared, RIDGE_L2),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-COEFFICIENT_BOUND, COEFFICIENT_BOUND)] * len(zero),
            options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-8},
        )
        coefficients = result.x
        penalized_loss, gradient = _objective(coefficients, prepared, RIDGE_L2)
        projected = coefficients - np.clip(
            coefficients - gradient, -COEFFICIENT_BOUND, COEFFICIENT_BOUND
        )
        projected_norm = float(np.linalg.norm(projected, ord=np.inf))
        if (
            not result.success
            or projected_norm > MAX_PROJECTED_GRADIENT
            or penalized_loss > start_loss + 1e-10
        ):
            raise RuntimeError(
                f"Engineering optimization failed ({result.message}); "
                f"maximum projected gradient {projected_norm:.6g}."
            )
        optimizer = {
            "method": "L-BFGS-B with analytic gradient",
            "iterations": int(result.nit),
            "status": int(result.status),
            "projected_gradient_max_abs": projected_norm,
            "max_allowed_projected_gradient": MAX_PROJECTED_GRADIENT,
        }
    end_loss, _ = _objective(coefficients, prepared, 0.0)
    return {
        "kind": kind,
        "donors": [
            {"face_id": face_id, "events": len(indices), "cells": len(features)}
            for face_id, features, _, indices in donors
        ],
        "face_weighting": "Equal face weights, then equal events within each face.",
        "feature_scaling": "Donor grid baseline mass within a face, then equal donor face weights.",
        "feature_center": center.tolist(),
        "feature_scale": scale.tolist(),
        "standardized_feature_bound": STANDARDIZED_FEATURE_BOUND,
        "ridge_l2": RIDGE_L2 if optimizer else 0.0,
        "coefficient_bound": COEFFICIENT_BOUND,
        "coefficients": coefficients.tolist(),
        "donor_baseline_nll": start_loss,
        "donor_model_nll": end_loss,
        "optimizer": optimizer,
    }


def predict_engineering_log_mass(face, fit) -> np.ndarray:
    """Return log geometry-conditioned mass with no access to the receiver's event labels."""
    face_id, features, log_base = _geometry(face)
    coefficients = np.asarray(fit["coefficients"], dtype=float)
    center = np.asarray(fit["feature_center"], dtype=float)
    scale = np.asarray(fit["feature_scale"], dtype=float)
    if any(values.shape != (features.shape[1],) for values in (coefficients, center, scale)):
        raise ValueError(f"Face {face_id} has a feature dimension inconsistent with this fit.")
    if not np.isfinite(coefficients).all() or not np.isfinite(center).all():
        raise ValueError("The fitted model has nonfinite coefficients or feature centers.")
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("The fitted model has invalid feature scales.")
    logits = log_base + _scaled(features, center, scale, fit["standardized_feature_bound"]) @ coefficients
    return logits - logsumexp(logits)


def predict_engineering(face, fit) -> np.ndarray:
    """Return normalized cell masses given an event within the receiving domain."""
    return np.exp(predict_engineering_log_mass(face, fit))
