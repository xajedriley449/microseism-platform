"""Unchanged count/energy objective plus unweighted DAILY maximum-grade NLL."""
import torch
from ._base.loss import objective as base_objective


def daily_log_probabilities(count):
    # Sum expected counts over XYZ BEFORE the nonlinear probability transform.
    # float64 and expm1 avoid cancellation at small rates; clamping prevents
    # log(0) gradients in absent classes, without a softmax or a new output head.
    rates = count.to(torch.float64).sum((2, 3, 4)).clamp_min(1e-12)
    x, y, z = rates.unbind(1)
    occupied = torch.log(-torch.expm1(-rates))
    return torch.stack((-x-y-z, -y-z+occupied[:, 0],
                        -z+occupied[:, 1], occupied[:, 2]), 1)


def daily_labels(count):
    present = count.sum((2, 3, 4)) > 0
    return (present * torch.arange(1, 4, device=count.device)).amax(1).long()


def grade_nll(pred_count, observed_count):
    logp = daily_log_probabilities(pred_count)
    return -logp.gather(1, daily_labels(observed_count)[:, None]).mean()


def objective(pred, count, energy, arm, norms, alpha=0.0):
    if arm != 'coupled' or alpha < 0:
        raise ValueError('This ablation requires coupled architecture and nonnegative alpha')
    base, parts = base_objective(pred, count, energy, arm, norms)
    grade = grade_nll(pred['count'], count)
    # Do not even add 0*grade: alpha=0 keeps the original arithmetic/gradient.
    value = base if alpha == 0 else base + alpha * grade
    return value, dict(parts, grade_NLL=grade, weighted_grade_NLL=alpha*grade)
