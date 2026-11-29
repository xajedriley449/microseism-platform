"""Low-memory, algebraically equivalent native-grid 6306 XYZ decoder."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def factorized_inputs(decoder, projected, geology, xyz):
    """Apply the 43→32 affine slices before broadcasting across the grid."""
    ref = next(p for p in projected if p is not None)
    affine = decoder.mlp[0]
    # The original autocast affine rounds its inputs and parameters to the
    # projected dtype. Sum the partial products in FP32 before the next SiLU.
    dtype = torch.float32 if ref.dtype in (torch.float16, torch.bfloat16) else ref.dtype
    with torch.autocast(device_type=ref.device.type, enabled=False):
        weight = affine.weight.to(ref).to(dtype)
        bias = affine.bias.to(ref).to(dtype)
        views = tuple(F.linear(p.movedim(1, -1).to(dtype), w) if p is not None else None
                      for p, w in zip(projected, weight[:, :24].split(8, dim=1), strict=True))
        xw, yw, zw = weight[:, 40:].T
        x = xyz[0, 0, :, 0].to(ref).to(dtype)[:, None] * xw
        y = xyz[0, :, 0, 1].to(ref).to(dtype)[:, None] * yw
        z = xyz[:, 0, 0, 2].to(ref).to(dtype)[:, None] * zw
        strata = F.linear(geology.T.to(ref).to(dtype), weight[:, 24:40])
        xy = x[None, :, :] + y[:, None, :] + bias
        xy = xy[None] if views[0] is None else xy[None] + views[0]
    return (xy, views[1], views[2], z + strata), ref.dtype


def log_mass(decoder, features, geology, xyz, log_volume, chunk=5, use_checkpoint=True):
    """Score a rectilinear grid with the original shared decoder parameters.

    xyz is the separable XYZ coordinate array from normalized_coordinates.
    Chunking only limits activation memory. The normalization covers the
    entire grid, and the returned tensor uses the original event-loss API.
    """
    if chunk < 1:
        raise ValueError("chunk must be positive")
    planes, activation_dtype = factorized_inputs(decoder, decoder.project(features), geology, xyz)
    xy, xz, yz, vertical = planes
    blocks = []
    for start in range(0, xyz.shape[0], chunk):
        stop = min(start + chunk, xyz.shape[0])
        xz_slice = None if xz is None else xz[:, start:stop, None, :, :]
        yz_slice = None if yz is None else yz[:, start:stop, :, None, :]
        vertical_slice = vertical[start:stop]

        def score_plane(xy, xz, yz, vertical):
            value = xy[:, None] + vertical[None, :, None, None]
            if xz is not None:
                value = value + xz
            if yz is not None:
                value = value + yz
            value = value.to(activation_dtype)
            value = decoder.mlp[2](decoder.mlp[1](value))
            return decoder.mlp[4](decoder.mlp[3](value)).squeeze(-1).float()

        args = (xy, xz_slice, yz_slice, vertical_slice)
        if use_checkpoint and decoder.training and torch.is_grad_enabled():
            scores = checkpoint(score_plane, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            scores = score_plane(*args)
        blocks.append(scores)

    raw = torch.cat(blocks, dim=1)
    mass = raw + log_volume[None].to(raw)
    return mass - torch.logsumexp(mass.flatten(1), 1)[:, None, None, None]
