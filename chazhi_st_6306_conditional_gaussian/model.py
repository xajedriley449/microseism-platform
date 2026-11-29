"""Front-relative Gaussian fields with bounded engineering-conditioned corrections."""

from __future__ import annotations

from functools import cached_property
import math

import numpy as np
import torch
from torch import nn


FLOOR_FRACTION = 0.05


class Geometry:
    def __init__(self, edges, layer_features, device, stride=(1, 1, 1)):
        sizes = [len(axis) - 1 for axis in edges]
        starts = [np.arange(0, n, step) for n, step in zip(sizes, stride, strict=True)]
        retained_edges = [axis[np.r_[start, n]] for axis, start, n in zip(edges, starts, sizes, strict=True)]
        self.edges = tuple(torch.as_tensor(axis, dtype=torch.float32, device=device) for axis in retained_edges)
        self.centers = tuple((axis[1:] + axis[:-1]) / 2 for axis in self.edges)
        self.uniform_axes = tuple(axis.diff() / (axis[-1] - axis[0]) for axis in self.edges)
        self.shape = tuple(len(center) for center in self.centers)
        z_choice = (starts[2] + (np.r_[starts[2][1:], sizes[2]] - starts[2] - 1) // 2)
        self.geology = torch.as_tensor(layer_features[z_choice], dtype=torch.float32, device=device)

    @cached_property
    def cells(self):
        return torch.cartesian_prod(*(torch.arange(size, device=self.geology.device) for size in self.shape))


def axis_mass(edges, mean, scale):
    standardized = (edges.unsqueeze(0) - mean[:, None]) / (math.sqrt(2) * scale[:, None])
    lower, upper = standardized[:, :-1], standardized[:, 1:]
    probability = torch.where(lower > 0, torch.erfc(lower) - torch.erfc(upper),
                              torch.erfc(-upper) - torch.erfc(-lower)).clamp_min(0)
    return probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-15)


def event_product(axes, cells):
    return (axes[0].gather(1, cells[..., 0]) * axes[1].gather(1, cells[..., 1]) *
            axes[2].gather(1, cells[..., 2]))


def uniform_product(geometry, cells):
    return (geometry.uniform_axes[0][cells[..., 0]] * geometry.uniform_axes[1][cells[..., 1]] *
            geometry.uniform_axes[2][cells[..., 2]])


class ResidualGrid:
    """Bilinear XY multipliers with an independent value on each original Z slice."""

    def __init__(self, fine, knots):
        if not torch.equal(fine.centers[2], knots.centers[2]):
            raise ValueError("The residual must use every original vertical layer")
        self.geometry = knots
        self.x_matrix, self.x_index, self.x_weight = self.interpolation(fine.centers[0], knots.centers[0])
        self.y_matrix, self.y_index, self.y_weight = self.interpolation(fine.centers[1], knots.centers[1])

    @staticmethod
    def interpolation(fine, knots):
        right = torch.searchsorted(knots, fine).clamp(1, len(knots) - 1)
        left = right - 1
        fraction = ((fine - knots[left]) / (knots[right] - knots[left])).clamp(0, 1)
        index = torch.stack((left, right), dim=1)
        weights = torch.stack((1 - fraction, fraction), dim=1)
        matrix = torch.zeros((len(fine), len(knots)), device=fine.device, dtype=fine.dtype)
        matrix.scatter_(1, index, weights)
        return matrix, index, weights

    def gaussian_weights(self, axes):
        x = axes[0] @ self.x_matrix
        y = axes[1] @ self.y_matrix
        return x[:, :, None, None] * y[:, None, :, None] * axes[2][:, None, None, :]

    def at_events(self, nodes, cells):
        x, y, z = cells.unbind(-1)
        x_index, y_index = self.x_index[x], self.y_index[y]
        x_weight, y_weight = self.x_weight[x], self.y_weight[y]
        ny, nz = nodes.shape[-2:]
        indices = (x_index[..., :, None] * ny + y_index[..., None, :]) * nz + z[..., None, None]
        values = nodes.flatten(1).gather(1, indices.flatten(1)).reshape_as(indices)
        weights = x_weight[..., :, None] * y_weight[..., None, :]
        return (values * weights).sum(dim=(-1, -2))

    def full_field(self, nodes):
        along_x = torch.einsum("xi,ijz->xjz", self.x_matrix, nodes)
        return torch.einsum("yj,xjz->xyz", self.y_matrix, along_x)


class SpatialField(nn.Module):
    def __init__(self, base_mean, base_scale, geology_dim, encoder, gaussian_mode, has_residual):
        super().__init__()
        if gaussian_mode not in ("fixed", "refit", "adaptive"):
            raise ValueError(f"Unsupported Gaussian mode {gaussian_mode}")
        self.encoder = encoder
        self.gaussian_mode = gaussian_mode
        self.has_residual = has_residual
        self.register_buffer("base_mean", torch.as_tensor(base_mean, dtype=torch.float32))
        self.register_buffer("base_scale", torch.as_tensor(base_scale, dtype=torch.float32))
        self.register_buffer("mean_bound", self.base_scale * torch.tensor([0.65, 0.50, 0.65]))
        if gaussian_mode == "refit":
            self.adjustment = nn.Parameter(torch.zeros(6))
        elif gaussian_mode == "adaptive":
            self.adjustment = nn.Sequential(nn.Linear(encoder.output_dim, 12), nn.Tanh(), nn.Linear(12, 6))
            nn.init.zeros_(self.adjustment[-1].weight)
            nn.init.zeros_(self.adjustment[-1].bias)
        if has_residual:
            self.local = nn.Linear(3 + geology_dim, 16)
            self.condition = nn.Linear(encoder.output_dim, 16, bias=False)
            self.residual = nn.Sequential(nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def parameters_for_day(self, daily, sequence, face):
        context = self.encoder(daily, sequence)
        if self.gaussian_mode == "fixed":
            adjustment = face.new_zeros((len(face), 6))
        elif self.gaussian_mode == "refit":
            adjustment = self.adjustment.expand(len(face), -1)
        else:
            adjustment = self.adjustment(context)
        movement = torch.stack((face, torch.zeros_like(face), torch.zeros_like(face)), dim=-1)
        bounded = torch.tanh(adjustment)
        mean = self.base_mean + movement + bounded[:, :3] * self.mean_bound
        sigma = self.base_scale * torch.exp(bounded[:, 3:] * math.log(1.8))
        return context, mean, sigma, movement, bounded

    def gaussian_axes(self, geometry, mean, sigma):
        return tuple(axis_mass(axis, mean[:, index], sigma[:, index]) for index, axis in enumerate(geometry.edges))

    def residual_nodes(self, grid, context, movement):
        geometry = grid.geometry
        cells = geometry.cells
        coordinates = torch.stack([axis[cells[..., index]] for index, axis in enumerate(geometry.centers)], dim=-1)
        xyz = (coordinates[None] - movement[:, None] - self.base_mean) / self.base_scale
        local_geology = geometry.geology[cells[:, 2]][None].expand(len(context), -1, -1)
        encoding = self.local(torch.cat((xyz, local_geology), dim=-1)) + self.condition(context)[:, None]
        correction = 2.0 * torch.tanh(self.residual(encoding).squeeze(-1))
        return correction.reshape((len(context), *geometry.shape))

    def event_loss(self, fine, grid, daily, sequence, face, cells, mask, regularize):
        context, mean, sigma, movement, adjustment = self.parameters_for_day(daily, sequence, face)
        fine_axes = self.gaussian_axes(fine, mean, sigma)
        gaussian_event = event_product(fine_axes, cells)
        penalty = 0.02 * adjustment.square().mean()
        if self.has_residual:
            scores = self.residual_nodes(grid, context, movement)
            nodes = scores.exp()
            weights = grid.gaussian_weights(fine_axes)
            normalizer = (weights * nodes).sum(dim=(1, 2, 3))
            gaussian_event = gaussian_event * grid.at_events(nodes, cells) / normalizer[:, None]
            penalty = penalty + 0.02 * (weights * scores.square()).sum(dim=(1, 2, 3)).mean()
        mass = (1.0 - FLOOR_FRACTION) * gaussian_event + FLOOR_FRACTION * uniform_product(fine, cells)
        event_nll = -mass[mask].log()
        return event_nll.mean() + (penalty if regularize else 0), event_nll.detach()

    @torch.inference_mode()
    def exact(self, fine, grid, daily, sequence, face):
        if len(face) != 1:
            raise ValueError("Full-grid prediction requires one issue day")
        context, mean, sigma, movement, _ = self.parameters_for_day(daily, sequence, face)
        axes = self.gaussian_axes(fine, mean, sigma)
        gaussian = axes[0][0, :, None, None] * axes[1][0, None, :, None] * axes[2][0, None, None, :]
        if self.has_residual:
            nodes = self.residual_nodes(grid, context, movement)[0].exp()
            gaussian *= grid.full_field(nodes)
        gaussian = gaussian.double() / gaussian.sum(dtype=torch.float64)
        axes = fine.uniform_axes
        uniform = axes[0].double()[:, None, None] * axes[1].double()[None, :, None] * axes[2].double()[None, None, :]
        mass = (1.0 - FLOOR_FRACTION) * gaussian + FLOOR_FRACTION * uniform
        mass /= mass.sum()
        return mass.cpu().numpy()

    @torch.inference_mode()
    def vertical_mass(self, fine, grid, daily, sequence, face):
        context, mean, sigma, movement, _ = self.parameters_for_day(daily, sequence, face)
        axes = self.gaussian_axes(fine, mean, sigma)
        vertical = axes[2]
        if self.has_residual:
            nodes = self.residual_nodes(grid, context, movement).exp()
            vertical = (grid.gaussian_weights(axes) * nodes).sum(dim=(1, 2))
            vertical = vertical / vertical.sum(dim=1, keepdim=True)
        return (1 - FLOOR_FRACTION) * vertical + FLOOR_FRACTION * fine.uniform_axes[2]
