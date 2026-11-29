"""Same engineering inputs for a direct neural field and a Gaussian residual field."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model import RelativeGaussian, axis_mass, physical_uniform


FLOOR = 0.05


def fit_priors(items, threshold):
    static, moving = [], []
    for site, days in items:
        if site.panel_bounds is None:
            continue
        a, b, low, high = site.panel_bounds
        selected = days[site.event_day] & (site.event_energy >= threshold)
        points, event_days = site.event_xy[selected], site.event_day[selected]
        static.append(np.column_stack(((points[:, 0] - a) / (b - a), (points[:, 1] - (low + high) / 2) / (high - low))))
        anchored = np.isfinite(site.face_x[event_days] + site.y_center[event_days] + site.y_width[event_days])
        rows, keys = points[anchored], event_days[anchored]
        moving.append(np.column_stack((rows[:, 0] - site.face_x[keys], (rows[:, 1] - site.y_center[keys]) / site.y_width[keys])))
    if not static:
        return None, None
    registered = np.concatenate(static)
    relative = np.concatenate(moving)
    if len(registered) < 3:
        return None, None
    return RelativeGaussian.fit(registered), (RelativeGaussian.fit(relative) if len(relative) >= 3 else None)


def features(site):
    normalized = np.asarray(site.advance, dtype=float) / np.array([1, 3, 7])
    normalized = np.log1p(np.where(normalized >= 0, normalized, np.nan))
    if site.panel_bounds is None:
        survey = np.full((len(site.dates), 4), np.nan)
    else:
        a, b, low, high = site.panel_bounds
        age = getattr(site, "front_age", np.where(np.isfinite(site.face_x), 2., np.nan))
        survey = np.column_stack(((site.face_x - a) / (b - a),
                                  np.full(len(site.dates), np.log((b-a)/1500)),
                                  np.full(len(site.dates), np.log((high-low)/250)), np.log1p(age)))
    return np.column_stack((normalized, survey))


def standardization(source):
    rows = np.concatenate([features(site)[mask] for site, mask in source])
    known = np.isfinite(rows)
    count = known.sum(axis=0).clip(min=1)
    mean = np.where(known, rows, 0).sum(axis=0) / count
    scale = np.sqrt(np.where(known, rows - mean, 0).__pow__(2).sum(axis=0) / count)
    return mean, np.where(scale > 1e-8, scale, 1.0)


def interpolation(edges, device):
    centers = (edges[1:] + edges[:-1]) / 2
    knots = centers[np.unique(np.r_[np.arange(0, len(centers), 5), len(centers)-1])]
    right = np.searchsorted(knots, centers).clip(1, len(knots)-1)
    left = right - 1
    f = ((centers - knots[left]) / (knots[right] - knots[left])).clip(0, 1)
    indices = np.stack((left, right), axis=1)
    weights = np.stack((1-f, f), axis=1).astype(np.float32)
    matrix = np.zeros((len(centers), len(knots)), dtype=np.float32)
    np.put_along_axis(matrix, indices, weights, axis=1)
    return knots, torch.as_tensor(indices, dtype=torch.long, device=device), torch.as_tensor(weights, device=device), torch.as_tensor(matrix, device=device)


class FieldNet(nn.Module):
    def __init__(self, arm, context_dim=14):
        super().__init__()
        self.arm = arm
        self.context = nn.Sequential(nn.Linear(context_dim, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.count = nn.Linear(16, 1)
        self.coordinates = nn.Linear(5, 16)
        self.logits = nn.Sequential(nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.logits[-1].weight)
        nn.init.zeros_(self.logits[-1].bias)

    def rate(self, context):
        return F.softplus(self.count(context).squeeze(-1)) + 1e-4

    def spatial(self, coordinates, context):
        base = self.logits(self.coordinates(coordinates) + context[:, None, None, :])[..., 0]
        return 0.9 * torch.tanh(base) if self.arm == "gaussian_nn" else base


class SiteGrid:
    def __init__(self, site, priors, location, scale, threshold, device):
        self.site = site
        self.device = device
        self.static, self.moving = priors
        self.spatial = site.panel_bounds is not None
        all_events = site.event_energy >= threshold
        labels = np.bincount(site.event_day[all_events], minlength=len(site.dates))
        self.counts = torch.as_tensor(labels, dtype=torch.float32, device=device)
        values = features(site)
        known = np.isfinite(values)
        self.context = self.tensor(np.column_stack((np.where(known, (values-location)/scale, 0).clip(-3,3), ~known)))
        if not self.spatial:
            return
        self.events = {day: np.flatnonzero((site.event_day == day) & all_events) for day in np.unique(site.event_day[all_events])}
        x, y = site.edges
        self.uniform = physical_uniform((x, y))
        self.uniform_tensor = self.tensor(self.uniform)
        self.uniform_x = self.tensor(np.diff(x) / np.ptp(x))
        self.uniform_y = self.tensor(np.diff(y) / np.ptp(y))
        x_knots, self.ix, self.weight_x, self.wx = interpolation(x, device)
        y_knots, self.iy, self.weight_y, self.wy = interpolation(y, device)
        self.y_cols = len(y_knots)
        a, b, low, high = site.panel_bounds
        self.panel_x = self.tensor(4 * ((x_knots - a) / (b-a) - 0.5))
        self.panel_y = self.tensor(2 * (y_knots - (low+high)/2) / (high-low))
        geometric = np.isfinite(site.face_x + site.y_center + site.y_width) & (site.y_width > 0)
        self.has_front = self.tensor(geometric)
        self.front_u = self.tensor(np.where(geometric[:, None], (x_knots[None, :] - site.face_x[:, None]) / 200, 0).clip(-10, 10))
        self.front_v = self.tensor(np.where(geometric[:, None], 2 * (y_knots[None, :] - site.y_center[:, None]) / site.y_width[:, None], 0).clip(-6,6))
        static_x = (x-a)/(b-a)
        static_y = (y-(low+high)/2)/(high-low)
        gauss_x, gauss_y = [], []
        for day, has_front in enumerate(geometric):
            if has_front and self.moving is not None:
                prior = self.moving
                use_x = x - site.face_x[day]
                use_y = (y - site.y_center[day]) / site.y_width[day]
            else:
                prior, use_x, use_y = self.static, static_x, static_y
            if prior is None:
                gauss_x.append(np.diff(x)/np.ptp(x)); gauss_y.append(np.diff(y)/np.ptp(y))
                continue
            gx, gy = (axis_mass(axis, center, sigma) for axis, center, sigma in zip((use_x,use_y),prior.means,prior.scales,strict=True))
            if gx.sum() <= 0 or gy.sum() <= 0:
                raise FloatingPointError(f"No Gaussian mass inside {site.name}'s grid on {site.dates[day]}")
            gauss_x.append(gx/gx.sum()); gauss_y.append(gy/gy.sum())
        self.ax, self.ay = self.tensor(np.asarray(gauss_x)), self.tensor(np.asarray(gauss_y))

    def tensor(self, data):
        return torch.as_tensor(data, device=self.device, dtype=torch.float32)

    def positions(self, days):
        n, p, q = len(days), len(self.panel_x), len(self.panel_y)
        return torch.stack((self.panel_x[None,:,None].expand(n,p,q), self.panel_y[None,None,:].expand(n,p,q),
                            self.front_u[days,:,None].expand(n,p,q), self.front_v[days,None,:].expand(n,p,q),
                            self.has_front[days,None,None].expand(n,p,q)), dim=-1)

    def axes(self, days, arm):
        if arm == "direct_nn":
            return self.uniform_x.expand(len(days), -1), self.uniform_y.expand(len(days), -1)
        return self.ax[days], self.ay[days]

    def train_loss(self, model, days):
        ctx = model.context(self.context[days])
        rate = model.rate(ctx)
        count = self.counts[days]
        total = rate - count * rate.log()
        if not self.spatial or not count.gt(0).any():
            return total.mean()
        pos = np.flatnonzero(count.gt(0).detach().cpu().numpy())
        days = days[pos]
        locations = [self.site.event_cells[self.events[int(day)]] for day in days]
        k = max(map(len, locations))
        arr = np.zeros((len(days), k, 2), dtype=np.int64)
        used = np.zeros((len(days), k), dtype=bool)
        for i, values in enumerate(locations):
            arr[i,:len(values)], used[i,:len(values)] = values, True
        x, y = torch.as_tensor(arr, device=self.device).unbind(-1)
        mask = torch.as_tensor(used, device=self.device)
        u, v = self.axes(days, model.arm)
        log_factor = model.spatial(self.positions(days), ctx[pos])
        factor = (log_factor - log_factor.amax(dim=(1,2),keepdim=True)).exp()
        weights = (u @ self.wx)[:,:,None]*(v @ self.wy)[:,None,:]
        normalizer = (weights*factor).sum(dim=(1,2))
        cell = self.ix[x][..., :, None] * self.y_cols + self.iy[y][..., None, :]
        basis = self.weight_x[x][..., :, None]*self.weight_y[y][..., None, :]
        influence = (basis*factor.flatten(1).gather(1,cell.flatten(1)).reshape_as(cell)).sum(dim=(-1,-2))
        p = (1-FLOOR)*u.gather(1,x)*v.gather(1,y)*influence/normalizer[:,None] + FLOOR*self.uniform_tensor[x,y]
        return (total.sum() - p[mask].log().sum()) / len(total) + 0.005*log_factor.square().mean()

    @torch.inference_mode()
    def predict(self, day, model=None):
        if model is None:
            if not self.spatial:
                return None, None
            gaussian = (self.ax[day,:,None]*self.ay[day,None,:]).cpu().numpy()
            mass = (1-FLOOR)*gaussian.astype(float) + FLOOR*self.uniform
            return mass/mass.sum(), None
        ctx = model.context(self.context[[day]])
        rate = float(model.rate(ctx)[0])
        if not self.spatial:
            return None, rate
        u,v = self.axes([day], model.arm)
        r = model.spatial(self.positions([day]),ctx)[0]
        factor = (r-r.max()).exp()
        result = u[0,:,None]*v[0,None,:]*(self.wx @ factor @ self.wy.T)
        mass = (1-FLOOR)*result.double()/result.sum(dtype=torch.float64) + FLOOR*self.uniform_tensor
        return (mass/mass.sum()).cpu().numpy(), rate
