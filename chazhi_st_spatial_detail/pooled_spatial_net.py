"""A direct multiscale engineering intensity model with a gated unordered-history update."""

import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch import nn
from torch.nn import functional as F

from pooled_spatial_data import OUTAGE
from run_combination import coarse_axis
from run_engineering_additive import FEATURES, FLOOR


WIDTH = 12
CONTEXT = 11
EPOCHS = 18
BATCH = 12
SOURCE_DAYS_PER_EPOCH = 96
# Probability of retaining full / last three / last one / earlier four / none.
TRAIN_MASKS = ("all7", "last3", "last1", "older4", "none")
MASK_PROBS = (.55, .15, .10, .15, .05)


class NativeGrid:
    """Integrate bilinear node intensities exactly over the archived evaluation cells."""
    def __init__(self, edges):
        widths = [np.diff(axis) for axis in edges[:2]]
        centers = [(axis[1:] + axis[:-1]) / 2 for axis in edges[:2]]
        self.indices = [coarse_axis(axis)[0] for axis in edges[:2]]
        self.qindex = np.ix_(*self.indices)
        self.shape = tuple(len(axis) for axis in self.indices)
        coords = [np.interp(full, full[idx], np.arange(len(idx))) for full, idx in zip(centers, self.indices)]
        self.coords = np.array(np.meshgrid(*coords, indexing="ij"))
        self.left = [axis.astype(int) for axis in coords]
        self.right = [np.minimum(low + 1, size-1) for low, size in zip(self.left, self.shape)]
        self.frac = [axis-low for axis, low in zip(coords, self.left)]
        integral = [np.bincount(low, weights=(1-t)*width, minlength=n) + np.bincount(high, weights=t*width, minlength=n)
                    for low, high, t, width, n in zip(self.left, self.right, self.frac, widths, self.shape)]
        area = np.multiply.outer(*widths)
        self.native_weight = area / area.sum()
        self.node_weight = (np.multiply.outer(*integral) / area.sum()).astype(np.float32)

    def event_basis(self, cells):
        x, y = cells.T
        fx, fy = self.frac[0][x], self.frac[1][y]
        index = np.column_stack([ix[x]*self.shape[1]+iy[y] for ix in (self.left[0], self.right[0])
                                 for iy in (self.left[1], self.right[1])])
        return index, np.column_stack(((1-fx)*(1-fy), (1-fx)*fy, fx*(1-fy), fx*fy))

    def mass(self, ratio):
        observed = map_coordinates(ratio, self.coords, order=1, prefilter=False)
        field = ((1-FLOOR)*observed + FLOOR) * self.native_weight
        return (field / field.sum()).astype(np.float32)


def engineering_inputs(grid, layout, days):
    planes, context = [], []
    for day in days:
        values = grid.spatial_features(day, layout.qindex).reshape(*layout.shape, len(FEATURES))
        planes.append(values.transpose(2, 0, 1))
        # The same variables are computable from a design schedule with no catalogue.
        progress = float(grid.progress[day]) if grid.front_known[day] else 0.
        context.append([float(grid.front_known[day]), progress, *grid.rate_scale[day], *grid.has_window[day],
                        *values[..., [4, 6, 8, 10, 14]].mean(axis=(0, 1))])
    return np.stack(planes).astype(np.float32), np.array(context, np.float32)


def tensor(values, device, dtype=torch.float32):
    return torch.as_tensor(values, dtype=dtype, device=device)


class FaceData:
    def __init__(self, grid, device):
        self.grid, self.device = grid, device
        self.layout = NativeGrid(grid.site.edges)
        shape = self.layout.shape
        n = len(grid.dates)
        # Use native float32 for physical units. Caching is independent between workfaces.
        self.planes = torch.empty((n, len(FEATURES), *shape), device=device)
        self.context = torch.empty((n, CONTEXT), device=device)
        for days in np.array_split(np.arange(n), max(1, n//32)):
            planes, context = engineering_inputs(grid, self.layout, days)
            self.planes[days] = tensor(planes, device)
            self.context[days] = tensor(context, device)
        self.known = tensor(grid.known, device, torch.bool)
        self.counts = tensor(np.nan_to_num(grid.history, nan=0.), device)
        self.past = tensor(grid.antecedent.clip(min=0), device, torch.long)
        kernels = np.zeros((n, 2, *shape), dtype=np.float32)
        for band in range(2):
            for day in np.unique(grid.antecedent[grid.known[..., band]]):
                kernels[day, band] = grid._kernel(day, band)
        self.kernels = tensor(kernels, device)
        self.area = tensor(self.layout.node_weight, device)
        self.labels = tensor(grid.tallies, device)
        max_events = max(1, grid.tallies.max())
        ix = np.zeros((n, max_events, 4), dtype=int)
        w = np.zeros(ix.shape, np.float32)
        for day in np.flatnonzero(grid.tallies):
            count = grid.tallies[day]
            ix[day, :count], w[day, :count] = self.layout.event_basis(grid.event_cells[grid.event_day == day])
        self.event_index = tensor(ix, device, torch.long)
        self.event_weight = tensor(w, device)
        self.scale_terms = []

    def enable_scale_loss(self):
        self.scale_terms = []
        for scale in (50, 150):
            axis_operators, bins = [], []
            for k,edge in enumerate(self.grid.site.edges[:2]):
                centers = (edge[1:]+edge[:-1])/2
                index = np.floor((centers-edge[0])/scale+1e-9).astype(int)
                operator = np.zeros((index[-1]+1,self.layout.shape[k]))
                widths = np.diff(edge)
                for at,weight in ((self.layout.left[k],1-self.layout.frac[k]),
                                  (self.layout.right[k],self.layout.frac[k])):
                    np.add.at(operator,(index,at),widths*weight)
                operator /= operator.sum(1,keepdims=True)
                axis_operators.append(tensor(operator,self.device))
                bins.append(index)
            lookup = np.zeros(tuple(self.event_index.shape[:2]),dtype=int)
            for day in np.flatnonzero(self.grid.tallies):
                x,y = self.grid.event_cells[self.grid.event_day==day].T
                lookup[day,:len(x)] = bins[0][x]*len(axis_operators[1])+bins[1][y]
            self.scale_terms.append((*axis_operators,tensor(lookup,self.device,torch.long)))

    def pooled(self, days, allowed):
        known = self.known[days] & allowed[..., None]
        count = known.sum(1)
        # float64 accumulates the float32 daily kernels before a single cast.
        total = (self.kernels[self.past[days]] * known[..., None, None]).sum(1, dtype=torch.float64)
        maps = (total / count.clamp_min(1)[..., None, None]).log1p().clamp_max(3).float()
        rate = (self.counts[days]*known).sum(1) / count.clamp_min(1)
        h = torch.cat((rate.log1p().clamp_max(3), count/7), dim=1)
        return maps, h

    def loss(self, days, logits, log_mu, *, training=False):
        ratio = relative_density(logits, self.area)
        n = len(days)
        observed = ratio.flatten(1).gather(1, self.event_index[days].reshape(n, -1)).reshape(n, -1, 4)
        weights = self.event_weight[days]
        valid = weights.sum(-1) > 0
        density = (1-FLOOR)*(observed*weights).sum(-1) + FLOOR
        spatial = -(density.log()*valid).sum(1)
        if training and self.scale_terms:
            spatial = .8*spatial
            for a,b,lookup in self.scale_terms:
                coarse = ((1-FLOOR)*(a @ ratio @ b.T)+FLOOR).flatten(1)
                spatial -= .1*(coarse.gather(1,lookup[days]).log()*valid).sum(1)
        count = log_mu.exp() - self.labels[days]*log_mu
        return (spatial + count).mean()


def relative_density(logits, weights):
    shape = (logits - logits.amax(dim=(-1,-2), keepdim=True)).exp()
    return shape / (shape*weights).sum(dim=(-1,-2), keepdim=True)


class MapHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        def block(n):
            return nn.Sequential(nn.Conv2d(n, WIDTH, 3, padding=1, padding_mode="replicate"),
                                 nn.GroupNorm(3, WIDTH), nn.SiLU())
        self.fine = block(channels)
        self.mid = block(WIDTH)
        self.coarse = block(WIDTH)
        self.decode = block(WIDTH*3)
        self.out = nn.Conv2d(WIDTH, 1, 1)
        self.skip = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, x):
        fine = self.fine(x)
        mid = self.mid(F.avg_pool2d(fine, 2, ceil_mode=True))
        coarse = self.coarse(F.avg_pool2d(mid, 2, ceil_mode=True))
        enlarged = [F.interpolate(layer, size=fine.shape[-2:], mode="bilinear", align_corners=False)
                    for layer in (mid, coarse)]
        return (self.skip(x) + self.out(self.decode(torch.cat([fine, *enlarged], dim=1))))[:,0]


class FieldModel(nn.Module):
    def __init__(self, history=False):
        super().__init__()
        self.history = history
        self.map = MapHead(len(FEATURES)+(6 if history else 0))
        self.rate = nn.Sequential(nn.Linear(CONTEXT+(4 if history else 0), 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.rate[-1].weight)
        nn.init.zeros_(self.rate[-1].bias)

    def forward(self, x, context, maps=None, history=None):
        if self.history:
            broadcast = history[..., None, None].expand(-1, -1, *x.shape[-2:])
            x = torch.cat((x, maps, broadcast), dim=1)
            context = torch.cat((context, history), dim=1)
        surface = self.map(x)
        rate = self.rate(context)[:,0]
        if self.history:
            have = (history[:,2:].sum(1)>0)
            return 4*torch.tanh(surface/4)*have[:, None, None], 2.5*torch.tanh(rate/2.5)*have
        return 8*torch.tanh(surface/8), 4*torch.tanh(rate/4)


def retained(names, device):
    values = np.zeros((len(names), 7), dtype=bool)
    for row, name in enumerate(names):
        values[row, list(OUTAGE[name])] = True
    return tensor(values, device, torch.bool)


def forecast(scene, days, engineering, update=None, allowed=None):
    x, context = scene.planes[days], scene.context[days]
    base_logits, base_rate = engineering(x, context)
    if update is None or allowed is None:
        return base_logits, base_rate
    maps, h = scene.pooled(days, allowed)
    delta, offset = update(x, context, maps, h)
    return base_logits + delta, base_rate + offset


def split_sources(data, masks):
    early, valid, full = {}, {}, {}
    for name, mask in masks.items():
        days = np.flatnonzero(mask)
        cut = int(.8*len(days))
        dates = data[name].grid.dates.astype("datetime64[D]")
        early[name] = days[dates[days] < dates[days[cut]] - np.timedelta64(8, "D")]
        valid[name], full[name] = days[cut:], days
        if not len(early[name]):
            raise ValueError(f"Insufficient purged donor training days in {name}")
    return early, valid, full


def training_run(data, days_by_site, seed, epochs, *, engineering=None, valid=None):
    device = next(iter(data.values())).device
    history = engineering is not None
    torch.manual_seed(seed + 1009*history)
    rng = np.random.default_rng(seed + 1009*history)
    model = FieldModel(history).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.004)
    best_epoch, best_score, states, log = 1, np.inf, None, []
    for epoch in range(1, epochs+1):
        model.train()
        batches = []
        for name, eligible in days_by_site.items():
            draw = rng.choice(eligible, size=min(len(eligible), SOURCE_DAYS_PER_EPOCH), replace=False)
            batches.extend((name, draw[pos:pos+BATCH]) for pos in range(0, len(draw), BATCH))
        rng.shuffle(batches)
        for name, days in batches:
            scene = data[name]
            if history:
                allowed = retained(rng.choice(TRAIN_MASKS, size=len(days), p=MASK_PROBS), device)
                scores, rates = forecast(scene, days, engineering, model, allowed)
            else:
                scores, rates = forecast(scene, days, model)
            optimizer.zero_grad(set_to_none=True)
            scene.loss(days, scores, rates, training=True).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
        if valid is None:
            continue
        model.eval()
        values = []
        with torch.no_grad():
            for name, dates in valid.items():
                scene = data[name]
                total = torch.zeros((), device=device)
                for start in range(0, len(dates), BATCH*2):
                    days = dates[start:start+BATCH*2]
                    allowed = retained(["all7"]*len(days), device) if history else None
                    planes, rates = forecast(scene, days, engineering if history else model,
                                             model if history else None, allowed)
                    total += scene.loss(days, planes, rates) * len(days)
                values.append(float(total)/len(dates))
        score = float(np.mean(values))
        log.append(score)
        if score < best_score:
            best_epoch, best_score = epoch, score
            states = {k:v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if valid is not None:
        model.load_state_dict(states)
    return model.eval().requires_grad_(False), best_epoch, log


def fit_seed(data, masks, seed, need_history=True):
    early, valid, full = split_sources(data, masks)
    base_dev, be, btrace = training_run(data, early, seed, EPOCHS, valid=valid)
    base, _, _ = training_run(data, full, seed, be)
    package = {"seed": seed, "base": base.cpu().state_dict(), "base_epochs": be, "base_validation": btrace}
    if need_history:
        _, he, htrace = training_run(data, early, seed, EPOCHS, engineering=base_dev, valid=valid)
        device = base_dev.rate[0].weight.device
        base.to(device)
        update, _, _ = training_run(data, full, seed, he, engineering=base)
        package.update({"base": base.cpu().state_dict(), "update": update.cpu().state_dict(),
                        "update_epochs": he, "update_validation": htrace})
    return package


def load_networks(files, device, history=True):
    models = []
    for path in files:
        package = torch.load(path, map_location="cpu", weights_only=True)
        base = FieldModel().to(device)
        base.load_state_dict(package["base"])
        update = None
        if history:
            update = FieldModel(True).to(device)
            update.load_state_dict(package["update"])
            update.eval().requires_grad_(False)
        models.append((base.eval().requires_grad_(False), update))
    return models
