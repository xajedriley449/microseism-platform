"""The original three-view ConvLSTM and engineering encoder, predicting lead days."""
from pathlib import Path
import numpy as np
import torch

from risk_6306_multiscale._engine._compat._frozen._snapshot.models import ConditionedNet, EngineeringEncoder
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor.model import ProjectionNet
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor.data import history_batch
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy.common import seed_all
from .data import HORIZON, target


def build(area, nz, mean_window_count, hidden):
    base = ProjectionNet(area, nz, HORIZON, mean_window_count, hidden)
    return ConditionedNet(base, EngineeringEncoder(hidden), "common")


def inputs(views, ids, device):
    return {k: torch.as_tensor(v, dtype=torch.float32, device=device)
            for k, v in history_batch(views, ids).items()}


def fit_predict(folder, views, high, area, fold, seed, settings, device):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed, settings["threads"])
    daily_totals = high.sum(axis=(1, 2, 3))
    mean = target(daily_totals, fold.train).sum(1).mean()
    model = build(area, high.shape[1], mean, settings["hidden"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    state_file = folder / "checkpoint.pt"
    log = []
    if state_file.exists():
        state = torch.load(state_file, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        log = state["loss"]
        if len(log) > settings["epochs"]:
            raise ValueError("Checkpoint exceeds the fixed training length")
    for epoch in range(len(log), settings["epochs"]):
        model.train()
        total = 0.
        order = np.random.default_rng([seed, epoch]).permutation(fold.train)
        for pos in range(0, len(order), settings["batch_size"]):
            ids = order[pos:pos+settings["batch_size"]]
            field = model(inputs(views, ids, device), return_field=True)["field"]
            y = torch.as_tensor(target(high, ids), dtype=field.dtype, device=device)
            nz = y > 0
            # Exact Poisson NLL up to the parameter-independent factorial term.
            loss = (field.sum() - (y[nz] * field[nz].clamp_min(1e-12).log()).sum()) / len(ids)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Poisson objective")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        log.append(total / len(order))
        pending = state_file.with_suffix(".pending")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "loss": log}, pending)
        pending.replace(state_file)
        print(f"{folder.name}  epoch {epoch+1}/{settings['epochs']}  loss {log[-1]:.5f}", flush=True)
    model.eval()
    fields = []
    with torch.no_grad():
        for pos in range(0, len(fold.daily), settings["batch_size"]):
            ids = fold.daily[pos:pos+settings["batch_size"]]
            pred = model(inputs(views, ids, device), return_field=True)
            mass = pred["field"].sum((1, 2, 3, 4))
            for name in ("xy", "xz", "yz", "tx", "ty", "tz"):
                torch.testing.assert_close(pred[name].sum((1, 2)), mass, atol=1e-6, rtol=2e-5)
            fields.append(pred["field"].cpu().numpy())
    field = np.concatenate(fields)
    if not np.isfinite(field).all() or (field < 0).any() or field[..., area == 0].any():
        raise ValueError("Predicted field violates physical support")
    return field, log
