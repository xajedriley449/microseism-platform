"""Shared low-energy temporal encoder, masking pretraining, and Poisson head."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (42, 43, 44, 45, 46)
BUDGETS = (14, 30, 241)
ARMS = {
    "random_frozen": ("random", True),
    "random_e2e": ("random", False),
    "source_frozen": ("source", True),
    "source_finetune": ("source", False),
    "target_frozen": ("target", True),
    "target_finetune": ("target", False),
}
PRETRAIN_EPOCHS = 40
VALIDATION_EPOCHS = (0, 5, 10, 20, 40, 80)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(3, 12, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(12, 12, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, sequence):
        return self.layers(sequence.transpose(1, 2))


class CountNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Linear(24, 1)
        with torch.no_grad():
            self.head.bias.fill_(math.log(math.expm1(0.5)))

    def forward(self, sequence):
        hidden = self.encoder(sequence)
        pooled = torch.cat((hidden.mean(dim=2), hidden[:, :, -3:].mean(dim=2)), dim=1)
        return F.softplus(self.head(pooled)).flatten()


def cpu_determinism():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def clone_weights(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


def input_tensor(counts):
    values = np.asarray(counts)
    if values.ndim != 3 or values.shape[1:] != (9, 2):
        raise ValueError("Each forecast requires a nine-day A/B sequence")
    if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
        raise ValueError("A/B counts must be finite nonnegative integers")
    transformed = torch.log1p(torch.as_tensor(values, dtype=torch.float32)) / 3
    return torch.cat((transformed, torch.zeros((*transformed.shape[:2], 1))), dim=2)


def initialized_network(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return CountNetwork()


def pretrain(counts, seed):
    inputs = input_tensor(counts)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        encoder = Encoder()
        decoder = nn.Conv1d(12, 2, kernel_size=1)
    generator = torch.Generator().manual_seed(10_000 + seed)
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *decoder.parameters()], lr=0.003, weight_decay=0.01,
    )
    size = len(inputs)
    if not size:
        raise ValueError("Empty self-supervised cohort")
    losses = []
    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        error = 0.0
        order = torch.randperm(size, generator=generator)
        for indices in order.split(32):
            truth = inputs[indices]
            positions = torch.rand((len(indices), 9), generator=generator).argsort(dim=1)[:, :2]
            mask = torch.zeros((len(indices), 9), dtype=torch.bool).scatter_(1, positions, True)
            masked = truth.clone()
            masked[:, :, :2].masked_fill_(mask.unsqueeze(2), 0)
            masked[:, :, 2] = mask
            output = decoder(encoder(masked)).transpose(1, 2)
            loss = F.mse_loss(output[mask], truth[:, :, :2][mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            error += float(loss.detach()) * len(indices)
        losses.append((epoch, error / size))
    return clone_weights(encoder), losses


def validation_nll(rates, observed):
    rates = rates.to(torch.float64)
    truth = observed.to(torch.float64)
    return float((rates - truth * rates.log() + torch.lgamma(truth + 1)).mean())


def fit_supervised(train_ab, train_cd, val_ab, val_cd, seed, init_encoder, frozen):
    train_inputs, val_inputs = input_tensor(train_ab), input_tensor(val_ab)
    truth = torch.as_tensor(train_cd, dtype=torch.float32)
    val_truth = torch.as_tensor(val_cd, dtype=torch.float32)
    model = initialized_network(seed)
    if init_encoder is not None:
        model.encoder.load_state_dict(init_encoder, strict=True)
    first = clone_weights(model.encoder)
    model.encoder.requires_grad_(not frozen)
    params = [{"params": model.head.parameters(), "lr": 0.01}]
    if not frozen:
        params.append({"params": model.encoder.parameters(), "lr": 0.002})
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    generator = torch.Generator().manual_seed(20_000 + seed)
    selected, trace = None, []
    for epoch in range(max(VALIDATION_EPOCHS) + 1):
        if epoch:
            for idx in torch.randperm(len(truth), generator=generator).split(16):
                mu = model(train_inputs[idx])
                loss = (mu - truth[idx] * mu.log()).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if epoch in VALIDATION_EPOCHS:
            with torch.inference_mode():
                nll = validation_nll(model(val_inputs), val_truth)
            if not math.isfinite(nll):
                raise RuntimeError(f"Nonfinite validation loss at epoch {epoch}")
            trace.append((epoch, nll))
            if selected is None or nll < selected["val_nll"]:
                selected = {"epoch": epoch, "val_nll": nll, "weights": clone_weights(model)}
    if frozen:
        assert all(torch.equal(first[k], v) for k, v in model.encoder.state_dict().items())
    return selected, trace


def predict(checkpoint, inputs):
    model = initialized_network(0)
    model.load_state_dict(checkpoint, strict=True)
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        rates = model(input_tensor(inputs)).numpy().astype(float)
    if not np.all(np.isfinite(rates) & (rates > 0)):
        raise ValueError("Invalid frozen model prediction")
    return rates
