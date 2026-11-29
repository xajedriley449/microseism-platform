"""配对端到端训练二维 ConvLSTM；目标日实绩进尺仅用于声明的计划完全执行情景。"""
import argparse, copy, csv, hashlib, json, math, random
from datetime import date, timedelta
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import CATALOG, GRID, START, CountWindows, chronological_split, daily_counts
from model import ConvLSTMXY, poisson_terms
from compare import fit_rate

ROOT = Path(__file__).resolve().parent
ADVANCE = ROOT / "data" / "actual_advance_2022H1.csv"
OUT = ROOT / "e2e_results"


def load_advance(may1=0.0):
    values = np.full(181, np.nan, np.float32)
    with ADVANCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        i = (date.fromisoformat(row["target_day"]) - START).days
        if not 0 <= i < 181 or np.isfinite(values[i]):
            raise ValueError(f"进尺日期越界或重复: {row['target_day']}")
        values[i] = float(row["actual_advance_m"])
    if not np.isfinite(values).all():
        raise ValueError("上半年逐日进尺不完整；禁止静默填补")
    values[(date(2022, 5, 1) - START).days] = may1
    return values, rows


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(daily, indices, shuffle, seed, batch):
    return DataLoader(CountWindows(daily, indices), batch_size=batch, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


def infer(model, data_loader, advance, device):
    model.eval(); rows = []
    with torch.no_grad():
        for sequence, observed, days in data_loader:
            sequence, observed = sequence.to(device), observed.to(device)
            a = torch.as_tensor(advance[days], device=device)
            rate, log_position = model(sequence, a if model.use_advance else None)
            count_loss, position_loss = poisson_terms(rate, log_position, observed)
            count = observed.flatten(1).sum(1)
            for j, day_index in enumerate(days.tolist()):
                rows.append(dict(day_index=day_index, observed=float(count[j]),
                                 predicted=float(rate[j]), count_nll=float(count_loss[j]),
                                 position_nll=float(position_loss[j])))
    return sorted(rows, key=lambda x: x["day_index"])


def train_one(daily, advance, seed, conditioned, device, epochs, hidden, batch,
              spatial_weight=0.1, spatial_mode="dense"):
    seed_all(seed); splits = chronological_split(); tr, va = splits["train"], splits["validation"]
    counts = daily.sum((1, 2)).astype(float)
    recent = np.r_[0, np.convolve(counts, np.ones(3), "full")[:180]]/3
    design = np.column_stack([np.ones(181), recent] + ([advance] if conditioned else []))
    _, fitted = fit_rate(design, counts, np.asarray(tr))
    initial, recent_coefficient = fitted[:2]
    advance_coefficient = fitted[2] if conditioned else 0.0
    model = ConvLSTMXY(hidden, initial, use_advance=conditioned,
                       recent_coefficient=recent_coefficient,
                       advance_coefficient=advance_coefficient,
                       spatial_mode=spatial_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = make_loader(daily, tr, True, seed, batch)
    validation_loader = make_loader(daily, va, False, seed, batch)
    initial_validation = infer(model, validation_loader, advance, device)
    initial_loss = float(np.mean([r["count_nll"] + spatial_weight*r["position_nll"]
                                  for r in initial_validation]))
    history = [dict(epoch=0, train_joint_nll="", validation_joint_nll=initial_loss)]
    best = initial_loss, 0, copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        for sequence, observed, days in train_loader:
            sequence, observed = sequence.to(device), observed.to(device)
            a = torch.as_tensor(advance[days], device=device)
            rate, log_position = model(sequence, a if conditioned else None)
            count_loss, position_loss = poisson_terms(rate, log_position, observed)
            # 位置项量级约为次数项的数十倍；缩放避免共享骨干只优化位置。
            loss = (count_loss + spatial_weight * position_loss).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
            total += float(loss) * len(days)
        validation = infer(model, validation_loader, advance, device)
        val_loss = float(np.mean([r["count_nll"] + spatial_weight*r["position_nll"]
                                  for r in validation]))
        history.append(dict(epoch=epoch, train_joint_nll=total/len(tr), validation_joint_nll=val_loss))
        if best is None or val_loss < best[0]:
            best = val_loss, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    return model, history, best[1]


def metrics(records, scenario, variant, seed, split):
    y = np.array([r["observed"] for r in records]); p = np.array([r["predicted"] for r in records])
    probability = -np.expm1(-p)
    full_nll = p-y*np.log(p)+np.array([math.lgamma(v+1) for v in y])
    deviance = 2*np.where(y > 0, y*np.log(np.maximum(y, 1)/p)-(y-p), p)
    return dict(scenario=scenario, variant=variant, seed=seed, split=split, days=len(y),
                observed_total=float(y.sum()), expected_total=float(p.sum()),
                mae=float(np.abs(y-p).mean()), rmse=float(np.sqrt(np.square(y-p).mean())),
                poisson_nll_full=float(full_nll.mean()), poisson_deviance=float(deviance.mean()),
                brier=float(np.square(probability-(y > 0)).mean()),
                position_nll_per_event=float(sum(r["position_nll"] for r in records)/max(y.sum(), 1)))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def plot_seed42(rows):
    rows = [r for r in rows if r["scenario"] == "D_original_May01_0m" and r["seed"] == 42]
    dates = [START+timedelta(days=i) for i in chronological_split()["test"]]
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    base = [r for r in rows if r["variant"] == "without_advance"]
    ax.plot(dates, [r["observed"] for r in base], "ko-", ms=3, lw=1, label="Observed")
    for variant, color in (("without_advance", "#2676aa"), ("with_advance", "#d26927")):
        selected = [r for r in rows if r["variant"] == variant]
        ax.plot(dates, [r["predicted"] for r in selected], color=color, lw=2, label=variant)
    ax.set(title="Calibrated end-to-end 2D ConvLSTM comparison (seed 42)",
           ylabel="Next-day event count", xlabel="Test date in 2022")
    ax.grid(alpha=.2); ax.legend(); fig.savefig(OUT/"test_e2e_seed42.png", dpi=180); plt.close(fig)


def run(seeds=(42, 43, 44), epochs=20, hidden=4, batch=4, spatial_weight=0.1):
    OUT.mkdir(exist_ok=True); daily, _, _, audit, provenance = daily_counts(CATALOG, GRID)
    original, source_rows = load_advance(0); sensitivity, _ = load_advance(2.25)
    scenarios = {"D_original_May01_0m": original, "sensitivity_May01_2.25m": sensitivity}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = [("D_original_May01_0m", s) for s in seeds] + [("sensitivity_May01_2.25m", 42)]
    metric_rows, daily_rows, selection = [], [], {}
    for scenario, seed in jobs:
        for conditioned in (False, True):
            variant = "with_advance" if conditioned else "without_advance"
            model, history, epoch = train_one(daily, scenarios[scenario], seed, conditioned,
                                              device, epochs, hidden, batch, spatial_weight)
            key = f"{scenario}__{variant}__seed{seed}"; selection[key] = {"selected_epoch": epoch, "history": history}
            torch.save(dict(state_dict=model.state_dict(), hidden=hidden, use_advance=conditioned,
                            seed=seed, scenario=scenario), OUT/f"{key}.pt")
            for split, indices in chronological_split().items():
                records = infer(model, make_loader(daily, indices, False, seed, batch), scenarios[scenario], device)
                metric_rows.append(metrics(records, scenario, variant, seed, split))
                if split == "test":
                    for r in records:
                        daily_rows.append(dict(scenario=scenario, variant=variant, seed=seed,
                            date=(START+timedelta(days=r["day_index"])).isoformat(),
                            advance_m=float(scenarios[scenario][r["day_index"]]), **r))
            print(key, "selected_epoch", epoch, flush=True)
    write_csv(OUT/"metrics.csv", metric_rows); write_csv(OUT/"test_daily.csv", daily_rows)
    (OUT/"selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_seed42(daily_rows)
    metadata = dict(device=str(device), torch=torch.__version__, seeds=list(seeds), epochs=epochs,
        hidden=hidden, batch=batch, spatial_loss_weight=spatial_weight,
        catalog_audit=audit, catalog_provenance=provenance,
        catalog_sha256=hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
        advance_sha256=hashlib.sha256(ADVANCE.read_bytes()).hexdigest(),
        advance_source_rows=[r["source_row"] for r in source_rows],
        interpretation="目标日实际进尺视为起报前已知计划且完全执行的探索性回测",
        count_initialization="训练段非负泊松拟合：背景+近期三天日均+可选目标日进尺",
        selection_rule="包含第0轮校准初始化；最多微调20轮，按验证集次数NLL+0.1倍位置NLL选轮次；测试集不参与选择")
    (OUT/"run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--hidden", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4); args = parser.parse_args()
    run(tuple(map(int, args.seeds.split(","))), args.epochs, args.hidden, args.batch)