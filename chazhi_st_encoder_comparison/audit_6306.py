"""Independently audit the completed 6306 replay on CPU without changing its choices."""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import numpy as np
import torch

from replay_data import EXPECTED, LOOKBACK, ROOT, SOURCE, load_replay, read_rows
from spatial_metrics import Grid, kde_event_mass, paired_monthly_interval, select_fusion_weight
from train_encoders import Arm, write_csv, write_json


OLD = ROOT / "results/paired_v1"
OUT = ROOT / "results/paired_v2_review"
SPLITS = ("validation", "evaluation")
CALENDAR = {"validation": ("2022-01", "2023-01"), "evaluation": ("2023-01", "2024-02")}
CNN, GRU, TCN = "stack_cnn", "convgru", "temporal_conv"
KDE, LAGGED, ACTUAL = "equal_kde", "frozen_t_dminus2_masked", "frozen_t_actual"
LABELS = {
    CNN: "九日堆叠 CNN", GRU: "ConvGRU", TCN: "轻量时间卷积", KDE: "等权历史 KDE",
    LAGGED: "冻结 T（D−2，遮蔽当天作业）", ACTUAL: "冻结 T（目标日实绩）",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=5e-11, rtol=1e-8)


def month_window(split):
    return np.arange(*(np.datetime64(month, "M") for month in CALENDAR[split])).astype(str)


def event_queue(replay, split):
    return [(str(replay.dates[day]), event) for day in replay.days[split]
            for event in replay.events[day] if event.band >= 2]


def raw_masses(path, key, queue, shape):
    with np.load(path, allow_pickle=False) as archive:
        dates, grid_mass = archive["dates"], archive[key]
    assert grid_mass.shape == (len(dates), *shape) and np.isfinite(grid_mass).all()
    assert np.all(grid_mass >= 0) and len(set(dates)) == len(dates)
    np.testing.assert_allclose(grid_mass.sum(axis=(1, 2, 3), dtype=np.float64), 1, atol=2e-5, rtol=0)
    positions = {d: i for i, d in enumerate(dates)}
    totals = grid_mass.sum(axis=(1, 2, 3), dtype=np.float64)
    return {split: np.array([float(grid_mass[(positions[d], *e.cell)]) / totals[positions[d]]
                             for d, e in queue[split]]) for split in SPLITS}


def check_inputs(protocol, replay):
    paths = {ROOT / name: digest for name, digest in protocol["implementation_sha256"].items()}
    paths.update({SOURCE / name: digest for name, digest in protocol["input_sha256"].items()})
    assert all(sha(path) == digest for path, digest in paths.items())
    assert replay.sha256 == protocol["input_sha256"]
    proof = dict(protocol)
    expected_hash = proof.pop("protocol_sha256")
    assert hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest() == expected_hash
    traces = {row["target_day"]: row for row in read_rows(OLD / "mining_visibility.csv")}
    all_target_days = np.concatenate(list(replay.days.values()))
    assert set(traces) == set(replay.dates[all_target_days])
    for idx in all_target_days:
        d = date.fromisoformat(str(replay.dates[idx]))
        trace = traces[d.isoformat()]
        assert trace["source_days"].split("|") == [(d - timedelta(days=n)).isoformat() for n in range(8, 1, -1)]
        assert trace["geometry_date"] == (d - timedelta(days=2)).isoformat()
        assert trace["assumed_available"] == "True"
        assert dict(trace) == {k: str(v) for k, v in replay.mining_trace[idx].items()}
    return paths


def check_runs(protocol, queue, shape):
    shared = {}
    runs = []
    masses = {}
    options = protocol["training"]
    saved_runs = {(r["arm"], int(r["seed"])): r for r in read_rows(OLD / "runs.csv")}
    for arm in protocol["arms"]:
        for seed in protocol["seeds"]:
            method = f"{arm}_seed{seed}"
            run_dir = OLD / "training" / method
            completion = read_json(run_dir / "completion.json")
            history = read_rows(run_dir / "history.csv")
            assert [int(r["epoch"]) for r in history] == list(range(len(history)))
            best_epoch = 0
            for e, row in enumerate(history):
                if float(row["validation_composite_nll"]) < float(history[best_epoch]["validation_composite_nll"]) - options["min_delta"]:
                    best_epoch = e
                if e - best_epoch >= options["patience"]:
                    assert e == len(history) - 1
            assert len(history) - 1 == options["max_epochs"] or len(history) - 1 - best_epoch == options["patience"]
            checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            identity = {"arm": arm, "seed": seed, "protocol_sha256": protocol["protocol_sha256"]}
            assert checkpoint["identity"] == completion["identity"] == identity
            assert checkpoint["epoch"] == completion["best_epoch"] == best_epoch
            assert completion["epochs"] == len(history) - 1
            assert float(history[best_epoch]["validation_composite_nll"]) == completion["validation_composite_nll"]
            assert float(history[best_epoch]["validation_xyz_nll"]) == completion["validation_xyz_nll"]

            model = Arm(arm, seed).cpu()
            common = {k: t.clone() for k, t in model.state_dict().items() if k.startswith(("fusion.", "decoder."))}
            first_common = shared.setdefault(seed, common)
            assert first_common.keys() == common.keys()
            assert all(torch.equal(first_common[key], tensor) for key, tensor in common.items())
            model.load_state_dict(checkpoint["model"], strict=True)
            assert sum(p.numel() for p in model.parameters()) == completion["parameters"]
            assert sum(p.numel() for p in model.encoders.parameters()) == completion["encoder_parameters"]
            masses[method] = raw_masses(run_dir / "fields.npz", "mass", queue, shape)
            assert all(str(value) == saved_runs[arm, seed][key]
                       for key, value in completion.items() if key != "identity")
            runs.append(dict(arm=arm, seed=seed, **{k: v for k, v in completion.items() if k != "identity"}))

        masses[arm] = {split: np.mean([masses[f"{arm}_seed{s}"][split] for s in protocol["seeds"]], axis=0)
                       for split in SPLITS}
    return runs, masses


def baseline_masses(replay, grid, queue, volumes, mass):
    frozen = OLD / "frozen_fields.npz"
    with np.load(frozen, allow_pickle=False) as archive:
        for axis, edge in zip("zyx", grid.edges):
            np.testing.assert_array_equal(archive[f"{axis}_edges"], edge)
        assert np.array_equal(archive["seeds"], [42, 43, 44])
    mass[ACTUAL] = raw_masses(frozen, "actual", queue, grid.shape)
    mass[LAGGED] = raw_masses(frozen, "lagged", queue, grid.shape)
    mass[KDE] = {}
    for split in SPLITS:
        values = []
        for index in replay.days[split]:
            history = [e.xyz[::-1] for day in replay.events[index - LOOKBACK:index] for e in day if e.band < 2]
            cells = np.array([e.cell for e in replay.events[index] if e.band >= 2])
            values.extend(kde_event_mass(grid, history, cells, sigma_xy=40.0, sigma_z=80.0, background=1e-4))
        mass[KDE][split] = np.array(values)

    selection = read_json(OLD / "fusion_selection.json")
    for method, choice in selection.items():
        model = method.removeprefix("fusion_")
        validation_volume = volumes["validation"]
        kde = -np.log(mass[KDE]["validation"] / validation_volume)
        neural = -np.log(mass[model]["validation"] / validation_volume)
        weight, candidates = select_fusion_weight(kde, neural)
        assert weight == choice["neural_weight"]
        for candidate, nll in candidates.items():
            close(nll, choice["candidates_validation_nll"][str(candidate)])
        mass[method] = {split: (1 - weight) * mass[KDE][split] + weight * mass[model][split] for split in SPLITS}
    return {k: v["neural_weight"] for k, v in selection.items()}


def check_event_scores(queue, volumes, mass):
    event_scores = {}
    for row in read_rows(OLD / "event_scores.csv"):
        key = (row["method"], row["split"], row["date"], row["source_row"], row["event_id"])
        assert key not in event_scores
        event_scores[key] = row
    nll = {}
    for method, split_mass in mass.items():
        nll[method] = {}
        for split, values in split_mass.items():
            nll[method][split] = -np.log(values / volumes[split])
            assert np.isfinite(nll[method][split]).all()
            for i, (d, e) in enumerate(queue[split]):
                row = event_scores.pop((method, split, d, e.source_row, e.event_id))
                assert e.cell == tuple(int(row[axis]) for axis in ("iz", "iy", "ix"))
                assert row["energy_band"] == "ABCD"[e.band]
                close(float(row["volume_m3"]), volumes[split][i])
                close(float(row["probability_mass"]), values[i])
                close(float(row["density_nll"]), nll[method][split][i])
    assert not event_scores
    summary = {(r["method"], r["split"]): r for r in read_rows(OLD / "summary.csv")}
    assert len(summary) == len(nll) * len(SPLITS)
    for method, splits in nll.items():
        for split, values in splits.items():
            row = summary[method, split]
            assert (int(row["active_days"]), int(row["events"])) == EXPECTED[split]
            close(float(row["density_nll"]), values.mean())
    return nll, summary


def export_statistics(queue, nll, runs):
    dates = {split: np.array([d for d, _ in queue[split]]) for split in SPLITS}
    monthly = []
    for method, splits in nll.items():
        for split, values in splits.items():
            for month in month_window(split):
                indices = np.char.startswith(dates[split], month)
                monthly.append(dict(method=method, split=split, month=month, events=int(indices.sum()),
                                    nll=float(values[indices].mean()) if indices.any() else ""))
    write_csv(OUT / "6306_monthly_nll.csv", monthly)

    for r in runs:
        key = f"{r['arm']}_seed{r['seed']}"
        for split in SPLITS:
            r[f"{split}_density_nll"] = float(nll[key][split].mean())
        np.testing.assert_allclose(r["validation_density_nll"], r["validation_xyz_nll"], atol=3e-6, rtol=0)
    write_csv(OUT / "6306_seed_runs.csv", runs)

    def pair(method, reference, split):
        delta = nll[method][split] - nll[reference][split]
        lo, hi = paired_monthly_interval(dates[split], delta, month_window(split))
        return dict(method=method, reference=reference, split=split, events=len(delta),
                    active_months=len(set(dates[split].astype("datetime64[M]"))),
                    calendar_months=len(month_window(split)), delta_nll=float(delta.mean()), ci95_low=lo, ci95_high=hi)

    previous = read_rows(OLD / "paired_nll.csv")
    pairs = [pair(r["method"], r["reference"], r["split"]) for r in previous]
    for old, new in zip(previous, pairs, strict=True):
        for key in ("delta_nll", "ci95_low", "ci95_high"):
            close(float(old[key]), new[key])
    extras = [(CNN, ref) for ref in (GRU, ACTUAL, f"fusion_{CNN}", f"fusion_{LAGGED}")]
    extras += [(f"fusion_{CNN}", LAGGED)]
    extras += [(f"{CNN}_seed{s}", f"{ref}_seed{s}") for s in (42, 43, 44) for ref in (GRU, TCN)]
    pairs.extend(pair(method, reference, split) for method, reference in extras for split in SPLITS)
    write_csv(OUT / "6306_paired_nll.csv", pairs)
    monthly_pairs = []
    for row in pairs:
        method, reference, split = (row[k] for k in ("method", "reference", "split"))
        differences = nll[method][split] - nll[reference][split]
        for month in month_window(split):
            indices = np.char.startswith(dates[split], month)
            monthly_pairs.append(dict(method=method, reference=reference, split=split, month=month,
                                      events=int(indices.sum()), delta_nll=float(differences[indices].mean())
                                      if indices.any() else ""))
    write_csv(OUT / "6306_monthly_pairs.csv", monthly_pairs)
    return pairs, monthly_pairs


def name(method):
    return LABELS[method] if method in LABELS else f"等权 KDE 与 {LABELS[method.removeprefix('fusion_')]} 融合"


def write_report(summary, runs, pairs, monthly_pairs, weights):
    winning_months = {ref: sum(r["delta_nll"] < 0 for r in monthly_pairs if r["split"] == "evaluation"
                               and r["method"] == CNN and r["reference"] == ref and r["events"] > 0)
                      for ref in (GRU, TCN)}
    lines = ["# 东滩 6306 编码器替换审计", "",
             "固定原共同协议，仅交换编码器后，九日堆叠 CNN 在 139 个留后 C+D 事件上取得最低集成 NLL，三个同种子的方向一致。",
             f"留后 9 个有事件自然月中，CNN 的 NLL 低于 ConvGRU 的有 {winning_months[GRU]} 个月，低于轻量时间卷积的有 {winning_months[TCN]} 个月。",
             "验证期由 ConvGRU 领先。此结果支持候选编码器的历史排序，现有强基线和网格尺度仍制约主模型更换。", "",
             "## 汇总与强基线", "", "| 方法 | 验证 NLL（36） | 留后 NLL（139） | 留后 5% 命中 | 留后 10% 命中 |",
             "|---|---:|---:|---:|---:|"]
    for method in (CNN, GRU, TCN, KDE, LAGGED, ACTUAL, *weights):
        validation, test = (summary[method, split] for split in SPLITS)
        lines.append(f"| {name(method)} | {float(validation['density_nll']):.4f} | {float(test['density_nll']):.4f} |"
                     f" {test['hit_5']}/139 | {test['hit_10']}/139 |")
    lines += ["", "| 编码器 | 种子 | 选中轮 | 三视图编码器参数 | 总参数 | 验证 XYZ NLL | 留后 XYZ NLL |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        lines.append(f"| {name(r['arm'])} | {r['seed']} | {r['best_epoch']} | {r['encoder_parameters']} | {r['parameters']} | "
                     f"{r['validation_density_nll']:.4f} | {r['evaluation_density_nll']:.4f} |")
    lines += ["", "## 配对差值", "", "差值为第一列减第二列。留后窗口有 13 个自然月，其中 9 个月有 C+D 事件。",
              "用完整月历做 5,000 次配对重抽，按同一事件分母汇总。逐种子配对和全方法逐月 NLL 见同目录 CSV，空月保留且 NLL 留空。", "",
              "| 方法 | 参照 | 留后差值 | 95% 月块区间 |", "|---|---|---:|---:|"]
    for row in pairs:
        if row["split"] != "evaluation" or row["method"] not in (CNN, f"fusion_{CNN}"):
            continue
        lines.append(f"| {name(row['method'])} | {name(row['reference'])} | {row['delta_nll']:+.4f} | "
                     f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] |")
    lines += ["", "## 核查与使用边界", "",
              "- 固定训练 515 个、验证 36 个、留后 139 个 C+D 事件，主指标为每立方米密度 NLL。先逐格平均三个种子的概率质量，再逐事件计分。",
              "- 三组读同一批 D−9…D−1 AB/CD 投影、D−8…D−2 采动日报摘要、D−2 工作面位置和静态层序。共 300 个目标日的日志时间边界和源行一致。D−2 可用由历史回放假设给定，工作面位置使用回顾性 CAD 校准代理。",
              "- 重建各组同种子模型时，采动融合与 XYZ 解码器逐张量初值相同。逐轮复算验证选择并检查九份检查点。三组编码器容量不同，历史差值归于整套编码器替换，包含架构和容量差异。",
              "- 冻结 T 沿用目标日实绩训练权重，分别应用目标日实绩和 D−2 加当天作业遮蔽条件。T 在原 5 m 网格预测，聚合到共同约 15 m 网格后按实际格体积评分。",
              "- CNN 与等权 KDE 的区间跨零。CNN 融合与等权 KDE 的区间也跨零。冻结 T 的滞后版 NLL 更低。原有 5 m 主模型替换需要单独的网格和队列验证。当前验证和留后期已用于研究探索，独立前瞻验证需要独立队列与可核的日报及目录到达记录。",
              "", "复现时在实验专用目录运行以下命令。", "", "```powershell",
              "& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B audit_6306.py", "```", ""]
    (OUT / "6306_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    assert (OUT / "protocol.md").is_file()
    protocol = read_json(OLD / "protocol.json")
    replay = load_replay()
    checked = check_inputs(protocol, replay)
    queue = {split: event_queue(replay, split) for split in SPLITS}
    grid = Grid(tuple(protocol["grid_edges_m"][axis] for axis in "zyx"))
    for axis, edge in zip("zyx", grid.edges):
        np.testing.assert_array_equal(edge, getattr(replay.geometry, f"{axis}_edges"))
    volumes = {split: np.array([grid.volume[e.cell] for _, e in queue[split]]) for split in SPLITS}
    runs, mass = check_runs(protocol, queue, grid.shape)
    weights = baseline_masses(replay, grid, queue, volumes, mass)
    nll, summary = check_event_scores(queue, volumes, mass)
    pairs, monthly_pairs = export_statistics(queue, nll, runs)
    write_report(summary, runs, pairs, monthly_pairs, weights)
    inputs = [OLD / name for name in ("protocol.json", "event_scores.csv", "summary.csv", "mining_visibility.csv",
                                    "runs.csv", "paired_nll.csv", "frozen_fields.npz", "fusion_selection.json")]
    for arm in protocol["arms"]:
        for seed in protocol["seeds"]:
            path = OLD / "training" / f"{arm}_seed{seed}"
            inputs.extend(path / name for name in ("completion.json", "history.csv", "best.pt", "fields.npz"))
    write_json(OUT / "6306_input_audit.json", {
        "v1_protocol_sha256": protocol["protocol_sha256"], "verified_training_inputs": {p.as_posix(): h for p, h in checked.items()},
        "audit_input_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in inputs},
        "event_scores_checked": len(nll) * sum(len(queue[split]) for split in SPLITS),
        "grid_shape_zyx": list(grid.shape), "domain_m3": grid.total_volume, "verified_mining_days": 300,
        "verified_training_runs": len(runs), "verified_fusion_weights": weights,
    })
    print("Verified 9 CPU-loaded checkpoints, initial shared layers and all 3,325 event scores.")


if __name__ == "__main__":
    main()
