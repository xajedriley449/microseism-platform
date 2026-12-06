"""Extend the frozen T and validation-selected KDE comparison across budgets."""

import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter

import run_new6_kde_matched_ablation as kde
import numpy as np


OUT = kde.ROOT / "results" / "new6_thesis_budget_coverage_v1"
SELECTION = kde.OUT / "selection.json"
REFERENCE = kde.OUT / "event_metrics.csv"
BUDGETS = np.array([0.01, 0.025, 0.05, 0.10, 0.15, 0.20])
FIXED_BUDGETS = (0.05, 0.10)


def score_field(field, events, method, axes, measures):
    for view in kde.VIEWS:
        measure = measures[view]
        probability = kde.marginal(field, view)
        density = (probability / measure).ravel()
        order = np.lexsort((np.arange(density.size), -density))
        cumulative = np.cumsum(measure.ravel()[order])
        total = measure.sum()
        cutoffs = np.searchsorted(cumulative, BUDGETS * total, side="left")
        selected = order[: cutoffs[-1] + 1]
        indices = np.unravel_index(selected, measure.shape)
        edges = kde.view_edges(view, *axes)
        lower = [edge[index] for edge, index in zip(edges, indices)]
        upper = [edge[index + 1] for edge, index in zip(edges, indices)]

        for row in events:
            event_cell = np.ravel_multi_index(kde.event_index(row, view), measure.shape)
            hit_rank = np.flatnonzero(selected == event_cell)
            hit = hit_rank[0] <= cutoffs if hit_rank.size else np.zeros(len(BUDGETS), dtype=bool)
            squared_distances = np.zeros(selected.size, dtype=np.float64)
            for point, lo, hi in zip(kde.event_point(row, view), lower, upper):
                delta = np.maximum(np.maximum(lo - point, point - hi), 0.0)
                squared_distances += delta**2
            # Selected regions are nested. Each prefix minimum is the exact
            # distance to the union of cells at that budget.
            distances = np.sqrt(np.minimum.accumulate(squared_distances)[cutoffs])
            assert np.all(distances[hit] == 0.0)
            density_nll = -float(np.log(max(density[event_cell], 1e-300)))
            for budget, cutoff, covered, distance in zip(BUDGETS, cutoffs, hit, distances):
                yield {
                    "split": row["split"], "date": row["date"],
                    "source_row": row["source_row"], "event_id": row["event_id"],
                    "energy_band": int(row["energy_band"]), "method": method, "view": view,
                    "budget": float(budget), "realized_budget": float(cumulative[cutoff] / total),
                    "density_nll": density_nll, "hit": int(covered), "distance_m": float(distance),
                }


def evaluate(candidate):
    axes = kde.domain_axes(kde.DOMAIN)
    axes_zyx = tuple(reversed(axes))
    measures = kde.measures(*axes)
    volume = measures["XYZ"]
    catalog = kde.catalog_by_date(axes_zyx)
    groups = kde.load_t_manifests()
    for split, (days, _) in kde.EXPECTED.items():
        targets = kde.target_events(split, axes_zyx)
        assert {day for group_split, day in groups if group_split == split} == set(targets)
        for number, (date, events) in enumerate(sorted(targets.items()), start=1):
            t = kde.frozen_t(groups[(split, date)], volume.shape)
            points = kde.history(date, candidate.source, catalog)
            masses = kde.kernel_axes(points, axes_zyx, candidate)
            baseline = kde.dense_mass(masses, volume)
            for field, method in ((t, "T"), (baseline, candidate.method)):
                assert np.isfinite(field).all() and field.min() >= 0
                assert abs(float(field.sum()) - 1.0) < 1e-10
                yield from score_field(field, events, method, axes, measures)
            if number == 1 or number % 20 == 0 or number == days:
                print(f"{split}: {number}/{days} event days", flush=True)


def verify_reference(rows, baseline_method):
    def key(row):
        return tuple(row[field] for field in ("split", "date", "source_row", "event_id", "method", "view")) + (
            float(row["budget"]),
        )

    expected = {
        key(row): row for row in kde.read_csv(REFERENCE) if row["method"] in ("T", baseline_method)
    }
    compared = [row for row in rows if row["budget"] in FIXED_BUDGETS]
    assert len(compared) == len(expected)
    errors = {"density_nll": 0.0, "distance_m": 0.0}
    for row in compared:
        ref = expected.pop(key(row))
        assert row["hit"] == int(ref["hit"])
        for metric in errors:
            errors[metric] = max(errors[metric], abs(row[metric] - float(ref[metric])))
    assert not expected and max(errors.values()) < 1e-9, errors
    return {"compared_event_rows": len(compared), "hit_mismatches": 0, "maximum_absolute_errors": errors}


def plot(summary, baseline_method, metric, filename):
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
    plt.rcParams.update(
        {"font.size": 8.5, "axes.labelsize": 9, "pdf.fonttype": 42, "savefig.facecolor": "white"}
    )
    is_coverage = metric == "coverage"
    evaluations = [row for row in summary if (row["split"], row["subset"]) == ("evaluation", "CD")]
    ymax_distance = np.ceil((max(row["mean_distance_m"] for row in evaluations) + 2) / 10) * 10
    fig, axes = plt.subplots(2, 2, figsize=(5.72, 4.17), sharey=True)
    for i, (ax, view) in enumerate(zip(axes.ravel(), kde.VIEWS)):
        for budget in FIXED_BUDGETS:
            ax.axvline(budget * 100, color="#B1B5BA", lw=0.7, linestyle=":", zorder=0)
        for method, label, color, marker, linestyle in (
            ("T", "三视图模型 T", "#17658E", "o", "-"),
            (baseline_method, "AB 历史 KDE", "#B65D22", "s", "--"),
        ):
            values = sorted(
                (row["budget"], row[metric])
                for row in evaluations if row["method"] == method and row["view"] == view
            )
            x, y = np.array(values).T
            # Outline T markers so coincident T and KDE points remain visible.
            ax.plot(
                x * 100, y * (100 if is_coverage else 1), label=label, color=color, marker=marker,
                linestyle=linestyle, linewidth=1.25, markersize=4, markeredgewidth=0.9,
                markerfacecolor="white" if method == "T" else color, zorder=3 if method == "T" else 2,
            )
        ax.set_title(f"({chr(97 + i)}) {view}", loc="left", fontsize=9.5)
        if i % 2 == 0:
            ax.set_ylabel("C+D 事件覆盖率" if is_coverage else "全事件平均距离 / m")
        ax.set_xlabel("名义体积预算 / %" if view == "XYZ" else "名义面积预算 / %", labelpad=2)
        ax.set(xlim=(0, 20.7), xticks=BUDGETS * 100)
        ax.set_xticklabels(["1", "2.5", "5", "10", "15", "20"])
        if is_coverage:
            ax.set(ylim=(0, 104), yticks=np.arange(0, 101, 20))
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        else:
            ax.set(ylim=(0, ymax_distance), yticks=np.linspace(0, ymax_distance, 5))
        ax.grid(axis="y", color="#E4E7EC", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        fig.tight_layout(rect=(0, 0, 1, 0.93), pad=0.8, h_pad=0.9)
        for suffix in (".png", ".pdf"):
            fig.savefig(OUT / (filename + suffix), dpi=400)
    plt.close(fig)


def main():
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    assert selection["selection_split"] == "validation"
    assert not selection["evaluation_scores_used_for_selection"]
    candidate = kde.Candidate(**selection["selected_global"])
    rows = list(evaluate(candidate))
    checks = verify_reference(rows, candidate.method)
    summary = kde.summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "budget_summary.csv", summary)
    plot(summary, candidate.method, "coverage", "budget_coverage_four_views")
    plot(summary, candidate.method, "mean_distance_m", "budget_distance_four_views")
    inputs = (kde.EVENTS, kde.DOMAIN, kde.FROZEN_MANIFEST, kde.CANONICAL, SELECTION, REFERENCE)
    kde.write_json(
        OUT / "checks.json",
        {
            "inputs_sha256": {p.relative_to(kde.ROOT).as_posix(): kde.sha256(p) for p in inputs},
            "budgets": BUDGETS.tolist(),
            "selected_kde": selection["selected_global"],
            "split_events": {split: count for split, (_, count) in kde.EXPECTED.items()},
            "fixed_budget_checks": checks,
            "models_trained": 0,
            "selection_changed": False,
        },
    )
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
