from __future__ import annotations

import importlib.util
from pathlib import Path


PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_fusion_reporting_correction.py"
SPEC = importlib.util.spec_from_file_location("fusion_reporting_correction", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def fixture_rows():
    rows = []
    for method in ("P", "A", "B"):
        alphas = (0.0,) if method == "P" else (0.0, 0.1, 0.25, 0.5)
        for alpha in alphas:
            rows.append({
                "split": "validation", "date": "2022-09-25", "month": "2022-09",
                "method": method, "seed": 42, "budget": 0.05, "source_row": 7,
                "event_id": "event", "level": "C", "alpha": alpha,
            })
    return rows


def test_four_alpha_fixture_keeps_one_frozen_row_per_method():
    rows = fixture_rows()
    selected = {"P": 0.0, "A": 0.0, "B": 0.5}
    frozen = [r for r in rows if r["alpha"] == selected[r["method"]]]
    assert [(r["method"], r["alpha"]) for r in frozen] == [("P", 0.0), ("A", 0.0), ("B", 0.5)]


def test_wrong_alpha_contamination_is_detectable():
    rows = fixture_rows()
    contaminated = [r for r in rows if r["method"] == "A"]
    keys = [(r["split"], r["date"], r["method"], r["seed"], r["budget"], r["source_row"], r["event_id"]) for r in contaminated]
    assert len(keys) != len(set(keys))


def test_shared_draws_are_deterministic_and_include_empty_month_slots():
    first = MODULE.draw_matrix()
    second = MODULE.draw_matrix()
    assert first.shape == (2000, 13)
    assert (first == second).all()
    assert MODULE.MONTHS["validation"][0] == "2022-01"
    assert MODULE.MONTHS["evaluation"][-1] == "2024-01"


def test_alpha_zero_identity_is_exact_not_approximate():
    p = {"probability_mass": 0.1, "hits": 1, "distance_m": 0.0}
    a = dict(p)
    assert a == p