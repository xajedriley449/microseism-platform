"""Cross-check denominators and comparisons used in the thesis decision note."""

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent


def read(path):
    return pd.read_csv(HERE / path)


def json_file(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def main():
    note = HERE / "论文主线与实验取舍.md"
    links = re.findall(r"\]\(([^)]+)\)", note.read_text(encoding="utf-8"))
    assert all((HERE / link).is_file() for link in links)
    fx = read("core/results/event_scores.csv")
    assert not fx.duplicated(["event_id","arm"]).any()
    assert fx.groupby("arm")["event_id"].size().eq(149).all()
    np.testing.assert_allclose(fx["xyz_nll"],fx["xy_nll"]+fx["z_given_xy_nll"],atol=1e-8,rtol=0)
    selected = json_file("core/results/selection.json")
    val = read("core/results/validation_grid.csv")
    top = val.loc[val["mean_nll"].idxmin()]
    assert (selected["base"],selected["scheme"],selected["weight"]) == tuple(top[["base","scheme","weight"]])
    slim = fx.query("base == 'front_only' and scheme == 'rate_legacy' and split == 'evaluation'")
    assert tuple(slim[["hit1","hit5"]].sum()) == (99,129)
    np.testing.assert_allclose(slim["xyz_nll"].mean(),15.862355076504046,atol=5e-5,rtol=0)
    sessions = json_file("forward/results/protocol_and_checks.json")
    assert sessions["as_of_days"] == 2 and sessions["policy_invariance_dates_corrupted_current_and_future_rows"] == 115
    transfer = json_file("transfer/results/verification.json")
    assert sum(transfer["6307_normalized_maps"].values()) == 48
    cal = read("calibration/results/event_calibration.csv")
    first = cal.query("mode == 'original'").set_index(["event_id","model"]).sort_index()
    second = cal.query("mode == 'temperature'").set_index(["event_id","model"]).sort_index()
    assert first.index.equals(second.index)
    np.testing.assert_array_equal(first[["hit_v1","hit_v5"]],second[["hit_v1","hit_v5"]])
    daily = read("alerts/results/all_day_predictions.csv")
    wide = daily.pivot(index=["split","region","budget","day"],columns="model",values="observed")
    np.testing.assert_array_equal(wide["baseline"],wide["corrected"])
    assert sum(daily.groupby("split")["day"].nunique()) == 476
    assert daily.groupby(["split","region","budget","model"])["day"].size().to_dict() == {
        (period,region,budget,model): n for period,n in (("evaluation",383),("extension",93))
        for region in ("baseline","corrected") for budget in (1,5) for model in ("baseline","corrected")}
    outputs = {"valid_report_links":len(links),"factorial_xyz_rows":len(fx),"new_matched_refits":3,
               "selected_core":selected,"causal_corruption_checks":115,"cold_start_maps_6307":48,
               "temperature_rank_pairs":len(first),"same_region_daily_pairs":len(wide),"evaluated_calendar_days":476,
               "report_sha256":sha256(note.read_bytes()).hexdigest()}
    (HERE/"总核验.json").write_text(json.dumps(outputs,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(outputs,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
